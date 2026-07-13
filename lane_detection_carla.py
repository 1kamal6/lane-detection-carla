#!/usr/bin/env python
"""
Real-Time Lane Detection & Departure Warning in CARLA
=======================================================

A manual-control CARLA client that overlays a classical computer-vision
lane-detection pipeline on the live camera feed and reports steering
guidance ("Turn Left" / "Center" / "Turn Right") based on the vehicle's
position relative to the detected lane center.

Pipeline (per frame):
    1. Grab the RGB camera frame from CARLA (640x480).
    2. Crop to a Region of Interest (ROI) over the road surface.
    3. Bilateral filter to reduce noise while preserving edges.
    4. Canny edge detection.
    5. Probabilistic Hough Transform to extract candidate line segments.
    6. Classify segments into left/right lane lines by slope sign.
    7. Average + extrapolate each side to the bottom of the frame.
    8. Draw the drivable-lane polygon overlay and lane-center marker.
    9. Compare lane center to the frame center to output a steering cue.

This module is adapted from the CARLA project's manual_control.py example
(CARLA Team, MIT License) and extended with the lane-detection overlay
described above. Originally built for a bachelor's thesis on optical
sensors for Lane Departure Warning Systems (LDWS); see the accompanying
thesis PDF / README for methodology and quantitative results.

Controls
--------
    W / Up      : throttle
    S / Down    : brake
    A/D, Left/Right : steer
    Q           : toggle reverse
    Space       : hand-brake
    P           : toggle autopilot
    M           : toggle manual transmission
    ,  .        : gear down / up
    TAB         : change camera position
    `           : next sensor
    1-9         : jump to sensor N
    C / Shift+C : next / previous weather preset
    R           : toggle recording images to disk
    F1          : toggle HUD
    H / ?       : toggle help
    ESC         : quit
"""

from __future__ import print_function

import argparse
import collections
import datetime
import glob
import logging
import math
import os
import random
import re
import sys
import weakref

import cv2
import numpy as np

try:
    sys.path.append(glob.glob('../carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import carla
from carla import ColorConverter as cc

try:
    import pygame
    from pygame.locals import (
        KMOD_CTRL, KMOD_SHIFT, K_0, K_9, K_BACKQUOTE, K_BACKSPACE, K_COMMA,
        K_DOWN, K_ESCAPE, K_EQUALS, K_F1, K_LEFT, K_MINUS, K_PERIOD,
        K_RIGHT, K_SLASH, K_SPACE, K_TAB, K_UP, K_a, K_c, K_d, K_h, K_m,
        K_p, K_q, K_r, K_s, K_w,
    )
except ImportError:
    raise RuntimeError('cannot import pygame, make sure pygame package is installed')


# ==============================================================================
# -- Lane-detection configuration ---------------------------------------------
# ==============================================================================
# Extracted here so the pipeline can be re-tuned without touching the logic
# below. Values were tuned empirically in CARLA Town01 under clear weather.

FRAME_WIDTH, FRAME_HEIGHT = 640, 480

# Region of interest: [y0:y1, x0:x1] over the raw camera frame, cropping out
# the sky/horizon and keeping the road surface directly ahead of the vehicle.
ROI_Y0, ROI_Y1 = 240, 480
ROI_X0, ROI_X1 = 108, 532
ROI_RESIZE = (ROI_X1 - ROI_X0, ROI_Y1 - ROI_Y0)  # (width, height) after resize

# Bilateral filter (edge-preserving noise reduction) parameters.
BILATERAL_SIGMA_COLOR = 5
BILATERAL_SIGMA_SPACE = 5

# Canny edge detector thresholds.
CANNY_LOW, CANNY_HIGH = 50, 100

# Probabilistic Hough Transform parameters.
HOUGH_RHO = 1
HOUGH_THETA = np.pi / 180.0
HOUGH_THRESHOLD = 25
HOUGH_MIN_LINE_LENGTH = 10
HOUGH_MAX_LINE_GAP = 20

# A line segment is classified as part of the right lane if its slope angle
# (degrees) falls in (LANE_ANGLE_MIN, 90), and the left lane if it falls in
# (-90, -LANE_ANGLE_MIN). Near-horizontal segments are discarded as noise.
LANE_ANGLE_MIN_DEG = 20.0

# Row (in ROI-local coordinates + offset) used as the "lane center" reference
# for steering guidance, and the dead-band (in pixels) counted as "centered".
LANE_CENTER_ROW = 360
CENTER_DEADBAND_LOW, CENTER_DEADBAND_HIGH = 318, 322

# Overlay colors (BGR) and blend weight for the drivable-area polygon fill.
COLOR_LANE_LINE = (0, 255, 0)
COLOR_CENTER_MARKERS = (0, 228, 255)
COLOR_LANE_FILL = (255, 242, 213)
LANE_FILL_ALPHA = 0.9  # weight given to the original frame when blending

# Shared mutable state: latest camera frame, written by CameraManager and
# consumed by the lane-detection step in the render loop.
latest_camera_frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)


def _sum_points(point_a, point_b):
    """Elementwise sum of two (x, y) tuples, returned as a list."""
    return (np.array(point_a) + np.array(point_b)).tolist()


# ==============================================================================
# -- Lane detection pipeline ---------------------------------------------------
# ==============================================================================

def detect_lanes_and_overlay(frame_bgr):
    """Run the classical CV lane-detection pipeline on one camera frame.

    Args:
        frame_bgr: np.ndarray, shape (FRAME_HEIGHT, FRAME_WIDTH, 3), BGR.

    Returns:
        The same frame with the detected lane lines, drivable-area fill,
        center markers and a steering-guidance label drawn on top.

    Note: the original script divides by the per-side line count with no
    guard, so a frame where Hough finds zero segments on one side (e.g.
    heavy fog, or a lane briefly out of frame) raises a divide-by-zero.
    That's fixed here by bailing out to the unmodified frame for that
    one frame instead of crashing the whole client.
    """
    frame = cv2.resize(frame_bgr, (FRAME_WIDTH, FRAME_HEIGHT))

    roi = frame[ROI_Y0:ROI_Y1, ROI_X0:ROI_X1]
    roi = cv2.resize(roi, ROI_RESIZE)

    blurred = cv2.bilateralFilter(roi, d=-1, sigmaColor=BILATERAL_SIGMA_COLOR,
                                   sigmaSpace=BILATERAL_SIGMA_SPACE)
    edges = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)

    lines = cv2.HoughLinesP(
        edges, rho=HOUGH_RHO, theta=HOUGH_THETA, threshold=HOUGH_THRESHOLD,
        minLineLength=HOUGH_MIN_LINE_LENGTH, maxLineGap=HOUGH_MAX_LINE_GAP)

    right_sum_p1, right_sum_p2, right_count = (0, 0), (0, 0), 0
    left_sum_p1, left_sum_p2, left_count = (0, 0), (0, 0), 0

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            dx = (x2 - x1) if x2 != x1 else 1
            dy = y2 - y1
            angle_deg = math.degrees(math.atan(dy / dx))

            # Shift back into full-frame coordinates.
            p1 = (x1 + ROI_X0, y1 + ROI_Y0)
            p2 = (x2 + ROI_X0, y2 + ROI_Y0)

            if LANE_ANGLE_MIN_DEG < angle_deg < 90.0:
                right_count += 1
                right_sum_p1 = _sum_points(p1, right_sum_p1)
                right_sum_p2 = _sum_points(p2, right_sum_p2)
            elif -90.0 < angle_deg < -LANE_ANGLE_MIN_DEG:
                left_count += 1
                left_sum_p1 = _sum_points(p1, left_sum_p1)
                left_sum_p2 = _sum_points(p2, left_sum_p2)

    # Fix vs. original: bail out cleanly instead of dividing by zero when
    # one side has no classified segments this frame.
    if right_count == 0 or left_count == 0:
        return frame

    right_p1 = np.array(right_sum_p1) // right_count
    right_p2 = np.array(right_sum_p2) // right_count
    left_p1 = np.array(left_sum_p1) // left_count
    left_p2 = np.array(left_sum_p2) // left_count

    # Extrapolate each averaged segment down to the bottom of the frame.
    right_p1, right_p2_extrap = _extrapolate_to_row(
        right_p1, right_p2, target_row=FRAME_HEIGHT, require_positive_slope=True)
    left_p1_extrap, left_p2 = _extrapolate_to_row(
        left_p1, left_p2, target_row=FRAME_HEIGHT, require_positive_slope=False)

    cv2.line(frame, tuple(right_p1), tuple(right_p2_extrap), COLOR_LANE_LINE, 2)
    cv2.line(frame, tuple(left_p1_extrap), tuple(left_p2), COLOR_LANE_LINE, 2)
    cv2.line(frame, (320, 480), (320, 360), COLOR_CENTER_MARKERS, 1)

    fill_layer = np.zeros_like(frame)
    polygon = np.array([left_p2, left_p1_extrap, right_p2_extrap, right_p1])
    cv2.fillConvexPoly(fill_layer, polygon, color=COLOR_LANE_FILL)
    frame = cv2.addWeighted(frame, LANE_FILL_ALPHA, fill_layer, 1 - LANE_FILL_ALPHA, 0)

    _draw_steering_guidance(frame, right_p1, right_p2_extrap, left_p1_extrap, left_p2)
    return frame


def _extrapolate_to_row(p1, p2, target_row, require_positive_slope):
    """Extend the line through p1/p2 down to y = target_row.

    `require_positive_slope` selects which side of the lane this segment
    belongs to (right lane lines slope positive in image coordinates, left
    lane lines slope negative); if the slope doesn't match, the segment is
    clamped to x=0 rather than extrapolated, matching the original
    heuristic used to suppress spurious near-horizontal detections.
    """
    x1, y1 = p1
    x2, y2 = p2
    slope = (y2 - y1) / (x2 - x1) if x2 != x1 else 0.0
    intercept = y2 - slope * x2

    slope_ok = (slope > 0) if require_positive_slope else (slope < 0)
    x_at_target = int((target_row - intercept) // slope) if slope_ok and slope != 0 else 0

    if require_positive_slope:
        return p1, (x_at_target, target_row)
    return (x_at_target, target_row), p2


def _draw_steering_guidance(frame, right_p1, right_p2, left_p1, left_p2):
    """Compute the lane center at LANE_CENTER_ROW and draw the steering cue."""

    def _x_at_row(p1, p2, row):
        x1, y1 = p1
        x2, y2 = p2
        if x2 == x1:
            return 0
        slope = (y2 - y1) / (x2 - x1)
        intercept = y2 - slope * x2
        return int((row - intercept) // slope) if slope != 0 else 0

    right_x = _x_at_row(right_p1, right_p2, LANE_CENTER_ROW)
    left_x = _x_at_row(left_p1, left_p2, LANE_CENTER_ROW)
    lane_center_x = ((right_x - left_x) // 2) + left_x

    for x in (left_x, right_x, lane_center_x):
        cv2.line(frame, (x, LANE_CENTER_ROW - 10), (x, LANE_CENTER_ROW + 10),
                  COLOR_CENTER_MARKERS, 1)

    if lane_center_x == 0:
        label = ''
    elif lane_center_x <= CENTER_DEADBAND_LOW:
        label = 'Turn Left'
    elif lane_center_x < CENTER_DEADBAND_HIGH:
        label = 'Center'
    else:
        label = 'Turn Right'

    if label:
        cv2.putText(frame, label, (320, 440), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2)


# ==============================================================================
# -- CARLA world / sensors / HUD (adapted from CARLA manual_control.py) -------
# ==============================================================================

def find_weather_presets():
    rgx = re.compile('.+?(?:(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|$)')
    name = lambda x: ' '.join(m.group(0) for m in rgx.finditer(x))
    presets = [x for x in dir(carla.WeatherParameters) if re.match('[A-Z].+', x)]
    return [(getattr(carla.WeatherParameters, x), name(x)) for x in presets]


def get_actor_display_name(actor, truncate=250):
    name = ' '.join(actor.type_id.replace('_', '.').title().split('.')[1:])
    return (name[:truncate - 1] + u'…') if len(name) > truncate else name


class World(object):
    def __init__(self, carla_world, hud, actor_filter, actor_role_name='hero'):
        self.world = carla_world
        self.actor_role_name = actor_role_name
        self.map = self.world.get_map()
        self.hud = hud
        self.player = None
        self.collision_sensor = None
        self.lane_invasion_sensor = None
        self.gnss_sensor = None
        self.camera_manager = None
        self._weather_presets = find_weather_presets()
        self._weather_index = 0
        self._actor_filter = actor_filter
        self.recording_enabled = False
        self.recording_start = 0
        self.restart()
        self.world.on_tick(hud.on_world_tick)

    def restart(self):
        cam_index = self.camera_manager.index if self.camera_manager is not None else 0
        cam_pos_index = self.camera_manager.transform_index if self.camera_manager is not None else 0

        blueprint = random.choice(self.world.get_blueprint_library().filter(self._actor_filter))
        blueprint.set_attribute('role_name', self.actor_role_name)
        if blueprint.has_attribute('color'):
            color = random.choice(blueprint.get_attribute('color').recommended_values)
            blueprint.set_attribute('color', color)

        if self.player is not None:
            spawn_point = self.player.get_transform()
            spawn_point.location.z += 2.0
            spawn_point.rotation.roll = 0.0
            spawn_point.rotation.pitch = 0.0
            self.destroy()
            self.player = self.world.try_spawn_actor(blueprint, spawn_point)
        while self.player is None:
            spawn_points = self.map.get_spawn_points()
            spawn_point = random.choice(spawn_points) if spawn_points else carla.Transform()
            self.player = self.world.try_spawn_actor(blueprint, spawn_point)

        self.collision_sensor = CollisionSensor(self.player, self.hud)
        self.lane_invasion_sensor = LaneInvasionSensor(self.player, self.hud)
        self.gnss_sensor = GnssSensor(self.player)
        self.camera_manager = CameraManager(self.player, self.hud)
        self.camera_manager.transform_index = cam_pos_index
        self.camera_manager.set_sensor(cam_index, notify=False)
        self.hud.notification(get_actor_display_name(self.player))

    def next_weather(self, reverse=False):
        self._weather_index += -1 if reverse else 1
        self._weather_index %= len(self._weather_presets)
        preset = self._weather_presets[self._weather_index]
        self.hud.notification('Weather: %s' % preset[1])
        self.player.get_world().set_weather(preset[0])

    def tick(self, clock):
        self.hud.tick(self, clock)

    def render(self, display):
        self.camera_manager.render(display)
        self.hud.render(display)

    def destroy_sensors(self):
        self.camera_manager.sensor.destroy()
        self.camera_manager.sensor = None
        self.camera_manager.index = None

    def destroy(self):
        actors = [self.camera_manager.sensor, self.collision_sensor.sensor,
                  self.lane_invasion_sensor.sensor, self.gnss_sensor.sensor, self.player]
        for actor in actors:
            if actor is not None:
                actor.destroy()


class KeyboardControl(object):
    def __init__(self, world, start_in_autopilot):
        self._autopilot_enabled = start_in_autopilot
        if isinstance(world.player, carla.Vehicle):
            self._control = carla.VehicleControl()
            world.player.set_autopilot(self._autopilot_enabled)
        elif isinstance(world.player, carla.Walker):
            self._control = carla.WalkerControl()
            self._autopilot_enabled = False
            self._rotation = world.player.get_transform().rotation
        else:
            raise NotImplementedError('Actor type not supported')
        self._steer_cache = 0.0
        world.hud.notification("Press 'H' or '?' for help.", seconds=4.0)

    def parse_events(self, client, world, clock):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
            elif event.type == pygame.KEYUP:
                if self._is_quit_shortcut(event.key):
                    return True
                elif event.key == K_BACKSPACE:
                    world.restart()
                elif event.key == K_F1:
                    world.hud.toggle_info()
                elif event.key == K_h or (event.key == K_SLASH and pygame.key.get_mods() & KMOD_SHIFT):
                    world.hud.help.toggle()
                elif event.key == K_TAB:
                    world.camera_manager.toggle_camera()
                elif event.key == K_c and pygame.key.get_mods() & KMOD_SHIFT:
                    world.next_weather(reverse=True)
                elif event.key == K_c:
                    world.next_weather()
                elif event.key == K_BACKQUOTE:
                    world.camera_manager.next_sensor()
                elif K_0 < event.key <= K_9:
                    world.camera_manager.set_sensor(event.key - 1 - K_0)
                elif event.key == K_r and not (pygame.key.get_mods() & KMOD_CTRL):
                    world.camera_manager.toggle_recording()
                elif event.key == K_r and (pygame.key.get_mods() & KMOD_CTRL):
                    if world.recording_enabled:
                        client.stop_recorder()
                        world.recording_enabled = False
                        world.hud.notification('Recorder is OFF')
                    else:
                        client.start_recorder('manual_recording.rec')
                        world.recording_enabled = True
                        world.hud.notification('Recorder is ON')
                elif event.key == K_p and (pygame.key.get_mods() & KMOD_CTRL):
                    client.stop_recorder()
                    world.recording_enabled = False
                    current_index = world.camera_manager.index
                    world.destroy_sensors()
                    self._autopilot_enabled = False
                    world.player.set_autopilot(self._autopilot_enabled)
                    world.hud.notification("Replaying file 'manual_recording.rec'")
                    client.replay_file('manual_recording.rec', world.recording_start, 0, 0)
                    world.camera_manager.set_sensor(current_index)
                elif event.key == K_MINUS and (pygame.key.get_mods() & KMOD_CTRL):
                    world.recording_start += -10 if pygame.key.get_mods() & KMOD_SHIFT else -1
                    world.hud.notification('Recording start time is %d' % world.recording_start)
                elif event.key == K_EQUALS and (pygame.key.get_mods() & KMOD_CTRL):
                    world.recording_start += 10 if pygame.key.get_mods() & KMOD_SHIFT else 1
                    world.hud.notification('Recording start time is %d' % world.recording_start)

                if isinstance(self._control, carla.VehicleControl):
                    if event.key == K_q:
                        self._control.gear = 1 if self._control.reverse else -1
                    elif event.key == K_m:
                        self._control.manual_gear_shift = not self._control.manual_gear_shift
                        self._control.gear = world.player.get_control().gear
                        world.hud.notification('%s Transmission' % (
                            'Manual' if self._control.manual_gear_shift else 'Automatic'))
                    elif self._control.manual_gear_shift and event.key == K_COMMA:
                        self._control.gear = max(-1, self._control.gear - 1)
                    elif self._control.manual_gear_shift and event.key == K_PERIOD:
                        self._control.gear += 1
                    elif event.key == K_p and not (pygame.key.get_mods() & KMOD_CTRL):
                        self._autopilot_enabled = not self._autopilot_enabled
                        world.player.set_autopilot(self._autopilot_enabled)
                        world.hud.notification('Autopilot %s' % ('On' if self._autopilot_enabled else 'Off'))

        if not self._autopilot_enabled:
            if isinstance(self._control, carla.VehicleControl):
                self._parse_vehicle_keys(pygame.key.get_pressed(), clock.get_time())
                self._control.reverse = self._control.gear < 0
            elif isinstance(self._control, carla.WalkerControl):
                self._parse_walker_keys(pygame.key.get_pressed(), clock.get_time())
            world.player.apply_control(self._control)

    def _parse_vehicle_keys(self, keys, milliseconds):
        self._control.throttle = 1.0 if keys[K_UP] or keys[K_w] else 0.0
        steer_increment = 5e-4 * milliseconds
        if keys[K_LEFT] or keys[K_a]:
            self._steer_cache -= steer_increment
        elif keys[K_RIGHT] or keys[K_d]:
            self._steer_cache += steer_increment
        else:
            self._steer_cache = 0.0
        self._steer_cache = min(0.7, max(-0.7, self._steer_cache))
        self._control.steer = round(self._steer_cache, 1)
        self._control.brake = 1.0 if keys[K_DOWN] or keys[K_s] else 0.0
        self._control.hand_brake = keys[K_SPACE]

    def _parse_walker_keys(self, keys, milliseconds):
        self._control.speed = 0.0
        if keys[K_DOWN] or keys[K_s]:
            self._control.speed = 0.0
        if keys[K_LEFT] or keys[K_a]:
            self._control.speed = 0.01
            self._rotation.yaw -= 0.08 * milliseconds
        if keys[K_RIGHT] or keys[K_d]:
            self._control.speed = 0.01
            self._rotation.yaw += 0.08 * milliseconds
        if keys[K_UP] or keys[K_w]:
            self._control.speed = 5.556 if pygame.key.get_mods() & KMOD_SHIFT else 2.778
        self._control.jump = keys[K_SPACE]
        self._rotation.yaw = round(self._rotation.yaw, 1)
        self._control.direction = self._rotation.get_forward_vector()

    @staticmethod
    def _is_quit_shortcut(key):
        return key == K_ESCAPE or (key == K_q and pygame.key.get_mods() & KMOD_CTRL)


class HUD(object):
    def __init__(self, width, height):
        self.dim = (width, height)
        font = pygame.font.Font(pygame.font.get_default_font(), 20)
        fonts = [x for x in pygame.font.get_fonts() if 'mono' in x]
        default_font = 'ubuntumono'
        mono = default_font if default_font in fonts else fonts[0]
        mono = pygame.font.match_font(mono)
        self._font_mono = pygame.font.Font(mono, 14)
        self._notifications = FadingText(font, (width, 40), (0, height - 40))
        self.help = HelpText(pygame.font.Font(mono, 24), width, height)
        self.server_fps = 0
        self.frame_number = 0
        self.simulation_time = 0
        self._show_info = True
        self._info_text = []
        self._server_clock = pygame.time.Clock()

    def on_world_tick(self, timestamp):
        self._server_clock.tick()
        self.server_fps = self._server_clock.get_fps()
        self.frame_number = timestamp.frame_count
        self.simulation_time = timestamp.elapsed_seconds

    def tick(self, world, clock):
        self._notifications.tick(world, clock)
        if not self._show_info:
            return
        t = world.player.get_transform()
        v = world.player.get_velocity()
        c = world.player.get_control()
        heading = 'N' if abs(t.rotation.yaw) < 89.5 else ''
        heading += 'S' if abs(t.rotation.yaw) > 90.5 else ''
        heading += 'E' if 179.5 > t.rotation.yaw > 0.5 else ''
        heading += 'W' if -0.5 > t.rotation.yaw > -179.5 else ''
        colhist = world.collision_sensor.get_collision_history()
        collision = [colhist[x + self.frame_number - 200] for x in range(0, 200)]
        max_col = max(1.0, max(collision))
        collision = [x / max_col for x in collision]
        vehicles = world.world.get_actors().filter('vehicle.tesla.model3')
        self._info_text = [
            'Server: % 16.0f FPS' % self.server_fps,
            'Client: % 16.0f FPS' % clock.get_fps(),
            '',
            'Vehicle: % 20s' % get_actor_display_name(world.player, truncate=20),
            'Map: % 20s' % world.map.name,
            'Simulation time: % 12s' % datetime.timedelta(seconds=int(self.simulation_time)),
            '',
            'Speed: % 15.0f km/h' % (3.6 * math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)),
            u'Heading:% 16.0f\N{DEGREE SIGN} % 2s' % (t.rotation.yaw, heading),
            'Location:% 20s' % ('(% 5.1f, % 5.1f)' % (t.location.x, t.location.y)),
            'GNSS:% 24s' % ('(% 2.6f, % 3.6f)' % (world.gnss_sensor.lat, world.gnss_sensor.lon)),
            'Height: % 18.0f m' % t.location.z, '']
        if isinstance(c, carla.VehicleControl):
            self._info_text += [
                ('Throttle:', c.throttle, 0.0, 1.0),
                ('Steer:', c.steer, -1.0, 1.0),
                ('Brake:', c.brake, 0.0, 1.0),
                ('Reverse:', c.reverse),
                ('Hand brake:', c.hand_brake),
                ('Manual:', c.manual_gear_shift),
                'Gear: %s' % {-1: 'R', 0: 'N'}.get(c.gear, c.gear)]
        elif isinstance(c, carla.WalkerControl):
            self._info_text += [('Speed:', c.speed, 0.0, 5.556), ('Jump:', c.jump)]
        self._info_text += ['', 'Collision:', collision, '',
                             'Number of vehicles: % 8d' % len(vehicles)]
        if len(vehicles) > 1:
            self._info_text += ['Nearby vehicles:']
            distance = lambda l: math.sqrt(
                (l.x - t.location.x) ** 2 + (l.y - t.location.y) ** 2 + (l.z - t.location.z) ** 2)
            vehicles = [(distance(x.get_location()), x) for x in vehicles if x.id != world.player.id]
            for d, vehicle in sorted(vehicles):
                if d > 200.0:
                    break
                vehicle_type = get_actor_display_name(vehicle, truncate=22)
                self._info_text.append('% 4dm %s' % (d, vehicle_type))

    def toggle_info(self):
        self._show_info = not self._show_info

    def notification(self, text, seconds=2.0):
        self._notifications.set_text(text, seconds=seconds)

    def error(self, text):
        self._notifications.set_text('Error: %s' % text, (255, 0, 0))

    def render(self, display):
        if self._show_info:
            info_surface = pygame.Surface((220, self.dim[1]))
            info_surface.set_alpha(100)
            display.blit(info_surface, (0, 0))
            v_offset = 4
            bar_h_offset = 100
            bar_width = 106
            for item in self._info_text:
                if v_offset + 18 > self.dim[1]:
                    break
                if isinstance(item, list):
                    if len(item) > 1:
                        points = [(x + 8, v_offset + 8 + (1.0 - y) * 30) for x, y in enumerate(item)]
                        pygame.draw.lines(display, (255, 136, 0), False, points, 2)
                    item = None
                    v_offset += 18
                elif isinstance(item, tuple):
                    if isinstance(item[1], bool):
                        rect = pygame.Rect((bar_h_offset, v_offset + 8), (6, 6))
                        pygame.draw.rect(display, (255, 255, 255), rect, 0 if item[1] else 1)
                    else:
                        rect_border = pygame.Rect((bar_h_offset, v_offset + 8), (bar_width, 6))
                        pygame.draw.rect(display, (255, 255, 255), rect_border, 1)
                        f = (item[1] - item[2]) / (item[3] - item[2])
                        if item[2] < 0.0:
                            rect = pygame.Rect((bar_h_offset + f * (bar_width - 6), v_offset + 8), (6, 6))
                        else:
                            rect = pygame.Rect((bar_h_offset, v_offset + 8), (f * bar_width, 6))
                        pygame.draw.rect(display, (255, 255, 255), rect)
                    item = item[0]
                if item:
                    surface = self._font_mono.render(item, True, (255, 255, 255))
                    display.blit(surface, (8, v_offset))
                v_offset += 18
        self._notifications.render(display)
        self.help.render(display)


class FadingText(object):
    def __init__(self, font, dim, pos):
        self.font = font
        self.dim = dim
        self.pos = pos
        self.seconds_left = 0
        self.surface = pygame.Surface(self.dim)

    def set_text(self, text, color=(255, 255, 255), seconds=2.0):
        text_texture = self.font.render(text, True, color)
        self.surface = pygame.Surface(self.dim)
        self.seconds_left = seconds
        self.surface.fill((0, 0, 0, 0))
        self.surface.blit(text_texture, (10, 11))

    def tick(self, _, clock):
        delta_seconds = 1e-3 * clock.get_time()
        self.seconds_left = max(0.0, self.seconds_left - delta_seconds)
        self.surface.set_alpha(500.0 * self.seconds_left)

    def render(self, display):
        display.blit(self.surface, self.pos)


class HelpText(object):
    def __init__(self, font, width, height):
        lines = __doc__.split('\n')
        self.font = font
        self.dim = (680, len(lines) * 22 + 12)
        self.pos = (0.5 * width - 0.5 * self.dim[0], 0.5 * height - 0.5 * self.dim[1])
        self.surface = pygame.Surface(self.dim)
        self.surface.fill((0, 0, 0, 0))
        for n, line in enumerate(lines):
            text_texture = self.font.render(line, True, (255, 255, 255))
            self.surface.blit(text_texture, (22, n * 22))
        self._render = False
        self.surface.set_alpha(220)

    def toggle(self):
        self._render = not self._render

    def render(self, display):
        if self._render:
            display.blit(self.surface, self.pos)


class CollisionSensor(object):
    def __init__(self, parent_actor, hud):
        self.sensor = None
        self.history = []
        self._parent = parent_actor
        self.hud = hud
        world = self._parent.get_world()
        bp = world.get_blueprint_library().find('sensor.other.collision')
        self.sensor = world.spawn_actor(bp, carla.Transform(), attach_to=self._parent)
        weak_self = weakref.ref(self)
        self.sensor.listen(lambda event: CollisionSensor._on_collision(weak_self, event))

    def get_collision_history(self):
        history = collections.defaultdict(int)
        for frame, intensity in self.history:
            history[frame] += intensity
        return history

    @staticmethod
    def _on_collision(weak_self, event):
        self = weak_self()
        if not self:
            return
        actor_type = get_actor_display_name(event.other_actor)
        self.hud.notification('Collision with %r' % actor_type)
        impulse = event.normal_impulse
        intensity = math.sqrt(impulse.x ** 2 + impulse.y ** 2 + impulse.z ** 2)
        self.history.append((event.frame_number, intensity))
        if len(self.history) > 4000:
            self.history.pop(0)


class LaneInvasionSensor(object):
    def __init__(self, parent_actor, hud):
        self.sensor = None
        self._parent = parent_actor
        self.hud = hud
        world = self._parent.get_world()
        bp = world.get_blueprint_library().find('sensor.other.lane_invasion')
        self.sensor = world.spawn_actor(bp, carla.Transform(), attach_to=self._parent)
        weak_self = weakref.ref(self)
        self.sensor.listen(lambda event: LaneInvasionSensor._on_invasion(weak_self, event))

    @staticmethod
    def _on_invasion(weak_self, event):
        self = weak_self()
        if not self:
            return
        lane_types = set(x.type for x in event.crossed_lane_markings)
        text = ['%r' % str(x).split()[-1] for x in lane_types]
        self.hud.notification('Crossed line %s' % ' and '.join(text))


class GnssSensor(object):
    def __init__(self, parent_actor):
        self.sensor = None
        self._parent = parent_actor
        self.lat = 0.0
        self.lon = 0.0
        world = self._parent.get_world()
        bp = world.get_blueprint_library().find('sensor.other.gnss')
        self.sensor = world.spawn_actor(
            bp, carla.Transform(carla.Location(x=1.0, z=2.8)), attach_to=self._parent)
        weak_self = weakref.ref(self)
        self.sensor.listen(lambda event: GnssSensor._on_gnss_event(weak_self, event))

    @staticmethod
    def _on_gnss_event(weak_self, event):
        self = weak_self()
        if not self:
            return
        self.lat = event.latitude
        self.lon = event.longitude


class CameraManager(object):
    def __init__(self, parent_actor, hud):
        self.sensor = None
        self.surface = None
        self._parent = parent_actor
        self.hud = hud
        self.recording = False
        self._camera_transforms = [
            carla.Transform(carla.Location(x=-5.5, z=2.8), carla.Rotation(pitch=-15)),
            carla.Transform(carla.Location(x=1.6, z=1.7))]
        self.transform_index = 1
        self.sensors = [
            ['sensor.camera.rgb', cc.Raw, 'Camera RGB'],
            ['sensor.camera.depth', cc.Raw, 'Camera Depth (Raw)'],
            ['sensor.camera.depth', cc.Depth, 'Camera Depth (Gray Scale)'],
            ['sensor.camera.depth', cc.LogarithmicDepth, 'Camera Depth (Logarithmic Gray Scale)'],
            ['sensor.camera.semantic_segmentation', cc.Raw, 'Camera Semantic Segmentation (Raw)'],
            ['sensor.camera.semantic_segmentation', cc.CityScapesPalette,
             'Camera Semantic Segmentation (CityScapes Palette)'],
            ['sensor.lidar.ray_cast', None, 'Lidar (Ray-Cast)']]
        world = self._parent.get_world()
        bp_library = world.get_blueprint_library()
        for item in self.sensors:
            bp = bp_library.find(item[0])
            if item[0].startswith('sensor.camera'):
                bp.set_attribute('image_size_x', str(hud.dim[0]))
                bp.set_attribute('image_size_y', str(hud.dim[1]))
            elif item[0].startswith('sensor.lidar'):
                bp.set_attribute('range', '5000')
            item.append(bp)
        self.index = None

    def toggle_camera(self):
        self.transform_index = (self.transform_index + 1) % len(self._camera_transforms)
        self.sensor.set_transform(self._camera_transforms[self.transform_index])

    def set_sensor(self, index, notify=True):
        index = index % len(self.sensors)
        needs_respawn = self.index is None or self.sensors[index][0] != self.sensors[self.index][0]
        if needs_respawn:
            if self.sensor is not None:
                self.sensor.destroy()
                self.surface = None
            self.sensor = self._parent.get_world().spawn_actor(
                self.sensors[index][-1], self._camera_transforms[self.transform_index],
                attach_to=self._parent)
            weak_self = weakref.ref(self)
            self.sensor.listen(lambda image: CameraManager._parse_image(weak_self, image))
            if notify:
                self.hud.notification(self.sensors[index][2])
        self.index = index

    def next_sensor(self):
        self.set_sensor(self.index + 1)

    def toggle_recording(self):
        self.recording = not self.recording
        self.hud.notification('Recording %s' % ('On' if self.recording else 'Off'))

    def render(self, display):
        if self.surface is not None:
            display.blit(self.surface, (0, 0))

    @staticmethod
    def _parse_image(weak_self, image):
        self = weak_self()
        if not self:
            return
        if self.sensors[self.index][0].startswith('sensor.lidar'):
            points = np.frombuffer(image.raw_data, dtype=np.dtype('f4'))
            points = np.reshape(points, (int(points.shape[0] / 3), 3))
            lidar_data = np.array(points[:, :2])
            lidar_data *= min(self.hud.dim) / 100.0
            lidar_data += (0.5 * self.hud.dim[0], 0.5 * self.hud.dim[1])
            lidar_data = np.fabs(lidar_data)
            lidar_data = lidar_data.astype(np.int32)
            lidar_data = np.reshape(lidar_data, (-1, 2))
            lidar_img_size = (self.hud.dim[0], self.hud.dim[1], 3)
            lidar_img = np.zeros(lidar_img_size)
            lidar_img[tuple(lidar_data.T)] = (255, 255, 255)
            self.surface = pygame.surfarray.make_surface(lidar_img)
        else:
            image.convert(self.sensors[self.index][1])
            array = np.frombuffer(image.raw_data, dtype=np.dtype('uint8'))
            array = np.reshape(array, (image.height, image.width, 4))
            array = array[:, :, :3]
            array = array[:, :, ::-1]
            self.surface = pygame.surfarray.make_surface(array.swapaxes(0, 1))

            global latest_camera_frame
            latest_camera_frame = array.copy()

        if self.recording:
            image.save_to_disk('_out/%08d' % image.frame_number)


# ==============================================================================
# -- game_loop() ---------------------------------------------------------------
# ==============================================================================

def game_loop(args):
    pygame.init()
    pygame.font.init()
    world = None

    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(5000)

        display = pygame.display.set_mode(
            (args.width, args.height), pygame.HWSURFACE | pygame.DOUBLEBUF)

        hud = HUD(args.width, args.height)
        # Town04/Town06 are highways; Town07 is a country road; Town01 is
        # the default small urban town used for the thesis experiments.
        world = World(client.load_world('Town01'), hud, args.filter, args.rolename)
        controller = KeyboardControl(world, args.autopilot)
        clock = pygame.time.Clock()

        while True:
            clock.tick_busy_loop(60)
            if controller.parse_events(client, world, clock):
                return
            world.tick(clock)
            world.render(display)
            pygame.display.flip()

            frame_bgr = cv2.cvtColor(latest_camera_frame, cv2.COLOR_BGR2RGB)
            overlaid_frame = detect_lanes_and_overlay(frame_bgr)
            cv2.imshow('Lane Detection', overlaid_frame)
            cv2.waitKey(1)

    finally:
        if world and world.recording_enabled:
            client.stop_recorder()
        if world is not None:
            world.destroy()
        pygame.quit()
        cv2.destroyAllWindows()


# ==============================================================================
# -- main() --------------------------------------------------------------------
# ==============================================================================

def main():
    argparser = argparse.ArgumentParser(description='CARLA Lane Detection Client')
    argparser.add_argument('-v', '--verbose', action='store_true', dest='debug',
                            help='print debug information')
    argparser.add_argument('--host', metavar='H', default='127.0.0.1',
                            help='IP of the host server (default: 127.0.0.1)')
    argparser.add_argument('-p', '--port', metavar='P', default=2000, type=int,
                            help='TCP port to listen to (default: 2000)')
    argparser.add_argument('-a', '--autopilot', action='store_true', help='enable autopilot')
    argparser.add_argument('--res', metavar='WIDTHxHEIGHT', default='640x480',
                            help='window resolution (default: 640x480)')
    argparser.add_argument('--filter', metavar='PATTERN', default='vehicle.tesla.model3',
                            help='actor filter (default: "vehicle.tesla.model3")')
    argparser.add_argument('--rolename', metavar='NAME', default='hero',
                            help='actor role name (default: "hero")')
    args = argparser.parse_args()
    args.width, args.height = [int(x) for x in args.res.split('x')]

    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(format='%(levelname)s: %(message)s', level=log_level)
    logging.info('listening to server %s:%s', args.host, args.port)
    print(__doc__)

    try:
        game_loop(args)
    except KeyboardInterrupt:
        print('\nCancelled by user. Bye!')


if __name__ == '__main__':
    main()
