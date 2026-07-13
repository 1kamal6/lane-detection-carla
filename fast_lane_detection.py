#!/usr/bin/env python
"""
CARLA Synthetic Dataset Generator for Ultra Fast Lane Detection
=================================================================

Drives a vehicle through a CARLA town along a randomized route of
waypoints, computes the ground-truth 3D position of every lane
(including neighboring/outer lanes), projects those points into the
RGB camera's 2D image space, filters them against a semantic
segmentation camera to discard points that don't actually land on
drivable surface, and saves image/label pairs in the format expected
by the Ultra Fast Lane Detection (UFLD) training pipeline
(https://github.com/cfzd/Ultra-Fast-Lane-Detection).

Table of Contents
    1. Imports
    2. Global Variables
    3. Global Methods
    4. Classes
        4.1 CarlaSyncMode
        4.2 CarlaGame
        4.3 VehicleManager
        4.4 LaneMarkings
    5. Main

Note: depends on a local `config.py` (CARLA_TOWN, IMAGE_WIDTH/HEIGHT, FPS,
FOV, meters_per_frame, number_of_lanepoints, h_samples, output_directory,
train_gt, junctionMode, isCenter, isThirdPerson, draw3DLanes, isSaving,
images_until_respawn, total_number_of_imagesets, number_of_images) and a
`scripts/` package providing `BufferedImageSaver` and `LabelSaver`. Those
support files weren't included alongside this script, so treat it as
documentation of the dataset-generation architecture rather than a
drop-in runnable tool without reconstructing them.
"""

import glob
import math
import os
import random
import sys
from collections import deque

try:
    sys.path.append(glob.glob('../../carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import carla

try:
    import pygame
except ImportError:
    raise RuntimeError('cannot import pygame, make sure pygame package is installed')

try:
    import numpy as np
except ImportError:
    raise RuntimeError('cannot import numpy, make sure numpy package is installed')

try:
    import queue
except ImportError:
    import Queue as queue

from scripts.buffered_saver import BufferedImageSaver
from scripts.label_saver import LabelSaver
import config as cfg

# ==============================================================================
# -- Global Variables ----------------------------------------------------------
# ==============================================================================

IMAGE_WIDTH = cfg.IMAGE_WIDTH
IMAGE_HEIGHT = cfg.IMAGE_HEIGHT
FPS = cfg.FPS
FOV = cfg.FOV

meters_per_frame = cfg.meters_per_frame
number_of_lanepoints = cfg.number_of_lanepoints

# lanes[0]/[1] = this lane's left/right marking; lanes[2]/[3] = outer
# left/right neighbor lane markings (if they exist and are drivable).
lanes = [deque(maxlen=number_of_lanepoints),
          deque(maxlen=number_of_lanepoints),
          deque(maxlen=number_of_lanepoints),
          deque(maxlen=number_of_lanepoints)]


# ==============================================================================
# -- Global Methods -------------------------------------------------------------
# ==============================================================================

def reshape_image(image):
    array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
    array = np.reshape(array, (image.height, image.width, 4))
    array = array[:, :, :3]
    array = array[:, :, ::-1]
    return array


def draw_image(surface, image, blend=False):
    array = reshape_image(image)
    image_surface = pygame.surfarray.make_surface(array.swapaxes(0, 1))
    if blend:
        image_surface.set_alpha(100)
    surface.blit(image_surface, (0, 0))


def get_font():
    fonts = [x for x in pygame.font.get_fonts()]
    default_font = 'ubuntumono'
    font = default_font if default_font in fonts else fonts[0]
    font = pygame.font.match_font(font)
    return pygame.font.Font(font, 14)


def should_quit():
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            return True
        elif event.type == pygame.KEYUP:
            if event.key == pygame.K_ESCAPE:
                return True
    return False


# ==============================================================================
# -- CarlaSyncMode --------------------------------------------------------------
# ==============================================================================

class CarlaSyncMode(object):
    """
    Context manager to synchronize output from different sensors. Synchronous
    mode is enabled as long as we are inside this context.

        with CarlaSyncMode(world, sensors) as sync_mode:
            while True:
                data = sync_mode.tick(timeout=1.0)
    """

    def __init__(self, world, *sensors, **kwargs):
        self.world = world
        self.sensors = sensors
        self.frame = None
        self.delta_seconds = 1.0 / kwargs.get('fps', FPS)
        self._queues = []
        self._settings = None

    def __enter__(self):
        self._settings = self.world.get_settings()
        self.frame = self.world.apply_settings(carla.WorldSettings(
            no_rendering_mode=False,
            synchronous_mode=True,
            fixed_delta_seconds=self.delta_seconds))

        def make_queue(register_event):
            q = queue.Queue()
            register_event(q.put)
            self._queues.append(q)

        make_queue(self.world.on_tick)
        for sensor in self.sensors:
            make_queue(sensor.listen)
        return self

    def tick(self, timeout):
        self.frame = self.world.tick()
        data = [self._retrieve_data(q, timeout) for q in self._queues]
        assert all(x.frame == self.frame for x in data)
        return data

    def __exit__(self, *args, **kwargs):
        self.world.apply_settings(self._settings)

    def _retrieve_data(self, sensor_queue, timeout):
        while True:
            data = sensor_queue.get(timeout=timeout)
            if data.frame == self.frame:
                return data


# ==============================================================================
# -- CarlaGame -------------------------------------------------------------------
# ==============================================================================

class CarlaGame():
    """
    Main Game Instance to execute carla simulator in pygame.
    """

    def __init__(self):
        self.actor_list = []
        pygame.init()

        self.display = pygame.display.set_mode(
            (IMAGE_WIDTH, IMAGE_HEIGHT), pygame.HWSURFACE | pygame.DOUBLEBUF)
        self.font = get_font()
        self.clock = pygame.time.Clock()

        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(30.0)

        self.world = self.client.load_world(cfg.CARLA_TOWN)
        self.map = self.world.get_map()

        self.lanemarkings = LaneMarkings()
        self.vehiclemanager = VehicleManager()
        self.imagesaver = BufferedImageSaver(
            f'{cfg.output_directory}/{cfg.CARLA_TOWN}/', cfg.number_of_images,
            IMAGE_HEIGHT, IMAGE_WIDTH, 3, '')
        self.labelsaver = LabelSaver(cfg.train_gt)
        self.image_counter = 0

        if cfg.isThirdPerson:
            self.camera_transforms = [
                carla.Transform(carla.Location(x=-4.5, z=2.2), carla.Rotation(pitch=-14.5)),
                carla.Transform(carla.Location(x=-4.0, z=2.2), carla.Rotation(pitch=-18.0))]
        else:
            self.camera_transforms = [
                carla.Transform(carla.Location(x=0.0, z=3.2), carla.Rotation(pitch=-19.5)),   # camera 1
                carla.Transform(carla.Location(x=0.0, z=2.8), carla.Rotation(pitch=-18.5)),    # camera 2
                carla.Transform(carla.Location(x=0.3, z=2.4), carla.Rotation(pitch=-15.0)),    # camera 3
                carla.Transform(carla.Location(x=1.1, z=2.0), carla.Rotation(pitch=-16.5)),    # camera 4
                carla.Transform(carla.Location(x=1.0, z=2.0), carla.Rotation(pitch=-18.5)),    # camera 5
                carla.Transform(carla.Location(x=1.4, z=1.2), carla.Rotation(pitch=-13.5)),    # camera 6
                carla.Transform(carla.Location(x=1.8, z=1.2), carla.Rotation(pitch=-14.5)),    # camera 7
                carla.Transform(carla.Location(x=2.17, z=0.9), carla.Rotation(pitch=-14.5)),   # camera 8
                carla.Transform(carla.Location(x=2.2, z=0.7), carla.Rotation(pitch=-11.5))]    # camera 9

    def reset_vehicle_position(self):
        """
        Resets the vehicle's position on the map. After reset the agent creates
        a new route of (number_of_lanepoints) waypoints to follow along.
        """
        self.start_position = random.choice(self.map.get_spawn_points())
        waypoint = self.map.get_waypoint(self.start_position.location)

        # Initialize lane deques with a fixed number of lanepoints
        for lane in lanes:
            for _ in range(0, number_of_lanepoints):
                lane.append(None)

        # Create n waypoints to have an initial route for the vehicle
        self.waypoint_list = deque(maxlen=number_of_lanepoints)
        for i in range(0, number_of_lanepoints):
            self.waypoint_list.append(waypoint.next(i + meters_per_frame)[0])

        for lanepoint in self.waypoint_list:
            lane_markings = self.lanemarkings.calculate3DLanepoints(self.client, lanepoint)

        camera_index = random.randint(0, len(self.camera_transforms) - 1)
        self.camera_rgb.set_transform(self.camera_transforms[camera_index])
        self.camera_semseg.set_transform(self.camera_transforms[camera_index])
        print("Camera Index: ", camera_index)

        # Draw all 3D lanemarkings in carla simulator
        if cfg.draw3DLanes:
            for i, color in enumerate(self.lanemarkings.colormap_carla):
                for j in range(0, number_of_lanepoints - 1):
                    self.lanemarkings.draw_lanes(
                        self.client, lane_markings[i][j], lane_markings[i][j + 1],
                        self.lanemarkings.colormap_carla[color])

    def detect_lanemarkings(self, new_waypoint, image_semseg):
        """
        Calculate and show all lanes on the road.

        Args:
            new_waypoint: carla.Waypoint. Calculate all the lanemarkings based
                on the new_waypoint, which is the last element from the
                waypoint_list.
            image_semseg: numpy array. Filter lanepoints with semantic
                segmentation camera.
        """
        lanes_list = []    # filtered 2D-Points
        x_lanes_list = []  # only x values of lanes
        lanes_3Dcoords = self.lanemarkings.calculate3DLanepoints(self.client, new_waypoint)

        for lane_3Dcoords in lanes_3Dcoords:
            lane = self.lanemarkings.calculate2DLanepoints(self.camera_rgb, lane_3Dcoords)
            lane = self.lanemarkings.calculateYintersections(lane)
            lane = self.lanemarkings.filter2DLanepoints(lane, image_semseg)
            lanes_list.append(lane)
            x_lanes_list.append(self.lanemarkings.format2DLanepoints(lane))

        return lanes_list, x_lanes_list

    def render_display(self, image, image_semseg, lanes_list, render_lanes=True):
        """
        Renders the images captured from both cameras and shows it on the
        pygame display.

        Args:
            image: numpy array. Shows the 3-channel numpy imagearray on the
                pygame display.
            image_semseg: numpy array. (Currently only used for lane
                filtering, not drawn — kept as an argument for parity with
                blend-debug mode.)
        """
        draw_image(self.display, image)
        # draw_image(self.display, image_semseg, blend=True)  # debug overlay

        # Draw lanepoints of every lane on pygame window
        if render_lanes:
            for i, color in enumerate(self.lanemarkings.colormap):
                if lanes_list[i]:
                    for j in range(len(lanes_list[i])):
                        pygame.draw.circle(
                            self.display, self.lanemarkings.colormap[color], lanes_list[i][j], 3, 2)

        self.display.blit(self.font.render(
            '% 5d FPS ' % self.clock.get_fps(), True, (255, 255, 255)), (8, 10))
        self.display.blit(self.font.render(
            'Dataset % 2d ' % self.imagesaver.reset_count, True, (255, 255, 255)), (20, 30))
        self.display.blit(self.font.render(
            'Map: ' + cfg.CARLA_TOWN, True, (255, 255, 255)), (20, 50))
        pygame.display.flip()

    def execute(self):
        try:
            self.initialize()

            with CarlaSyncMode(self.world, self.camera_rgb, self.camera_semseg, fps=FPS) as self.sync_mode:
                while True:
                    if should_quit():
                        return
                    if self.stop_saving():
                        return
                    self.on_gameloop()

        finally:
            print('Saving files...')
            self.imagesaver.save()
            self.labelsaver.close_file()

            print('Destroying actors and cleaning up.')
            for actor in self.actor_list:
                actor.destroy()
            self.vehiclemanager.destroy()

            pygame.quit()
            print('Done.')

    def initialize(self):
        """Initialize the world and spawn vehicles, cameras and saver."""
        self.blueprint_library = self.world.get_blueprint_library()

        self.start_position = random.choice(self.map.get_spawn_points())
        self.vehicle = self.world.spawn_actor(
            random.choice(self.blueprint_library.filter('vehicle.mustang.mustang')),
            self.start_position)
        self.actor_list.append(self.vehicle)
        self.vehicle.set_simulate_physics(False)

        self.camera_transform = self.camera_transforms[random.randint(0, len(self.camera_transforms) - 1)]

        # Spawn rgb-cam and attach to vehicle
        self.bp_camera_rgb = self.blueprint_library.find('sensor.camera.rgb')
        self.bp_camera_rgb.set_attribute('image_size_x', f'{IMAGE_WIDTH}')
        self.bp_camera_rgb.set_attribute('image_size_y', f'{IMAGE_HEIGHT}')
        self.bp_camera_rgb.set_attribute('fov', f'{FOV}')
        self.camera_rgb_spawnpoint = self.camera_transform
        self.camera_rgb = self.world.spawn_actor(
            self.bp_camera_rgb, self.camera_rgb_spawnpoint, attach_to=self.vehicle)
        self.actor_list.append(self.camera_rgb)

        # Spawn semseg-cam and attach to vehicle
        self.bp_camera_semseg = self.blueprint_library.find('sensor.camera.semantic_segmentation')
        self.bp_camera_semseg.set_attribute('image_size_x', f'{IMAGE_WIDTH}')
        self.bp_camera_semseg.set_attribute('image_size_y', f'{IMAGE_HEIGHT}')
        self.bp_camera_semseg.set_attribute('fov', f'{FOV}')
        self.camera_semseg_spawnpoint = self.camera_transform
        self.camera_semseg = self.world.spawn_actor(
            self.bp_camera_semseg, self.camera_semseg_spawnpoint, attach_to=self.vehicle)
        self.actor_list.append(self.camera_semseg)

        self.reset_vehicle_position()

        # Spawn five random vehicles around the car to create a realistic traffic scenario
        self.vehiclemanager.spawn_vehicles(self.world)

    def on_gameloop(self):
        """
        Determines the logic of movement and what should happen every frame.
        Also adds an image to the image saver and the corresponding label to
        the label saver, if the frame is meant to be saved. In the actual
        implementation the points, which will be saved, are drawn to the
        screen on runtime (not on the saved images).
        """
        self.clock.tick()

        # Advance the simulation and wait for the data.
        snapshot, image_rgb, image_semseg = self.sync_mode.tick(timeout=1.0)

        # Move own vehicle to the next waypoint
        new_waypoint = self.vehiclemanager.move_agent(self.vehicle, self.waypoint_list)

        # Move neighbor vehicles with the same speed as the own vehicle
        self.vehiclemanager.move_vehicles(self.waypoint_list)

        # Detect if junction is ahead
        self.vehiclemanager.detect_junction(self.waypoint_list)

        # Convert and reshape image from Nx1 to shape(720, 1280, 3)
        image_semseg.convert(carla.ColorConverter.CityScapesPalette)
        image_semseg = reshape_image(image_semseg)

        # Calculate all the lanes with the helper class 'LaneMarkings'
        lanes_list, x_lanes_list = self.detect_lanemarkings(new_waypoint, image_semseg)

        # Draw all 3D lanes in carla simulator
        if cfg.draw3DLanes:
            for i, color in enumerate(self.lanemarkings.colormap_carla):
                self.lanemarkings.draw_lanes(
                    self.client, lanes[i][-1], lanes[i][-2], self.lanemarkings.colormap_carla[color])

        # Render the pygame display and show the lanes accordingly
        self.render_display(image_rgb, image_semseg, lanes_list)

        # Save images using buffered imagesaver
        if cfg.isSaving:
            if (not cfg.junctionMode and self.vehiclemanager.junctionInSightCounter <= 0) or cfg.junctionMode:
                self.imagesaver.add_image(image_rgb.raw_data, 'CameraRGB')
                self.labelsaver.add_label(x_lanes_list)
                self.image_counter += 1
                if self.image_counter % cfg.images_until_respawn == 0:
                    self.reset_vehicle_position()

    def stop_saving(self):
        """
        After collecting more than n .npy files, stop saving and close the
        game window.

        Returns True once we collected more than `total_number_of_imagesets`
        batches.
        """
        if self.imagesaver.reset_count > cfg.total_number_of_imagesets - 1:
            print("Data collected...")
            return True
        return False


# ==============================================================================
# -- VehicleManager ---------------------------------------------------------------
# ==============================================================================

class VehicleManager():
    """Helper class to spawn and manage neighbor vehicles."""

    def __init__(self):
        self.deviation_counter = 0.0
        self.vehicles_list = []
        self.vehicleswap_counter = 0
        self.indices_of_vehicles = []
        if not cfg.junctionMode:
            self.junctionInSightCounter = number_of_lanepoints

    def detect_junction(self, waypoint_list):
        """
        Detects whether the upcoming route contains a junction.

        Town04 has a long multi-lane highway, and CARLA doesn't
        distinguish highway access points from junctions there, so a
        different heuristic (counting drivable-direction branches) is used
        for that town instead of the `is_junction` flag other towns rely on.
        `junctionInSightCounter` describes how many upcoming frames should
        be excluded from the saved dataset.

        Args:
            waypoint_list: list. List of waypoints the vehicle will follow next.
        """
        if not cfg.junctionMode:
            if cfg.CARLA_TOWN == ('Town04' or 'Town06'):
                res = [i for i, v in enumerate(waypoint_list) if len(v.next(meters_per_frame)) > 1]
                junction_argument = res[0] < number_of_lanepoints - 15 if res else False
                offset = 20
            else:
                res = [i for i, v in enumerate(waypoint_list) if v.is_junction]
                junction_argument = res[0] < number_of_lanepoints - 15 if res else False
                offset = 0

            # Junctions are not included in the set of training data, so we
            # jump over every image where a junction is in sight.
            if junction_argument:
                self.junctionInSightCounter = number_of_lanepoints - 20 + offset
            else:
                self.junctionInSightCounter -= 1

    def move_agent(self, vehicle, waypoint_list):
        """
        Move the own agent along the given waypoints in waypoint_list.
        After moving to the first position of the list, look out for a new
        future waypoint to append to the list, chosen randomly. The
        waypoint_list always contains a fixed number of waypoints.

        Args:
            vehicle: carla.Actor. Vehicle to move along the given waypoints.
            waypoint_list: list. List of waypoints to move the vehicle along.

        Returns:
            new_waypoint: carla.Waypoint. Appended to the waypoint_list every tick.
        """
        self.deviation_counter += 0.08

        if cfg.isCenter:
            oscillation = 0.2
            angle = 3
        else:
            oscillation = 1
            angle = 10

        anchor = waypoint_list[0 + 6 * int(cfg.isThirdPerson)]
        vehicle.set_transform(carla.Transform(
            anchor.transform.location + anchor.transform.get_right_vector() * oscillation * (
                2 / math.pi * math.asin(math.sin(self.deviation_counter))),
            carla.Rotation(
                pitch=anchor.transform.rotation.pitch,
                yaw=anchor.transform.rotation.yaw + angle * math.sin(self.deviation_counter),
                roll=anchor.transform.rotation.roll)))

        # Look for a new future waypoint to append to the list.
        self.potential_new_waypoints = waypoint_list[-1].next(meters_per_frame)
        new_waypoint = random.choice(self.potential_new_waypoints)
        waypoint_list.append(new_waypoint)

        return new_waypoint

    def spawn_vehicles(self, world):
        """
        Spawns 5 random vehicles on the map. Speed of the vehicles will be
        adjusted later, when they are "attached" to the own car.

        Args:
            world: carla.World. Get the spawnpoints from the world object.
        """
        self.transforms = [
            carla.Transform(carla.Location(-1000, -1000, 0)),
            carla.Transform(carla.Location(-1000, -1010, 0)),
            carla.Transform(carla.Location(-1000, -1020, 0)),
            carla.Transform(carla.Location(-1000, -1030, 0)),
            carla.Transform(carla.Location(-1000, -1040, 0))]

        spawn_points = world.get_map().get_spawn_points()
        vehicles = world.get_blueprint_library().filter('vehicle.*')
        cars = [vehicle for vehicle in vehicles if int(vehicle.get_attribute('number_of_wheels')) == 4]
        random.shuffle(cars)

        for i, car in enumerate(cars[:5]):
            neighbor_vehicle = world.spawn_actor(car, spawn_points[i])
            neighbor_vehicle.set_simulate_physics(False)
            neighbor_vehicle.set_transform(self.transforms[i])
            self.vehicles_list.append(neighbor_vehicle)

    def move_vehicles(self, waypoint_list, frame_counter=50):
        """
        Move the neighbor vehicles with the same speed as the own vehicle.
        Methods are encapsulated in nested functions to prevent calling them
        from outside, since they only should be called all together and not
        individually.

        Args:
            waypoint_list: list. Access the waypoints from the waypoint_list
                to check lane information.
            frame_counter: int. Determines when to randomly swap the
                neighbor vehicles.
        """
        def move_mid_vehicle():
            if waypoint_list[self.waypoint_indices[0]]:
                next_transform = carla.Transform(
                    waypoint_list[self.waypoint_indices[0]].transform.location,
                    waypoint_list[self.waypoint_indices[0]].transform.rotation)
                self.vehicles_list[0].set_transform(next_transform)
            else:
                self.vehicles_list[0].set_transform(self.transforms[0])

        def move_far_left_vehicle():
            wp = waypoint_list[self.waypoint_indices[1]]
            if (wp.get_left_lane() and wp.get_left_lane().lane_type == carla.LaneType.Driving
                    and wp.get_left_lane().transform.rotation == wp.transform.rotation):
                next_transform = carla.Transform(
                    wp.get_left_lane().transform.location, wp.get_left_lane().transform.rotation)
                self.vehicles_list[1].set_transform(next_transform)
            else:
                self.vehicles_list[1].set_transform(self.transforms[1])

        def move_far_right_vehicle():
            wp = waypoint_list[self.waypoint_indices[2]]
            if (wp.get_right_lane() and wp.get_right_lane().lane_type == carla.LaneType.Driving
                    and wp.get_right_lane().transform.rotation == wp.transform.rotation):
                next_transform = carla.Transform(
                    wp.get_right_lane().transform.location, wp.get_right_lane().transform.rotation)
                self.vehicles_list[2].set_transform(next_transform)
            else:
                self.vehicles_list[2].set_transform(self.transforms[2])

        def move_close_left_vehicle():
            wp = waypoint_list[self.waypoint_indices[3]]
            if (wp.get_left_lane() and wp.get_left_lane().lane_type == carla.LaneType.Driving
                    and wp.get_left_lane().transform.rotation == wp.transform.rotation):
                next_transform = carla.Transform(
                    wp.get_left_lane().transform.location, wp.get_left_lane().transform.rotation)
                self.vehicles_list[3].set_transform(next_transform)
            else:
                self.vehicles_list[3].set_transform(self.transforms[3])

        def move_close_right_vehicle():
            wp = waypoint_list[self.waypoint_indices[4]]
            if (wp.get_right_lane() and wp.get_right_lane().lane_type == carla.LaneType.Driving
                    and wp.get_right_lane().transform.rotation == wp.transform.rotation):
                next_transform = carla.Transform(
                    wp.get_right_lane().transform.location, wp.get_right_lane().transform.rotation)
                self.vehicles_list[4].set_transform(next_transform)
            else:
                self.vehicles_list[4].set_transform(self.transforms[4])

        # Each move function is mapped to an index, so we just use the index
        # to move a neighbor vehicle.
        movement_map = {0: move_mid_vehicle,
                         1: move_far_left_vehicle,
                         2: move_far_right_vehicle,
                         3: move_close_left_vehicle,
                         4: move_close_right_vehicle}

        for i in self.indices_of_vehicles:
            movement_map[i]()

        # Randomly swap the cars
        if self.vehicleswap_counter > frame_counter:
            number_of_vehicles = random.randint(0, 5)  # how many cars to spawn?
            self.indices_of_vehicles = random.sample(range(0, 5), number_of_vehicles)  # which vehicles' index?
            self.waypoint_indices = [random.randint(10, 30),  # where to spawn at?
                                      random.randint(20, 30),
                                      random.randint(20, 30),
                                      random.randint(0, 12),
                                      random.randint(0, 12)]

            # Despawn them for a short moment to "clean up" the road.
            for i, vehicle in enumerate(self.vehicles_list):
                vehicle.set_transform(self.transforms[i])

            self.vehicleswap_counter = 0

        self.vehicleswap_counter += 1

    def destroy(self):
        for vehicle in self.vehicles_list:
            vehicle.destroy()


# ==============================================================================
# -- LaneMarkings -----------------------------------------------------------------
# ==============================================================================

class LaneMarkings():
    """Helper class to detect and draw lanemarkings in carla."""

    def __init__(self):
        self.colormap = {'green': (0, 255, 0),
                          'red': (255, 0, 0),
                          'yellow': (255, 255, 0),
                          'blue': (0, 0, 255)}

        self.colormap_carla = {'green': carla.Color(0, 255, 0),
                                'red': carla.Color(255, 0, 0),
                                'yellow': carla.Color(255, 255, 0),
                                'blue': carla.Color(0, 0, 255)}

        # Intrinsic camera matrix needed to convert 3D-world coordinates to 2D-imagepoints
        f = IMAGE_WIDTH / (2 * math.tan(FOV * math.pi / 360))
        c_x = IMAGE_WIDTH / 2
        c_y = IMAGE_HEIGHT / 2
        self.cameraMatrix = np.float32([[f, 0, c_x],
                                         [0, f, c_y],
                                         [0, 0, 1]])

    def draw_points(self, client, point):
        client.get_world().debug.draw_point(
            point + carla.Location(z=0.05), size=0.05,
            life_time=number_of_lanepoints / FPS, persistent_lines=False)

    def draw_lanes(self, client, point0, point1, color):
        if point0 and point1:
            client.get_world().debug.draw_line(
                point0 + carla.Location(z=0.05), point1 + carla.Location(z=0.05), thickness=0.05,
                color=color, life_time=number_of_lanepoints / FPS, persistent_lines=False)

    def calculate3DLanepoints(self, client, lanepoint):
        """
        Calculates the 3-dimensional position of the lane from the
        lanepoint from the information given. The information analyzed is
        the lanemarking type, the lane type, and for the calculation the
        lanepoint (the middle of the actual lane), the lane width, and the
        driving direction of the lanepoint. In addition to the lanemarking
        position, this also calculates the position of respectively
        adjacent lanes. The actual implementation includes contraflow lanes.

        Args:
            client: carla.Client. Used to draw 3-dimensional lanepoints.
            lanepoint: carla.Waypoint. The lanepoint whose lanemarkings
                should be calculated.

        Returns:
            lanes: list of 4 lanelists. 3D positions of every lanemarking of
            the given lanepoint's actual lane, and corresponding neighbor
            lanes if they exist.
        """
        orientationVec = lanepoint.transform.get_forward_vector()
        length = math.sqrt(orientationVec.y * orientationVec.y + orientationVec.x * orientationVec.x)
        abVec = carla.Location(orientationVec.y, -orientationVec.x, 0) / length * 0.5 * lanepoint.lane_width
        right_lanemarking = lanepoint.transform.location - abVec
        left_lanemarking = lanepoint.transform.location + abVec

        if cfg.junctionMode:
            lanes[0].append(left_lanemarking if lanepoint.left_lane_marking.type != carla.LaneMarkingType.NONE else None)
            lanes[1].append(right_lanemarking if lanepoint.right_lane_marking.type != carla.LaneMarkingType.NONE else None)

            # Calculate remaining outer lanes (left and right).
            if lanepoint.get_left_lane() and lanepoint.get_left_lane().left_lane_marking.type != carla.LaneMarkingType.NONE:
                lanes[2].append(lanepoint.transform.location + 3 * abVec)
            else:
                lanes[2].append(None)

            if lanepoint.get_right_lane() and lanepoint.get_right_lane().right_lane_marking.type != carla.LaneMarkingType.NONE:
                lanes[3].append(lanepoint.transform.location - 3 * abVec)
            else:
                lanes[3].append(None)
        else:
            lanes[0].append(left_lanemarking if left_lanemarking else None)
            lanes[1].append(right_lanemarking if right_lanemarking else None)

            # Calculate remaining outer lanes (left and right).
            if lanepoint.get_left_lane() and lanepoint.get_left_lane().lane_type == carla.LaneType.Driving:
                lanes[2].append(lanepoint.transform.location + 3 * abVec)
            else:
                lanes[2].append(None)

            if lanepoint.get_right_lane() and lanepoint.get_right_lane().lane_type == carla.LaneType.Driving:
                lanes[3].append(lanepoint.transform.location - 3 * abVec)
            else:
                lanes[3].append(None)

        return lanes

    def calculate2DLanepoints(self, camera_rgb, lane_list):
        """
        Transforms the 3D-lanepoint coordinates to 2D-imagepoint
        coordinates. If there's a large gap in the list (None values), the
        list is split into two flat_lane_lists so the lanepoints are
        calculated and shown properly across the gap.

        Args:
            camera_rgb: carla.Actor. Used to calculate the extrinsic matrix
                via its inverse transform.
            lane_list: list. A lane's 3D-lanepoint coordinates (x, y, z).

        Returns:
            List of 2D-points as (x, y) tuples.
        """
        flat_lane_list_a = []
        flat_lane_list_b = []
        lane_list = list(filter(lambda x: x is not None, lane_list))

        if lane_list:
            last_lanepoint = lane_list[0]
            for lanepoint in lane_list:
                if lanepoint and last_lanepoint:
                    distance = math.sqrt(
                        math.pow(lanepoint.x - last_lanepoint.x, 2)
                        + math.pow(lanepoint.y - last_lanepoint.y, 2)
                        + math.pow(lanepoint.z - last_lanepoint.z, 2))

                    # Check if there's a hole in the list.
                    if distance > meters_per_frame * 3:
                        flat_lane_list_b = flat_lane_list_a
                        flat_lane_list_a = []
                        last_lanepoint = lanepoint
                        continue

                    last_lanepoint = lanepoint
                    flat_lane_list_a.append([lanepoint.x, lanepoint.y, lanepoint.z, 1.0])
        else:
            flat_lane_list_a.append([None, None, None, None])

        x_coord, y_coord = self._project_points(camera_rgb, flat_lane_list_a)

        if flat_lane_list_b:
            new_x_coord, new_y_coord = self._project_points(camera_rgb, flat_lane_list_b)
            old_x_coord = np.insert(x_coord, 0, -1)
            old_y_coord = np.insert(y_coord, 0, -1)
            x_coord = np.concatenate((new_x_coord, old_x_coord), axis=None)
            y_coord = np.concatenate((new_y_coord, old_y_coord), axis=None)

        return list(zip(x_coord, y_coord))

    def _project_points(self, camera_rgb, flat_lane_list):
        """Project one contiguous list of homogeneous 3D points to 2D pixel coords."""
        if not flat_lane_list:
            return [], []

        world_points = np.float32(flat_lane_list).T

        # This (4, 4) matrix transforms the points from world to sensor coordinates.
        world_2_camera = np.array(camera_rgb.get_transform().get_inverse_matrix())

        # Transform the points from world space to camera space.
        sensor_points = np.dot(world_2_camera, world_points)

        # Change from UE4's coordinate system to a "standard" one: (x, y, z) -> (y, -z, x)
        point_in_camera_coords = np.array([sensor_points[1], sensor_points[2] * -1, sensor_points[0]])

        # Use the intrinsic matrix to do the actual 3D -> 2D projection.
        points_2d = np.dot(self.cameraMatrix, point_in_camera_coords)

        # Normalize the x, y values by the 3rd value.
        points_2d = np.array([points_2d[0, :] / points_2d[2, :],
                               points_2d[1, :] / points_2d[2, :],
                               points_2d[2, :]])
        points_2d = points_2d.T

        # Discard points that are off-screen or behind the camera projection plane.
        points_in_canvas_mask = ((points_2d[:, 0] > 0.0) & (points_2d[:, 0] < IMAGE_WIDTH) &
                                  (points_2d[:, 1] > 0.0) & (points_2d[:, 1] < IMAGE_HEIGHT) &
                                  (points_2d[:, 2] > 0.0))
        points_2d = points_2d[points_in_canvas_mask]

        x_coord = points_2d[:, 0].astype(int)
        y_coord = points_2d[:, 1].astype(int)
        return x_coord, y_coord

    def calculateYintersections(self, lane_list):
        """
        Transforms the 2D-image coordinates to the input format required by
        the deep learning model, where only the y-values in fixed steps
        (`cfg.h_samples`) are needed. This is done by intersecting the line
        of the two points enclosing the y-value with the line f(x) = y. For
        the lower part of the image, if there's no enclosing pair of
        points, the intersection is calculated from the first existing
        point instead. This can be inaccurate near junctions, but since
        junction frames are excluded from the training data anyway, that's
        acceptable.

        Args:
            lane_list: list. A lane's 2D-image coordinates (x, y).

        Returns:
            List of (x, h_sample) tuples in the format expected by the deep
            learning algorithm, where x = -2 marks "no lane point here".
        """
        x_coord = []
        gap = False

        if len(lane_list) > 2:
            last_point = lane_list[0]
            for xy_val in lane_list:
                if last_point == xy_val:
                    continue
                if xy_val[0] == -1:
                    gap = True
                    continue
                if last_point[0] == -1:
                    gap = True
                    last_point = [0.5 * IMAGE_WIDTH, IMAGE_HEIGHT - 1]

                for y_value in reversed(cfg.h_samples):
                    if gap and (last_point[1] >= y_value and xy_val[1] < y_value):
                        x_coord.append(-2)
                    elif (last_point == lane_list[0] and last_point[1] < y_value) and last_point[1] < IMAGE_HEIGHT - 0.4 * IMAGE_HEIGHT:
                        x_coord.append(-2)
                    elif (last_point[1] >= y_value and xy_val[1] < y_value) or (
                            last_point == lane_list[0] and last_point[1] < y_value) and last_point[1] >= IMAGE_HEIGHT - 0.4 * IMAGE_HEIGHT:
                        if last_point[1] - xy_val[1] == 0:
                            intersection = last_point[1]
                        else:
                            intersection = xy_val[0] + ((y_value - xy_val[1]) * (last_point[0] - xy_val[0])) / (last_point[1] - xy_val[1])
                        x_coord.append(-2 if (intersection >= IMAGE_WIDTH or intersection < 0) else int(intersection))
                        gap = False
                last_point = xy_val

            while len(x_coord) < len(cfg.h_samples):
                x_coord.append(-2)
            return list(zip(reversed(x_coord), cfg.h_samples))

        return list(zip([-2 for _ in cfg.h_samples], cfg.h_samples))

    def filter2DLanepoints(self, lane_list, image):
        """
        Removes calculated 2D-lanepoints from the lane_list that fall on,
        e.g., a house or wall, using the semantic segmentation camera.

        Args:
            lane_list: list. A lane's lanepoints, checked against semantic
                tags like road or roadline.
            image: numpy array. Semantic segmentation image providing the
                color labels used to identify road / roadline / etc.

        Returns:
            filtered_lane_list: every point on a road or roadline, but not
            on a building or wall.
        """
        filtered_lane_list = []
        for lanepoint in lane_list:
            x = lanepoint[0]
            y = lanepoint[1]
            if (np.any(image[y][x] == (128, 64, 128), axis=-1) or   # Road
                    np.any(image[y][x] == (157, 234, 50), axis=-1) or   # Roadline
                    np.any(image[y][x] == (244, 35, 232), axis=-1) or   # Sidewalk
                    np.any(image[y][x] == (220, 220, 0), axis=-1) or    # Traffic sign
                    np.any(image[y][x] == (0, 0, 142), axis=-1)):       # Vehicle
                filtered_lane_list.append(lanepoint)
            else:
                filtered_lane_list.append((-2, y))
        return filtered_lane_list

    def format2DLanepoints(self, lane_list):
        """
        Args:
            lane_list: list. A lane's lanepoints.

        Returns:
            x_lane_list: the x-coordinates extracted from lane_list, i.e.
            [(x0,y0),(x1,y1),...,(xn,yn)] -> [x0, x1, ..., xn]
        """
        x_lane_list = []
        for lanepoint in lane_list:
            x_lane_list.append(lanepoint[0])
        return x_lane_list


# ==============================================================================
# -- Main -----------------------------------------------------------------------
# ==============================================================================

def main():
    carlaGame = CarlaGame()
    carlaGame.execute()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nCancelled by user. Bye!')
