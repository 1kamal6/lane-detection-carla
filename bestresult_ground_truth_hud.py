from __future__ import print_function
import glob
import os
import sys
import threading
from queue import Queue
import numpy as np

try:
    sys.path.append(glob.glob('../carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import carla
import pygame
import cv2
import random
import weakref
from collections import deque

class LaneInvasionSensor:
    def __init__(self, parent_actor, display):
        self.sensor = None
        self._parent = parent_actor
        self.display = display
        self.message = None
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
        self.message = "Lane invasion detected!"
        print(self.message)

    def render_message(self):
        if self.message:
            font = pygame.font.SysFont("Arial", 24)
            invasion_text = font.render(self.message, True, (255, 0, 0))
            self.display.blit(invasion_text, (10, 70))
            self.message = None

class CollisionSensor:
    def __init__(self, parent_actor):
        self.sensor = None
        self._parent = parent_actor
        world = self._parent.get_world()
        bp = world.get_blueprint_library().find('sensor.other.collision')
        self.sensor = world.spawn_actor(bp, carla.Transform(), attach_to=self._parent)
        weak_self = weakref.ref(self)
        self.sensor.listen(lambda event: CollisionSensor._on_collision(weak_self, event))

    @staticmethod
    def _on_collision(weak_self, event):
        self = weak_self()
        if not self:
            return
        print("Collision detected!", event)

class LaneBoundaryDetection:
    def __init__(self, world, vehicle, display):
        self.world = world
        self.vehicle = vehicle
        self.map = world.get_map()
        self.display = display
        self.camera_image = np.zeros((480, 640, 3), dtype=np.uint8)
        self.image_ready = False
        self.queue = Queue()
        self.process_thread = threading.Thread(target=self.process_images)
        self.process_thread.daemon = True
        self.process_thread.start()

    def update_image(self, image):
        try:
            array = np.frombuffer(image.raw_data, dtype=np.uint8)
            array = np.reshape(array, (image.height, image.width, 4))[:, :, :3]
            self.queue.put(array[:, :, ::-1])
        except Exception as e:
            print(f"Error updating camera image: {e}")

    def process_images(self):
        while True:
            if not self.queue.empty():
                self.camera_image = self.queue.get()
                self.image_ready = True

    def process_lane(self):
        if not self.image_ready:
            return np.zeros((480, 640, 3), dtype=np.uint8)

        location = self.vehicle.get_location()
        waypoint = self.map.get_waypoint(location, project_to_road=True, lane_type=carla.LaneType.Driving)

        if waypoint is None:
            return np.zeros((480, 640, 3), dtype=np.uint8)

        left_marking = waypoint.left_lane_marking
        right_marking = waypoint.right_lane_marking

        output_image = self.camera_image.copy()

        if left_marking and left_marking.type != carla.LaneMarkingType.NONE:
            pygame.draw.line(self.display, (0, 255, 0), (320, 360), (300, 300), 2)

        if right_marking and right_marking.type != carla.LaneMarkingType.NONE:
            pygame.draw.line(self.display, (255, 0, 0), (320, 360), (340, 300), 2)

        return output_image

    def render_lane_boundaries(self):
        output_image = self.process_lane()
        surface = pygame.surfarray.make_surface(output_image.swapaxes(0, 1))
        self.display.blit(surface, (0, 0))

class LaneDeviationSensor:
    def __init__(self, vehicle):
        self.vehicle = vehicle
        self.map = vehicle.get_world().get_map()

    def check_lane_deviation(self):
        location = self.vehicle.get_location()
        waypoint = self.map.get_waypoint(location, project_to_road=True, lane_type=carla.LaneType.Driving)

        if waypoint is None:
            return None, 0

        lane_center = waypoint.transform.location
        deviation = abs(location.x - lane_center.x) + abs(location.y - lane_center.y)
        return deviation

    def render_deviation_marker(self, display, deviation):
        font = pygame.font.SysFont("Arial", 24)
        color = (255, 0, 0) if deviation > 0.5 else (0, 255, 0)
        deviation_text = font.render(f"Lane Deviation: {deviation:.2f}m", True, color)
        display.blit(deviation_text, (10, 100))

class HUD:
    def __init__(self, vehicle, display):
        self.vehicle = vehicle
        self.display = display

    def render(self):
        velocity = self.vehicle.get_velocity()
        speed = (3.6 * ((velocity.x**2 + velocity.y**2 + velocity.z**2)**0.5))  # Convert m/s to km/h
        control = self.vehicle.get_control()
        steer = control.steer

        font = pygame.font.SysFont("Arial", 24)

        speed_text = font.render(f"Speed: {speed:.2f} km/h", True, (255, 255, 255))
        self.display.blit(speed_text, (10, 10))

        steer_text = font.render(f"Steering Angle: {steer:.2f}", True, (255, 255, 255))
        self.display.blit(steer_text, (10, 40))

def game_loop():
    pygame.init()
    display = pygame.display.set_mode((640, 480))

    client = carla.Client('127.0.0.1', 2000)
    client.set_timeout(30.0)

    try:
        world = client.get_world()
        map = world.get_map()
        spawn_points = map.get_spawn_points()
        vehicle_blueprint = world.get_blueprint_library().filter('vehicle.tesla.model3')[0]
        spawn_point = random.choice(spawn_points) if spawn_points else carla.Transform()
        actor = world.try_spawn_actor(vehicle_blueprint, spawn_point)

        if actor is None:
            print("Failed to spawn the vehicle.")
            return

        collision_sensor = CollisionSensor(actor)
        lane_sensor = LaneInvasionSensor(actor, display)
        lane_boundary_detection = LaneBoundaryDetection(world, actor, display)
        lane_deviation_sensor = LaneDeviationSensor(actor)
        hud = HUD(actor, display)

        camera_bp = world.get_blueprint_library().find('sensor.camera.rgb')
        camera_bp.set_attribute('image_size_x', '640')
        camera_bp.set_attribute('image_size_y', '480')
        camera_bp.set_attribute('fov', '110')

        camera_transform = carla.Transform(carla.Location(x=-5, z=2.5))
        camera = world.spawn_actor(camera_bp, camera_transform, attach_to=actor)

        camera.listen(lambda image: lane_boundary_detection.update_image(image))

        clock = pygame.time.Clock()

        while True:
            clock.tick(30)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return

            keys = pygame.key.get_pressed()
            control = carla.VehicleControl()

            if keys[pygame.K_w]:
                control.throttle = 1.0
            if keys[pygame.K_s]:
                control.brake = 1.0
            if keys[pygame.K_a]:
                control.steer = -1.0
            if keys[pygame.K_d]:
                control.steer = 1.0

            actor.apply_control(control)
            deviation = lane_deviation_sensor.check_lane_deviation()

            display.fill((0, 0, 0))  # Clear the display

            lane_boundary_detection.render_lane_boundaries()
            lane_deviation_sensor.render_deviation_marker(display, deviation)
            lane_sensor.render_message()
            hud.render()

            pygame.display.flip()

    finally:
        pygame.quit()
        if actor:
            actor.destroy()


def main():
    game_loop()


if __name__ == "__main__":
    main()
