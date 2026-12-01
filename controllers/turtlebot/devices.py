import math

import numpy as np
from controller import Robot

from warebot.config import Config
from warebot.lidar import mend_seams, ray_angles
from warebot.types import LaserScan, Observation, Twist, WheelEncoders


class Devices:
    def __init__(self, robot: Robot, config: Config) -> None:
        self._robot = robot
        self._config = config.robot
        timestep = int(robot.getBasicTimeStep())

        self._left_motor = robot.getDevice("left wheel motor")
        self._right_motor = robot.getDevice("right wheel motor")
        for motor in (self._left_motor, self._right_motor):
            motor.setPosition(math.inf)
            motor.setVelocity(0.0)
        self._max_wheel_speed = self._left_motor.getMaxVelocity()

        self._left_encoder = robot.getDevice("left wheel sensor")
        self._right_encoder = robot.getDevice("right wheel sensor")
        self._left_encoder.enable(timestep)
        self._right_encoder.enable(timestep)

        self._lidar = robot.getDevice("LDS-01")
        self._lidar.enable(timestep)
        rays = self._lidar.getHorizontalResolution()
        field_of_view = self._lidar.getFov()
        self._ray_angles = ray_angles(field_of_view, rays)
        self._ray_cos = np.cos(self._ray_angles)
        self._ray_sin = np.sin(self._ray_angles)

        self._camera = robot.getDevice("camera")
        self._camera_period = max(1, round(config.camera.frame_interval * 1000 / timestep))
        self._camera.enable(timestep * self._camera_period)
        self._steps = 0

    def observe(self) -> Observation:
        wheels = WheelEncoders(self._left_encoder.getValue(), self._right_encoder.getValue())
        self._steps += 1
        image = self._image() if self._steps % self._camera_period == 0 else None
        return Observation(self._robot.getTime(), wheels, self._scan(), image)

    def drive(self, command: Twist) -> None:
        offset = command.angular * self._config.axle_length / 2
        left = (command.linear - offset) / self._config.wheel_radius
        right = (command.linear + offset) / self._config.wheel_radius
        limit = self._max_wheel_speed
        scale = max(1.0, abs(left) / limit, abs(right) / limit)
        self._left_motor.setVelocity(max(-limit, min(limit, left / scale)))
        self._right_motor.setVelocity(max(-limit, min(limit, right / scale)))

    def _scan(self) -> LaserScan:
        measured = mend_seams(np.array(self._lidar.getRangeImage(), dtype=np.float64))
        hit = np.isfinite(measured)
        reach = np.where(hit, measured, 0.0)
        x = reach * self._ray_cos + self._config.lidar_offset
        y = reach * self._ray_sin
        return LaserScan(
            ranges=np.where(hit, np.hypot(x, y), np.inf).astype(np.float32),
            angles=np.where(hit, np.arctan2(y, x), self._ray_angles).astype(np.float32),
            range_min=self._lidar.getMinRange(),
            range_max=self._lidar.getMaxRange(),
        )

    def _image(self) -> np.ndarray:
        width = self._camera.getWidth()
        height = self._camera.getHeight()
        pixels = np.frombuffer(self._camera.getImage(), dtype=np.uint8)
        return pixels.reshape(height, width, 4)[:, :, :3].copy()
