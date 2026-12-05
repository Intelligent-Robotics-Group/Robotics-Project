import math

from warebot.config import LocalizationConfig
from warebot.geometry import wrap_angle
from warebot.grid import OccupancyGrid
from warebot.types import Observation, Pose2D, WheelEncoders

ORIGIN = Pose2D(0.0, 0.0, 0.0)


class WheelOdometry:
   
    def __init__(self, wheel_radius: float, axle_length: float) -> None:
        self._wheel_radius = wheel_radius
        self._axle_length = axle_length
        self._last: WheelEncoders | None = None

    def update(self, wheels: WheelEncoders) -> Pose2D:
        if not (math.isfinite(wheels.left) and math.isfinite(wheels.right)):
            return ORIGIN
        last, self._last = self._last, wheels
        if last is None:
            return ORIGIN
        left = (wheels.left - last.left) * self._wheel_radius
        right = (wheels.right - last.right) * self._wheel_radius
        travelled = (left + right) / 2
        turned = (right - left) / self._axle_length
        chord = travelled if abs(turned) < 1e-9 else 2 * travelled / turned * math.sin(turned / 2)
        return Pose2D(chord * math.cos(turned / 2), chord * math.sin(turned / 2), turned)


def compose(pose: Pose2D, motion: Pose2D) -> Pose2D:
    cos = math.cos(pose.theta)
    sin = math.sin(pose.theta)
    return Pose2D(
        pose.x + cos * motion.x - sin * motion.y,
        pose.y + sin * motion.x + cos * motion.y,
        wrap_angle(pose.theta + motion.theta),
    )


class OdometryLocalizer:

    def __init__(self, config: LocalizationConfig, start: Pose2D = ORIGIN) -> None:
        self._odometry = WheelOdometry(config.wheel_radius, config.axle_length)
        self.pose = start

    def update(self, observation: Observation, grid: OccupancyGrid) -> Pose2D:
        self.pose = compose(self.pose, self._odometry.update(observation.wheels))
        return self.pose
