import math

from warebot.geometry import distance
from warebot.types import Point, Pose2D


def apparent_half_width(side: float, yaw: float, along: float) -> float:
    turn = yaw - along
    return side / 2 * (abs(math.cos(turn)) + abs(math.sin(turn)))


def screen_pose(
    camera: Point,
    box: Point,
    half_width: float,
    visible: float,
    side: int,
    gap: float,
    width: float,
) -> Pose2D:
    along = math.atan2(box.y - camera.y, box.x - camera.x)
    reach = distance(camera, box)
    depth = reach - gap
    edge = half_width * (2 * visible - 1) * depth / reach
    lateral = side * (edge + width / 2)
    return Pose2D(
        camera.x + depth * math.cos(along) - lateral * math.sin(along),
        camera.y + depth * math.sin(along) + lateral * math.cos(along),
        along,
    )
