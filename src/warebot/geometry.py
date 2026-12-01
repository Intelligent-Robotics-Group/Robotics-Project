import math

from warebot.types import Point


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def distance(a: Point, b: Point) -> float:
    return math.hypot(b.x - a.x, b.y - a.y)
