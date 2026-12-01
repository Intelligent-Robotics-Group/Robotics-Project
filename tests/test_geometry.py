import math

import pytest

from warebot.geometry import distance, wrap_angle
from warebot.types import Point, Pose2D


@pytest.mark.parametrize(
    ("angle", "expected"),
    [
        (0.0, 0.0),
        (math.pi, -math.pi),
        (1.5 * math.pi, -0.5 * math.pi),
        (-1.5 * math.pi, 0.5 * math.pi),
        (2 * math.pi, 0.0),
    ],
)
def test_wrap_angle_stays_within_half_turn(angle, expected):
    assert wrap_angle(angle) == pytest.approx(expected)


def test_project_adds_bearing_to_heading():
    pose = Pose2D(1.0, 2.0, math.pi / 2)

    point = pose.project(bearing=math.pi / 2, distance=2.0)

    assert (point.x, point.y) == pytest.approx((-1.0, 2.0))


def test_distance():
    assert distance(Point(1.0, 1.0), Point(4.0, 5.0)) == pytest.approx(5.0)
