import math

import pytest

from warebot.planning.transforms import Pose2D, compose, inverse, wrap_angle


@pytest.mark.parametrize(
    "angle,expected",
    [
        (0.0, 0.0),
        (math.pi / 2, math.pi / 2),
        (3 * math.pi / 2, -math.pi / 2),
        (-3 * math.pi / 2, math.pi / 2),
        (4 * math.pi + 0.1, 0.1),
        (math.pi, -math.pi),
    ],
)
def test_wrap_angle(angle, expected):
    assert wrap_angle(angle) == pytest.approx(expected)


def test_compose_map_odom_base():
    # odom sits at (-2, -0.5) in map, rotated 90 deg; robot is 1 m ahead in odom.
    map_odom = Pose2D(-2.0, -0.5, math.pi / 2)
    odom_base = Pose2D(1.0, 0.0, 0.0)
    robot = compose(map_odom, odom_base)
    assert robot.x == pytest.approx(-2.0)
    assert robot.y == pytest.approx(0.5)
    assert robot.yaw == pytest.approx(math.pi / 2)


def test_inverse_undoes_compose():
    a = Pose2D(1.5, -0.7, 2.1)
    ident = compose(a, inverse(a))
    assert ident.x == pytest.approx(0.0, abs=1e-12)
    assert ident.y == pytest.approx(0.0, abs=1e-12)
    assert ident.yaw == pytest.approx(0.0, abs=1e-12)
