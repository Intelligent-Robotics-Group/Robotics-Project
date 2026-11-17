import math

import pytest

from warehouse_navigation.transforms import (Pose2D, compose, inverse, is_zero_quaternion,
                                             quaternion_from_yaw, wrap_angle,
                                             yaw_from_quaternion)


@pytest.mark.parametrize('angle,expected', [
    (0.0, 0.0), (math.pi / 2, math.pi / 2), (3 * math.pi / 2, -math.pi / 2),
    (-3 * math.pi / 2, math.pi / 2), (4 * math.pi + 0.1, 0.1), (math.pi, -math.pi),
])
def test_wrap_angle(angle, expected):
    assert wrap_angle(angle) == pytest.approx(expected)


@pytest.mark.parametrize('yaw', [0.0, 0.3, -1.2, math.pi / 2, 3.0, -3.0])
def test_yaw_quaternion_round_trip(yaw):
    assert yaw_from_quaternion(*quaternion_from_yaw(yaw)) == pytest.approx(yaw)


def test_yaw_ignores_small_roll():
    # Quaternion for roll = 0.05 rad then yaw = 1.0 rad (ZYX order).
    cr, sr = math.cos(0.025), math.sin(0.025)
    cy, sy = math.cos(0.5), math.sin(0.5)
    q = (sr * cy, sr * sy, cr * sy, cr * cy)
    assert yaw_from_quaternion(*q) == pytest.approx(1.0, abs=1e-9)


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


def test_zero_quaternion_means_any_heading():
    assert is_zero_quaternion(0.0, 0.0, 0.0, 0.0)
    assert not is_zero_quaternion(*quaternion_from_yaw(0.0))
