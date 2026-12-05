import dataclasses
import math

import pytest

from warebot.config import load_config
from warebot.localization.odometry import OdometryLocalizer, WheelOdometry, compose
from warebot.types import LaserScan, Observation, Pose2D, WheelEncoders

LOCALIZATION = load_config().localization
RADIUS = LOCALIZATION.wheel_radius
AXLE = LOCALIZATION.axle_length


def observation(left: float, right: float) -> Observation:
    empty = LaserScan(ranges=[], angles=[], range_min=0.12, range_max=3.5)
    return Observation(0.0, WheelEncoders(left, right), empty)


def test_first_reading_only_sets_the_reference():
    odometry = WheelOdometry(RADIUS, AXLE)

    assert odometry.update(WheelEncoders(5.0, -3.0)) == Pose2D(0.0, 0.0, 0.0)


def test_equal_wheel_turns_drive_straight():
    odometry = WheelOdometry(RADIUS, AXLE)
    odometry.update(WheelEncoders(1.0, 1.0))

    motion = odometry.update(WheelEncoders(3.0, 3.0))

    assert motion.x == pytest.approx(2.0 * RADIUS)
    assert motion.y == pytest.approx(0.0)
    assert motion.theta == pytest.approx(0.0)


def test_opposite_wheel_turns_spin_on_the_spot():
    odometry = WheelOdometry(RADIUS, AXLE)
    odometry.update(WheelEncoders(0.0, 0.0))

    motion = odometry.update(WheelEncoders(-1.0, 1.0))

    assert motion.x == pytest.approx(0.0)
    assert motion.y == pytest.approx(0.0)
    assert motion.theta == pytest.approx(2.0 * RADIUS / AXLE)


def test_constant_wheel_speeds_follow_the_exact_arc():
    left, right = 4.0, 6.0
    odometry = WheelOdometry(RADIUS, AXLE)
    odometry.update(WheelEncoders(0.0, 0.0))

    motion = odometry.update(WheelEncoders(left, right))

    turned = (right - left) * RADIUS / AXLE
    turning_radius = (left + right) / 2 * RADIUS / turned
    assert motion.theta == pytest.approx(turned)
    assert motion.x == pytest.approx(turning_radius * math.sin(turned))
    assert motion.y == pytest.approx(turning_radius * (1 - math.cos(turned)))


def test_one_step_matches_many_small_steps():
    single = WheelOdometry(RADIUS, AXLE)
    single.update(WheelEncoders(0.0, 0.0))
    stepped = WheelOdometry(RADIUS, AXLE)
    pose = Pose2D(0.0, 0.0, 0.0)

    for i in range(101):
        pose = compose(pose, stepped.update(WheelEncoders(0.03 * i, 0.05 * i)))
    whole = single.update(WheelEncoders(3.0, 5.0))

    assert pose.x == pytest.approx(whole.x)
    assert pose.y == pytest.approx(whole.y)
    assert pose.theta == pytest.approx(whole.theta)


def test_missing_readings_are_ignored():
    odometry = WheelOdometry(RADIUS, AXLE)

    assert odometry.update(WheelEncoders(math.nan, math.nan)) == Pose2D(0.0, 0.0, 0.0)
    odometry.update(WheelEncoders(2.0, 2.0))
    assert odometry.update(WheelEncoders(math.nan, 9.0)) == Pose2D(0.0, 0.0, 0.0)
    assert odometry.update(WheelEncoders(3.0, 3.0)).x == pytest.approx(RADIUS)


def test_compose_moves_in_the_robot_frame():
    pose = compose(Pose2D(1.0, 2.0, math.pi / 2), Pose2D(0.5, 0.1, math.pi))

    assert pose.x == pytest.approx(0.9)
    assert pose.y == pytest.approx(2.5)
    assert pose.theta == pytest.approx(-math.pi / 2)


def test_localizer_starts_at_the_origin_and_accumulates_motion():
    localizer = OdometryLocalizer(LOCALIZATION)

    assert localizer.update(observation(0.0, 0.0), None) == Pose2D(0.0, 0.0, 0.0)
    pose = localizer.update(observation(10.0, 10.0), None)

    assert pose.x == pytest.approx(10.0 * RADIUS)
    assert pose.y == pytest.approx(0.0)


def test_localizer_drifts_with_a_wrong_axle_length():
    wrong = dataclasses.replace(LOCALIZATION, axle_length=AXLE * 1.05)
    localizer = OdometryLocalizer(wrong)
    localizer.update(observation(0.0, 0.0), None)

    spin = math.pi * AXLE / RADIUS / 2
    pose = localizer.update(observation(-spin, spin), None)

    assert pose.theta == pytest.approx(math.pi / 1.05)
