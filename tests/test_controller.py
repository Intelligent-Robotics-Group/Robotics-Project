import math

import pytest

from warebot.planning.controller import ControllerParams, PurePursuitController
from warebot.planning.transforms import Pose2D


def make(path, **kw):
    c = PurePursuitController(ControllerParams(**kw))
    c.set_path(path)
    return c


def test_aligned_on_straight_path_drives_full_speed():
    c = make([(0.0, 0.0), (3.0, 0.0)])
    out = c.compute(Pose2D(0.5, 0.0, 0.0))
    assert out.linear == pytest.approx(0.18)
    assert out.angular == pytest.approx(0.0, abs=1e-9)
    assert not out.rotating_in_place
    assert out.remaining == pytest.approx(2.5)
    assert out.cross_track_error == pytest.approx(0.0)


def test_path_behind_robot_rotates_in_place_toward_it():
    c = make([(0.0, 0.0), (0.0, 2.0)])  # path heads +y
    out = c.compute(Pose2D(0.0, 0.0, 0.0))  # robot faces +x, path is to its left
    assert out.rotating_in_place
    assert out.linear == 0.0
    assert out.angular > 0.0  # counter-clockwise = left
    out = c.compute(Pose2D(0.0, 0.0, math.pi))  # facing -x: path is to its right
    assert out.angular < 0.0


def test_offset_robot_steers_back_onto_path():
    c = make([(0.0, 0.0), (3.0, 0.0)])
    above = c.compute(Pose2D(1.0, 0.1, 0.0))
    assert above.angular < 0.0 and above.cross_track_error == pytest.approx(0.1)
    c2 = make([(0.0, 0.0), (3.0, 0.0)])
    below = c2.compute(Pose2D(1.0, -0.1, 0.0))
    assert below.angular > 0.0


def test_pure_pursuit_curvature():
    c = make([(0.0, 0.0), (3.0, 0.0)], lookahead_distance=0.3)
    pose = Pose2D(1.0, 0.1, 0.2)
    out = c.compute(pose)
    lx, ly = out.lookahead
    ld = math.hypot(lx - pose.x, ly - pose.y)
    alpha = math.atan2(ly - pose.y, lx - pose.x) - pose.yaw
    assert out.angular / out.linear == pytest.approx(2 * math.sin(alpha) / ld)


def test_saturation_scales_both_speeds_and_keeps_curvature():
    c = make(
        [(0.0, 0.0), (0.2, 0.0), (0.2, 2.0)],
        max_angular_speed=0.3,
        lookahead_distance=0.15,
        rotate_in_place_angle=1.2,
    )
    out = c.compute(Pose2D(0.1, 0.0, 0.0))
    assert abs(out.angular) == pytest.approx(0.3)
    unsat = make(
        [(0.0, 0.0), (0.2, 0.0), (0.2, 2.0)],
        max_angular_speed=100.0,
        lookahead_distance=0.15,
        rotate_in_place_angle=1.2,
    )
    ref = unsat.compute(Pose2D(0.1, 0.0, 0.0))
    assert out.angular / out.linear == pytest.approx(ref.angular / ref.linear)
    assert out.linear < ref.linear


def test_slows_down_near_end_but_not_below_minimum():
    c = make([(0.0, 0.0), (1.0, 0.0)], slowdown_distance=0.4)
    mid = c.compute(Pose2D(0.8, 0.0, 0.0))  # 0.2 m to go
    assert mid.linear == pytest.approx(0.09)
    end = c.compute(Pose2D(0.999, 0.0, 0.0))
    assert end.linear == pytest.approx(0.03)


def test_progress_never_jumps_backwards_on_a_hairpin():
    # Out along y = 0, back along y = 0.2. When the robot is on the outbound leg,
    # the return leg is closer in places but must not capture it.
    path = [(0.0, 0.0), (2.0, 0.0), (2.0, 0.2), (0.0, 0.2)]
    c = make(path, lookahead_distance=0.3)
    c.compute(Pose2D(1.5, 0.0, 0.0))
    out = c.compute(Pose2D(1.6, 0.09, 0.0))  # nearer y = 0 leg still
    assert out.remaining > 2.0
    assert c.progress == pytest.approx(1.6, abs=0.05)


def test_point_at_interpolates():
    c = make([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)])
    assert c.point_at(0.5) == pytest.approx((0.5, 0.0))
    assert c.point_at(1.5) == pytest.approx((1.0, 0.5))
    assert c.point_at(10.0) == (1.0, 1.0)


def test_set_path_requires_two_points():
    with pytest.raises(ValueError):
        PurePursuitController().set_path([(0.0, 0.0)])


def drive(controller, pose, seconds, dt=0.05):
    for _ in range(round(seconds / dt)):
        out = controller.compute(pose)
        pose = Pose2D(
            pose.x + out.linear * math.cos(pose.yaw) * dt,
            pose.y + out.linear * math.sin(pose.yaw) * dt,
            pose.yaw + out.angular * dt,
        )
    return pose


@pytest.mark.parametrize("first_leg", [1.0, 1.95, 3.5])
def test_corner_after_a_long_segment_is_taken(first_leg):
    c = make([(0.0, 0.0), (first_leg, 0.0), (first_leg, 1.5)])
    pose = drive(c, Pose2D(0.0, 0.0, 0.0), seconds=60.0)
    assert math.hypot(pose.x - first_leg, pose.y - 1.5) < 0.1
