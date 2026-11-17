"""Closed-loop tests: navigator + a kinematic unicycle robot, no ROS needed.

These exercise the exact decision logic the ROS node runs, including planning,
following, replanning, failure handling and stopping. The robot model is a perfect
unicycle (no slip, no inertia), so passing here proves the logic, not the tuning
on a real or Gazebo robot.
"""

import math

import pytest

from nav_test_utils import GridBuilder, corridor_with_wall, run_closed_loop
from warehouse_navigation.controller import ControllerParams
from warehouse_navigation.costmap import Costmap
from warehouse_navigation.navigation_core import (NavigationCore, NavParams, NavState,
                                                  _rate_limit)
from warehouse_navigation.status_codes import NavErrorCode
from warehouse_navigation.transforms import Pose2D, wrap_angle


@pytest.fixture
def room():
    return Costmap(GridBuilder(4.0, 3.0, border=True).build())


@pytest.fixture
def walled():
    return Costmap(corridor_with_wall())


def test_reaches_goal_and_heading_in_empty_room(room):
    core = NavigationCore()
    core.set_goal(3.0, 2.0, math.pi / 2, now=0.0)
    log = run_closed_loop(core, room, Pose2D(0.5, 0.5, 0.0))
    final = log.poses[-1]
    assert core.state is NavState.SUCCEEDED, core.message
    assert math.hypot(final.x - 3.0, final.y - 2.0) <= 0.10
    assert abs(wrap_angle(final.yaw - math.pi / 2)) <= 0.15
    assert NavState.ALIGNING in log.states
    last = log.outputs[-1]
    assert last.linear == 0.0 and last.angular == 0.0


def test_velocity_and_acceleration_limits_respected(room):
    params = NavParams(max_linear_accel=0.5, max_angular_accel=3.0)
    ctrl = ControllerParams(max_linear_speed=0.18, max_angular_speed=1.5)
    core = NavigationCore(params, controller_params=ctrl)
    core.set_goal(3.0, 2.0, None, now=0.0)
    log = run_closed_loop(core, room, Pose2D(0.5, 0.5, math.pi), dt=0.05)
    assert core.state is NavState.SUCCEEDED
    for prev, out in zip(log.outputs, log.outputs[1:]):
        assert abs(out.linear) <= 0.18 + 1e-9 and abs(out.angular) <= 1.5 + 1e-9
        if abs(out.linear) > abs(prev.linear):            # speeding up
            assert abs(out.linear) - abs(prev.linear) <= 0.5 * 0.05 + 1e-9
        if abs(out.angular) > abs(prev.angular) and out.angular * prev.angular >= 0:
            assert abs(out.angular) - abs(prev.angular) <= 3.0 * 0.05 + 1e-9


def test_navigates_around_static_obstacle_without_collision(walled):
    core = NavigationCore()
    core.set_goal(3.0, 0.5, None, now=0.0)
    log = run_closed_loop(core, walled, Pose2D(1.0, 0.5, 0.0), max_time=200.0)
    assert core.state is NavState.SUCCEEDED, core.message
    # Real collision check: the robot disc (r = 0.105 m) never touches an occupied cell.
    for pose in log.poses:
        col, row = walled.grid.world_to_grid(pose.x, pose.y)
        assert walled.distance[row, col] > 0.105
    assert max(p.y for p in log.poses) > 2.2         # it really went through the gap


def test_any_heading_goal_skips_alignment(room):
    core = NavigationCore()
    core.set_goal(2.0, 1.5, None, now=0.0)
    log = run_closed_loop(core, room, Pose2D(0.5, 0.5, 0.0))
    assert core.state is NavState.SUCCEEDED
    assert NavState.ALIGNING not in log.states


def test_unreachable_goal_fails_with_no_valid_path():
    b = GridBuilder(3.0, 3.0, border=True).rect(1.8, 1.8, 2.8, 1.9).rect(1.8, 1.8, 1.9, 2.8)
    core = NavigationCore()
    core.set_goal(2.4, 2.4, None, now=0.0)
    log = run_closed_loop(core, Costmap(b.build()), Pose2D(0.5, 0.5, 0.0))
    assert core.state is NavState.FAILED
    assert core.error_code is NavErrorCode.NO_VALID_PATH
    assert all(o.linear == 0.0 and o.angular == 0.0 for o in log.outputs)


def test_goal_outside_map_fails(room):
    core = NavigationCore()
    core.set_goal(10.0, 0.5, None, now=0.0)
    run_closed_loop(core, room, Pose2D(0.5, 0.5, 0.0))
    assert core.error_code is NavErrorCode.GOAL_OUTSIDE_MAP


def test_waits_for_map_then_fails_with_no_map():
    core = NavigationCore(NavParams(map_wait_timeout=3.0))
    core.set_goal(1.0, 1.0, None, now=0.0)
    log = run_closed_loop(core, None, Pose2D(0.5, 0.5, 0.0))
    assert core.error_code is NavErrorCode.NO_MAP
    assert 3.0 <= log.time <= 3.2
    assert all(o.linear == 0.0 for o in log.outputs)


def test_map_arriving_late_is_used(room):
    core = NavigationCore(NavParams(map_wait_timeout=5.0))
    core.set_goal(2.0, 1.0, None, now=0.0)
    run_closed_loop(core, None, Pose2D(0.5, 0.5, 0.0),
                    costmap_fn=lambda t: room if t > 2.0 else None)
    assert core.state is NavState.SUCCEEDED


def test_pose_loss_stops_immediately_then_fails(room):
    params = NavParams(pose_timeout=1.0)
    core = NavigationCore(params)
    core.set_goal(3.5, 0.5, None, now=0.0)
    lost_at = 4.0
    log = run_closed_loop(core, room, Pose2D(0.5, 0.5, 0.0),
                          pose_fn=lambda t, p: None if t >= lost_at else p)
    assert core.error_code is NavErrorCode.POSE_UNAVAILABLE
    after = [o for t, o in zip(log.times, log.outputs) if t >= lost_at]
    assert after and all(o.linear == 0.0 and o.angular == 0.0 for o in after)
    assert log.time == pytest.approx(lost_at + 1.0, abs=0.11)


def test_short_pose_dropout_is_tolerated(room):
    core = NavigationCore(NavParams(pose_timeout=1.0))
    core.set_goal(3.5, 0.5, None, now=0.0)
    run_closed_loop(core, room, Pose2D(0.5, 0.5, 0.0),
                    pose_fn=lambda t, p: None if 4.0 <= t < 4.5 else p)
    assert core.state is NavState.SUCCEEDED


def test_cancel_stops_robot(room):
    core = NavigationCore()
    core.set_goal(3.5, 0.5, None, now=0.0)
    run_closed_loop(core, room, Pose2D(0.5, 0.5, 0.0), max_time=3.0)
    assert core.active
    assert core.cancel('test cancel')
    out = core.step(3.1, Pose2D(1.0, 0.5, 0.0), room)
    assert core.state is NavState.CANCELLED
    assert out.linear == 0.0 and out.angular == 0.0
    assert not core.cancel()            # nothing left to cancel


def test_stuck_robot_reports_no_progress(room):
    core = NavigationCore(NavParams(progress_timeout=5.0))
    core.set_goal(3.5, 0.5, None, now=0.0)
    log = run_closed_loop(core, room, Pose2D(0.5, 0.5, 0.0), move_fn=lambda t: False)
    assert core.error_code is NavErrorCode.NO_PROGRESS
    assert log.time == pytest.approx(5.0, abs=0.2)


def test_goal_timeout(room):
    core = NavigationCore(NavParams(goal_timeout=4.0))
    core.set_goal(3.5, 2.5, None, now=0.0)
    run_closed_loop(core, room, Pose2D(0.5, 0.5, 0.0))
    assert core.error_code is NavErrorCode.GOAL_TIMEOUT


def test_map_update_blocking_path_triggers_replan(room):
    # A new obstacle appears across the straight route once the robot is moving.
    blocked = Costmap(GridBuilder(4.0, 3.0, border=True).rect(1.9, 0.0, 2.1, 1.8).build())
    core = NavigationCore()
    core.set_goal(3.5, 0.5, None, now=0.0)
    log = run_closed_loop(core, None, Pose2D(0.5, 0.5, 0.0), max_time=200.0,
                          costmap_fn=lambda t: room if t < 2.0 else blocked)
    assert core.state is NavState.SUCCEEDED, core.message
    assert core.replans >= 1
    paths = [o.new_path for o in log.outputs if o.new_path]
    assert len(paths) >= 2
    assert max(p.y for p in log.poses) > 1.8        # detoured over the new wall


def test_robot_stops_on_the_tick_it_decides_to_replan(room):
    blocked = Costmap(GridBuilder(4.0, 3.0, border=True).rect(1.9, 0.0, 2.1, 1.8).build())
    core = NavigationCore()
    core.set_goal(3.5, 0.5, None, now=0.0)
    log = run_closed_loop(core, None, Pose2D(0.5, 0.5, 0.0), max_time=200.0,
                          costmap_fn=lambda t: room if t < 2.0 else blocked)
    states = log.states
    i = next(k for k in range(1, len(states))
             if states[k - 1] is NavState.FOLLOWING and states[k] is NavState.PLANNING)
    assert log.outputs[i].linear == 0.0 and log.outputs[i].angular == 0.0
    assert log.outputs[i].message.startswith('replanning')


def test_endless_blocking_gives_up_with_path_blocked():
    # Two maps whose walls block each other's gap; the map flips every second, so
    # every update invalidates the current path.
    left = Costmap(GridBuilder(4.0, 3.0, border=True).rect(1.9, 0.0, 2.1, 2.2).build())
    right = Costmap(GridBuilder(4.0, 3.0, border=True).rect(1.9, 0.8, 2.1, 3.0).build())
    core = NavigationCore(NavParams(max_replans=3))
    core.set_goal(3.5, 1.5, None, now=0.0)
    run_closed_loop(core, None, Pose2D(0.5, 1.5, 0.0), max_time=200.0,
                    costmap_fn=lambda t: left if int(t) % 2 == 0 else right)
    assert core.state is NavState.FAILED
    assert core.error_code is NavErrorCode.PATH_BLOCKED


def test_new_goal_preempts_old_one(room):
    core = NavigationCore()
    core.set_goal(3.5, 0.5, None, now=0.0)
    log = run_closed_loop(core, room, Pose2D(0.5, 0.5, 0.0), max_time=3.0)
    core.set_goal(0.5, 2.5, None, now=log.time)
    log2 = run_closed_loop(core, room, log.poses[-1], start_time=log.time)
    final = log2.poses[-1]
    assert core.state is NavState.SUCCEEDED
    assert math.hypot(final.x - 0.5, final.y - 2.5) <= 0.10


def test_non_finite_goal_rejected():
    core = NavigationCore()
    assert not core.set_goal(float('nan'), 1.0, None, now=0.0)
    assert core.state is NavState.FAILED
    assert core.error_code is NavErrorCode.INVALID_GOAL


def test_goal_on_box_stops_beside_it():
    b = GridBuilder(3.0, 3.0, border=True).rect(1.4, 1.4, 1.6, 1.6)
    cm = Costmap(b.build())
    core = NavigationCore()
    core.set_goal(1.5, 1.5, None, now=0.0)
    log = run_closed_loop(core, cm, Pose2D(0.5, 1.5, 0.0))
    final = log.poses[-1]
    assert core.state is NavState.SUCCEEDED
    assert final.x < 1.4                      # stopped on the near side of the box
    assert math.hypot(final.x - 1.5, final.y - 1.5) < 0.5


@pytest.mark.parametrize('current,target,delta,expected', [
    (0.0, 0.18, 0.025, 0.025),      # speeding up is limited
    (0.1, 0.18, 0.025, 0.125),
    (0.18, 0.05, 0.025, 0.05),      # slowing down is immediate
    (0.18, 0.0, 0.025, 0.0),        # stopping is immediate
    (1.0, -1.0, 0.15, -0.15),       # reversing goes through zero
])
def test_rate_limit(current, target, delta, expected):
    assert _rate_limit(current, target, delta) == pytest.approx(expected)
