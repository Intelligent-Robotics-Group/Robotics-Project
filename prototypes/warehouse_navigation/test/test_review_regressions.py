"""Regressions from the independent navigation review; no ROS required."""
import math

import numpy as np
import pytest

from nav_test_utils import GridBuilder, run_closed_loop
from warehouse_navigation.astar import AStarPlanner, PlanStatus
from warehouse_navigation.costmap import Costmap
from warehouse_navigation.navigation_core import NavigationCore, NavParams, NavState
from warehouse_navigation.occupancy_grid import OccupancyGridMap
from warehouse_navigation.transforms import Pose2D


def exact_clearance(grid, pose):
    """Independent disc/square oracle for the axis-aligned regression maps."""
    rr, cc = np.where(grid.occupied)
    res = grid.resolution
    dx = np.maximum(np.maximum(cc*res-pose.x, pose.x-(cc+1)*res), 0)
    dy = np.maximum(np.maximum(rr*res-pose.y, pose.y-(rr+1)*res), 0)
    return float(np.min(np.hypot(dx, dy)))


def test_escape_through_occupied_strip_is_rejected():
    b = GridBuilder(1.5, 1.5)
    for rect in [(.95,.8,1.05,1.1), (.8,1.15,.85,1.45),
                 (.85,.55,1.1,.7), (.55,1.15,.6,1.4)]:
        b.rect(*rect)
    result = AStarPlanner().plan(Costmap(b.build()), (.775,1.375), (1.325,1.325))
    assert result.status is PlanStatus.START_OCCUPIED
    assert not result.path


def test_body_overlap_is_not_a_recoverable_soft_margin():
    cm = Costmap(GridBuilder(2,2).rect(0,0,.3,2).build())
    assert AStarPlanner().plan(cm, (.4,1), (1.5,1)).status is PlanStatus.START_OCCUPIED
    safe = AStarPlanner().plan(cm, (.43,1), (1.5,1))
    assert safe.success and safe.start_adjusted
    for a, b in zip(safe.path, safe.path[1:]):
        for fraction in np.linspace(0,1,101):
            p = Pose2D(a[0]+fraction*(b[0]-a[0]), a[1]+fraction*(b[1]-a[1]), 0)
            assert exact_clearance(cm.grid, p) > .105


def test_follower_stops_before_review_collision():
    b = GridBuilder(3,3,border=True)
    for rect in [(1,1.15,1.4,1.4), (.65,1.35,.9,1.9), (2,.55,2.4,1.1)]:
        b.rect(*rect)
    cm = Costmap(b.build())
    start = Pose2D(2.589804434724493,.5958761449729095,-2.8887485981419285)
    core = NavigationCore()
    core.set_goal(1.4664174825777496,.2706842831513504,None,0)
    log = run_closed_loop(core,cm,start,max_time=90)
    # Stopping safely is deliberately permitted instead of inventing a recovery.
    assert core.state in (NavState.FAILED, NavState.SUCCEEDED)
    assert not core.last_plan.start_adjusted
    assert min(exact_clearance(cm.grid,p) for p in log.poses) > .105
    assert log.outputs[-1].linear == log.outputs[-1].angular == 0


def test_alignment_rechecks_position_and_reaches_goal_again():
    cm = Costmap(GridBuilder(4,3,border=True).build())
    core = NavigationCore()
    core.set_goal(2,1,1.57,0)
    core.step(0,Pose2D(2,1,0),cm)
    assert core.step(.05,Pose2D(2,1,0),cm).state is NavState.ALIGNING
    out = core.step(.1,Pose2D(1,1,1.57),cm)
    assert out.state is NavState.PLANNING
    assert out.linear == out.angular == 0
    log = run_closed_loop(core,cm,Pose2D(1,1,1.57),start_time=.15)
    assert core.state is NavState.SUCCEEDED
    assert math.dist(log.poses[-1][:2],(2,1)) <= .1


def test_obstacle_arriving_during_alignment_prevents_success():
    clear = Costmap(GridBuilder(4,3,border=True).build())
    blocked = Costmap(GridBuilder(4,3,border=True).rect(1.95,.95,2.05,1.05).build())
    core = NavigationCore(); core.set_goal(2,1,1.57,0)
    core.step(0,Pose2D(2,1,0),clear); core.step(.05,Pose2D(2,1,0),clear)
    out = core.step(.1,Pose2D(2,1,1.57),blocked)
    assert out.state is NavState.FAILED
    assert out.linear == out.angular == 0


@pytest.mark.parametrize('yaw', [0, math.pi/2, .7])
def test_footprint_checks_unknown_and_map_boundary_in_rotated_grid(yaw):
    grid = GridBuilder(2,2).rect(1,0,2,2,value=-1).build(Pose2D(3,-2,yaw))
    cm = Costmap(grid)
    def world(x,y):
        return (3+math.cos(yaw)*x-math.sin(yaw)*y,
                -2+math.sin(yaw)*x+math.cos(yaw)*y)
    assert cm.footprint_is_safe(*world(.5,1))
    assert not cm.footprint_is_safe(*world(.95,1))
    assert not cm.footprint_is_safe(*world(.05,1))
    assert Costmap(grid,allow_unknown=True).footprint_is_safe(*world(.95,1))


def test_swept_check_cannot_skip_a_thin_obstacle_at_high_speed():
    cm = Costmap(GridBuilder(3,3).rect(1.45,0,1.5,3).build())
    assert cm.footprint_is_safe(.5,1)
    assert cm.footprint_is_safe(2.5,1)
    assert not cm.motion_is_safe(Pose2D(.5,1,0),4,0,.5)


def test_routine_replan_stops_before_search_and_stuck_watchdog_survives():
    cm = Costmap(GridBuilder(4,3,border=True).build())
    core = NavigationCore(NavParams(replan_period=.5,progress_timeout=2))
    core.set_goal(3,1,None,0)
    log = run_closed_loop(core,cm,Pose2D(.5,1,0),move_fn=lambda t: False,max_time=5)
    assert core.state is NavState.FAILED
    for previous, current in zip(log.outputs,log.outputs[1:]):
        if current.new_path is not None:
            assert previous.linear == previous.angular == 0


@pytest.mark.parametrize('value', [float('nan'),float('inf'),-float('inf')])
def test_planner_rejects_nonfinite_goals(value):
    cm=Costmap(GridBuilder(2,2).build())
    assert AStarPlanner().plan(cm,(.5,.5),(value,1)).status is PlanStatus.INVALID_GOAL


def test_map_rejects_nonfinite_geometry():
    with pytest.raises(ValueError):
        OccupancyGridMap([0],1,1,float('nan'))
    with pytest.raises(ValueError):
        OccupancyGridMap([0],1,1,1,Pose2D(float('nan'),0,0))


def test_adjusted_success_explicitly_identifies_approach_target():
    cm=Costmap(GridBuilder(3,3,border=True).rect(1.4,1.4,1.6,1.6).build())
    core=NavigationCore();core.set_goal(1.5,1.5,None,0)
    run_closed_loop(core,cm,Pose2D(.5,1.5,0))
    assert core.state is NavState.SUCCEEDED
    assert 'adjusted approach target' in core.message
    assert 'not proof of pickup' in core.message


def test_adjusted_goal_uses_reachable_side_of_sealed_wall():
    # Goal in wall: left side is closer but disconnected from start on right.
    cm=Costmap(GridBuilder(3,3,border=True).rect(1.3,0,1.6,3).build())
    result=AStarPlanner(goal_search_radius=.8,goal_tie_tolerance=0).plan(
        cm,(2.5,1.5),(1.325,1.5))
    assert result.success
    assert result.goal_adjusted and result.goal[0]>1.6


def test_success_exposes_requested_and_accepted_goal_in_result_details():
    import json
    cm=Costmap(GridBuilder(3,3,border=True).rect(1.4,1.4,1.6,1.6).build())
    core=NavigationCore();core.set_goal(1.5,1.5,None,0)
    run_closed_loop(core,cm,Pose2D(.5,1.5,0))
    details=json.loads(core.message)
    assert details['requested_goal']==[1.5,1.5]
    assert details['accepted_goal']==list(core.planned_goal)
    assert details['goal_adjusted'] is True
