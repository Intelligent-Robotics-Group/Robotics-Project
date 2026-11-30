"""Tests for :mod:`warebot.mission.task_planner`."""

from __future__ import annotations

import math

import pytest

from warebot.mission.task_planner import TaskPlanner, TaskPlannerConfig
from warebot.types import Detection, MissionState, Pose2D, Waypoint

DROP = Waypoint(4.0, 0.0)
START = Pose2D(0.0, 0.0, 0.0)


class FakeGoalSelector:
    def __init__(self, goal: Waypoint | None = None, exhausted: bool = False) -> None:
        self.goal = goal
        self.exhausted = exhausted
        self.calls = 0

    def select(self, pose, grid, coverage):
        self.calls += 1
        return self.goal


class FakeCargoHandler:
    def __init__(self, pickup_success: bool = True, dropoff_success: bool = True) -> None:
        self.pickup_success = pickup_success
        self.dropoff_success = dropoff_success
        self.pickup_calls = 0
        self._carrying = False

    @property
    def carrying(self) -> bool:
        return self._carrying

    def pick_up(self) -> bool:
        self.pickup_calls += 1
        if self.pickup_success:
            self._carrying = True
        return self.pickup_success

    def drop_off(self) -> bool:
        if self.dropoff_success:
            self._carrying = False
        return self.dropoff_success


def make_planner(goal=None, exhausted=False, pickup_success=True, **kwargs):
    selector = FakeGoalSelector(goal, exhausted)
    handler = FakeCargoHandler(pickup_success=pickup_success)
    planner = TaskPlanner(selector, handler, DROP, TaskPlannerConfig(**kwargs))
    return planner, selector, handler


def box(distance: float, bearing: float = 0.0, colour: str = "red") -> Detection:
    return Detection(colour, bearing, distance)


def test_keeps_exploring_when_nothing_is_detected():
    planner, selector, _ = make_planner(goal=Waypoint(2.0, 1.0))

    assert planner.step(Pose2D(0.0, 0.0, 0.0), None, None, []) == Waypoint(2.0, 1.0)
    assert planner.state is MissionState.EXPLORE
    assert selector.calls == 1


def test_exhausted_exploration_stops_the_mission():
    planner, _, _ = make_planner(goal=None, exhausted=True)

    assert planner.step(Pose2D(0.0, 0.0, 0.0), None, None, []) is None
    assert planner.state is MissionState.EXPLORE_EXHAUSTED


def test_detection_becomes_an_approach_goal():
    planner, _, _ = make_planner()

    goal = planner.step(Pose2D(1.0, 1.0, math.pi / 2), None, None, [box(2.0)])

    assert planner.state is MissionState.APPROACH
    assert goal is not None
    assert goal.x == pytest.approx(1.0, abs=1e-9)
    assert goal.y == pytest.approx(3.0, abs=1e-9)


def test_nearest_box_is_picked_first():
    planner, _, _ = make_planner()

    goal = planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(5.0), box(2.0, colour="blue")])

    assert goal is not None
    assert math.hypot(goal.x, goal.y) == 2.0


def test_invalid_detections_leave_the_robot_exploring():
    frontier = Waypoint(2.0, 1.0)
    planner, _, _ = make_planner(goal=frontier)
    invalid = [box(0.0), box(-1.0), box(math.nan), box(math.inf), box(1.0, bearing=math.inf)]

    assert planner.step(START, None, None, invalid) == frontier
    assert planner.state is MissionState.EXPLORE
    assert planner.target_color is None


def test_match_refines_the_same_cargo_when_another_box_is_closer_to_the_robot():
    planner, _, _ = make_planner()
    planner.step(START, None, None, [box(2.0)])
    pose = Pose2D(1.0, 0.0, 0.0)
    target = box(1.08)
    detections = [box(0.82), box(1.0, colour="blue"), target]

    assert planner.target_color == "red"
    assert planner.match_target(pose, detections) == target
    goal = planner.step(pose, None, None, detections)
    assert goal is not None
    assert goal.x == pytest.approx(2.08)


def test_ambiguous_same_colour_neighbours_do_not_confirm_pickup():
    planner, _, handler = make_planner()
    planner.step(START, None, None, [box(1.0)])
    pose = Pose2D(0.9, 0.0, 0.0)
    neighbours = [box(0.1), box(0.14)]

    assert planner.match_target(pose, neighbours) is None
    assert planner.step(pose, None, None, neighbours) is None
    assert planner.state is MissionState.APPROACH
    assert handler.pickup_calls == 0


def test_target_reacquisition_resets_consecutive_misses():
    planner, _, _ = make_planner(max_target_misses=3)
    sighting = [box(1.0)]
    goal = planner.step(START, None, None, sighting)

    assert planner.step(START, None, None, [box(1.3)]) == goal
    assert planner.step(START, None, None, []) == goal
    assert planner.step(START, None, None, sighting) == goal

    for _ in range(2):
        assert planner.step(START, None, None, []) == goal
        assert planner.state is MissionState.APPROACH
    assert planner.step(START, None, None, []) is None
    assert planner.state is MissionState.EXPLORE
    assert planner.target_color is None
    assert planner.delivered == 0
    assert planner.step(START, None, None, sighting) == goal


def test_stale_target_position_and_wrong_colour_do_not_confirm_pickup():
    planner, _, handler = make_planner()
    planner.step(START, None, None, [box(1.0)])
    near_target = Pose2D(0.9, 0.0, 0.0)

    assert planner.step(near_target, None, None, []) is None
    assert planner.step(near_target, None, None, [box(0.1, colour="blue")]) is None
    assert planner.state is MissionState.APPROACH
    assert handler.pickup_calls == 0
    assert planner.step(near_target, None, None, [box(0.1)]) == DROP
    assert planner.state is MissionState.DELIVER
    assert handler.pickup_calls == 1


def test_pickup_then_deliver_then_continue_exploring():
    planner, _, handler = make_planner(goal=Waypoint(1.0, 3.0))

    planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(1.0)])
    at_box = planner.step(Pose2D(0.9, 0.0, 0.0), None, None, [box(0.1)])

    assert handler.carrying
    assert planner.state is MissionState.DELIVER
    assert at_box == DROP

    planner.step(Pose2D(4.0, 0.0, 0.0), None, None, [])

    assert not handler.carrying
    assert planner.delivered == 1
    assert planner.state is MissionState.EXPLORE


def test_stops_after_the_requested_number_of_deliveries():
    planner, _, _ = make_planner(goal=Waypoint(1.0, 3.0), max_deliveries=1)

    planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(1.0)])
    planner.step(Pose2D(0.9, 0.0, 0.0), None, None, [box(0.1)])
    planner.step(Pose2D(4.0, 0.0, 0.0), None, None, [])

    assert planner.delivered == 1
    assert planner.state is MissionState.DONE
    assert planner.step(Pose2D(4.0, 0.0, 0.0), None, None, [box(1.0)]) is None


def test_unreachable_cargo_is_blacklisted_and_exploration_resumes():
    planner, selector, _ = make_planner(goal=Waypoint(2.0, 1.0))

    target = planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(2.0)])
    planner.unreachable(target)

    assert planner.state is MissionState.EXPLORE
    # The same box must be ignored now, so the exploration goal comes back.
    assert planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(2.0)]) == Waypoint(2.0, 1.0)
    assert selector.calls == 1


def test_repeated_pickup_failure_blacklists_the_box():
    planner, selector, _ = make_planner(
        goal=Waypoint(2.0, 1.0), pickup_success=False, max_attempts=2
    )

    planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(0.1)])
    planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(0.1)])
    planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(0.1)])

    assert planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(0.1)]) == Waypoint(2.0, 1.0)
    assert selector.calls == 1
