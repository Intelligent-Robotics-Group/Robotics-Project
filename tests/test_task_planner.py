"""Tests for :mod:`warebot.mission.task_planner`."""

from __future__ import annotations

import math

import pytest

from warebot.mission.task_planner import TaskPlanner, TaskPlannerConfig
from warebot.types import Detection, MissionState, Pose2D, Waypoint

DROP = Waypoint(4.0, 0.0)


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
        self._carrying = False

    @property
    def carrying(self) -> bool:
        return self._carrying

    def pick_up(self) -> bool:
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


def test_pickup_then_deliver_then_continue_exploring():
    planner, _, handler = make_planner(goal=Waypoint(1.0, 3.0))

    planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(1.0)])
    at_box = planner.step(Pose2D(1.0, 0.0, 0.0), None, None, [])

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
    planner.step(Pose2D(1.0, 0.0, 0.0), None, None, [])
    planner.step(Pose2D(4.0, 0.0, 0.0), None, None, [])

    assert planner.delivered == 1
    assert planner.state is MissionState.DONE
    assert planner.step(Pose2D(4.0, 0.0, 0.0), None, None, [box(1.0)]) is None


def test_unreachable_cargo_is_blacklisted_and_exploration_resumes():
    planner, selector, _ = make_planner(goal=Waypoint(2.0, 1.0))

    target = planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(2.0)])
    planner.unreachable(target)
    planner.unreachable(target)

    assert planner.state is MissionState.EXPLORE
    # The same box must be ignored now, so the exploration goal comes back.
    assert planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(2.0)]) == Waypoint(2.0, 1.0)
    assert selector.calls == 1


def test_one_failed_plan_keeps_the_box():
    planner, selector, handler = make_planner(goal=Waypoint(2.0, 1.0))

    target = planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(2.0)])
    planner.unreachable(target)

    assert planner.state is MissionState.APPROACH
    assert planner.step(Pose2D(0.5, 0.0, 0.0), None, None, []) == target
    assert planner.step(Pose2D(2.0, 0.0, 0.0), None, None, []) == DROP
    assert handler.carrying
    assert selector.calls == 0


def test_failed_plan_while_exploring_is_ignored():
    planner, _, _ = make_planner(goal=Waypoint(2.0, 1.0), max_attempts=1)

    planner.unreachable(Waypoint(2.0, 0.0))
    goal = planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(2.0)])

    assert planner.state is MissionState.APPROACH
    assert (goal.x, goal.y) == pytest.approx((2.0, 0.0))


def test_repeated_pickup_failure_blacklists_the_box():
    planner, selector, _ = make_planner(
        goal=Waypoint(2.0, 1.0), pickup_success=False, max_attempts=2
    )

    planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(0.1)])
    planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [])
    planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [])

    assert planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(0.1)]) == Waypoint(2.0, 1.0)
    assert selector.calls == 1


def deliver(planner, at_box: Pose2D) -> None:
    planner.step(at_box, None, None, [])
    planner.step(Pose2D(DROP.x, DROP.y, 0.0), None, None, [])


def test_fetches_box_seen_on_approach():
    planner, selector, _ = make_planner(goal=Waypoint(9.0, 9.0))

    planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(1.0)])
    planner.step(Pose2D(0.5, 0.0, 0.0), None, None, [box(0.5), box(2.0, math.pi / 2, "blue")])
    deliver(planner, Pose2D(1.0, 0.0, 0.0))

    goal = planner.step(Pose2D(DROP.x, DROP.y, 0.0), None, None, [])

    assert planner.state is MissionState.APPROACH
    assert (goal.x, goal.y) == pytest.approx((0.5, 2.0))
    assert goal.heading == pytest.approx(math.pi / 2)
    assert selector.calls == 0


def test_fetches_box_seen_on_delivery():
    planner, selector, _ = make_planner(goal=Waypoint(9.0, 9.0))

    planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(1.0)])
    planner.step(Pose2D(1.0, 0.0, 0.0), None, None, [])
    planner.step(Pose2D(2.0, 0.0, math.pi / 2), None, None, [box(3.0, colour="blue")])
    planner.step(Pose2D(DROP.x, DROP.y, 0.0), None, None, [])

    goal = planner.step(Pose2D(DROP.x, DROP.y, 0.0), None, None, [])

    assert planner.state is MissionState.APPROACH
    assert (goal.x, goal.y) == pytest.approx((2.0, 3.0))
    assert selector.calls == 0


def test_pickup_clears_nearby_sightings():
    planner, selector, _ = make_planner(goal=Waypoint(9.0, 9.0), pickup_distance=0.6)

    planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(1.0)])
    planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(1.4)])
    deliver(planner, Pose2D(1.0, 0.0, 0.0))

    assert planner.step(Pose2D(DROP.x, DROP.y, 0.0), None, None, []) == Waypoint(9.0, 9.0)
    assert planner.state is MissionState.EXPLORE
    assert selector.calls == 1


def test_pickup_keeps_distant_sightings():
    planner, _, _ = make_planner(pickup_distance=0.3)

    planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(1.0), box(1.4, colour="blue")])
    deliver(planner, Pose2D(1.0, 0.0, 0.0))

    goal = planner.step(Pose2D(DROP.x, DROP.y, 0.0), None, None, [])

    assert (goal.x, goal.y) == pytest.approx((1.4, 0.0))


def test_keeps_close_boxes_apart():
    planner, _, _ = make_planner(pickup_distance=0.6)

    near = planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(2.0), box(2.4, colour="blue")])
    planner.unreachable(near)
    planner.unreachable(near)
    far = planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [])

    assert (near.x, near.y) == pytest.approx((2.0, 0.0))
    assert (far.x, far.y) == pytest.approx((2.4, 0.0))


def test_fetches_nearest_remembered_box():
    planner, _, _ = make_planner()

    planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(1.0)])
    planner.step(Pose2D(0.5, 0.0, 0.0), None, None, [box(2.0, math.pi / 2, "blue")])
    planner.step(Pose2D(0.5, 0.0, 0.0), None, None, [box(2.5, colour="green")])
    deliver(planner, Pose2D(1.0, 0.0, 0.0))

    goal = planner.step(Pose2D(DROP.x, DROP.y, 0.0), None, None, [])

    assert (goal.x, goal.y) == pytest.approx((3.0, 0.0))


def test_newer_sighting_replaces_older():
    planner, _, _ = make_planner()

    planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(1.0)])
    planner.step(Pose2D(0.0, 0.0, 0.0), None, None, [box(3.0, colour="blue")])
    planner.step(Pose2D(1.0, 0.0, 0.0), None, None, [box(1.8, colour="blue")])
    planner.step(Pose2D(DROP.x, DROP.y, 0.0), None, None, [])

    goal = planner.step(Pose2D(DROP.x, DROP.y, 0.0), None, None, [])

    assert (goal.x, goal.y) == pytest.approx((2.8, 0.0))
