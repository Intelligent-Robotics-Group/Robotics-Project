"""Mission operation confirmations and navigation failure recovery."""

import math
from unittest.mock import Mock

import pytest

from test_task_planner import DROP, START, FakeCargoHandler, FakeGoalSelector, box, make_planner
from warebot.mission.dispatcher import Dispatcher
from warebot.mission.task_planner import TaskPlannerConfig
from warebot.types import MissionState, Pose2D, Waypoint

NEAR_CARGO = Pose2D(0.9, 0.0, 0.0)
AT_DROPOFF = Pose2D(DROP.x, DROP.y, 0.0)
FRONTIER = Waypoint(2.0, 1.0)


def start_delivery(planner):
    cargo_goal = planner.step(START, None, None, [box(1.0)])
    assert planner.step(NEAR_CARGO, None, None, [box(0.1)]) == DROP
    return cargo_goal


@pytest.mark.parametrize("acknowledged", [True, False])
def test_pickup_acknowledgement_must_agree_with_carrying(acknowledged):
    planner, _, handler = make_planner()

    def conflicting_pickup():
        handler._carrying = not acknowledged
        return acknowledged

    handler.pick_up = conflicting_pickup
    planner.step(START, None, None, [box(1.0)])

    assert planner.step(NEAR_CARGO, None, None, [box(0.1)]) is None
    assert planner.state is MissionState.FAILED
    assert planner.failure == "pickup_state_mismatch"
    assert planner.delivered == 0
    assert planner.step(START, None, None, [box(1.0)]) is None


@pytest.mark.parametrize("acknowledged", [True, False])
def test_dropoff_acknowledgement_must_agree_with_carrying(acknowledged):
    planner, _, handler = make_planner()
    start_delivery(planner)

    def conflicting_dropoff():
        handler._carrying = acknowledged
        return acknowledged

    handler.drop_off = conflicting_dropoff

    assert planner.step(AT_DROPOFF, None, None, []) is None
    assert planner.state is MissionState.FAILED
    assert planner.failure == "dropoff_state_mismatch"
    assert planner.delivered == 0
    assert planner.step(START, None, None, [box(1.0)]) is None


def test_successful_delivery_records_transient_states_and_counts_once():
    planner, _, _ = make_planner(max_deliveries=1)
    start_delivery(planner)

    assert planner.step(AT_DROPOFF, None, None, []) is None
    assert planner.step(AT_DROPOFF, None, None, []) is None
    assert planner.state is MissionState.DONE
    assert planner.delivered == 1
    assert [(event["from"], event["to"]) for event in planner.drain_events()] == [
        ("explore", "approach"),
        ("approach", "pickup"),
        ("pickup", "deliver"),
        ("deliver", "drop"),
        ("drop", "done"),
    ]
    assert planner.drain_events() == []


def test_dropoff_retry_requires_a_closer_approach_and_stops_at_limit():
    planner, _, handler = make_planner(max_dropoff_attempts=2)
    start_delivery(planner)
    handler.drop_off = Mock(return_value=False)
    first_attempt = Pose2D(DROP.x - 0.20, DROP.y, 0.0)

    assert planner.step(first_attempt, None, None, []) == DROP
    assert planner.step(first_attempt, None, None, []) == DROP
    handler.drop_off.assert_called_once_with()
    assert planner.state is MissionState.DELIVER

    closer = Pose2D(DROP.x - 0.10, DROP.y, 0.0)
    assert planner.step(closer, None, None, []) is None
    assert planner.state is MissionState.FAILED
    assert planner.failure == "dropoff_retry_limit"
    assert planner.delivered == 0
    assert handler.carrying
    assert planner.step(closer, None, None, []) is None
    assert handler.drop_off.call_count == 2


def test_dropoff_retry_floor_never_enlarges_the_configured_radius():
    planner, _, handler = make_planner(dropoff_radius=0.01)
    start_delivery(planner)
    handler.drop_off = Mock(return_value=False)

    assert planner.step(AT_DROPOFF, None, None, []) == DROP
    outside_radius = Pose2D(DROP.x - 0.04, DROP.y, 0.0)
    assert planner.step(outside_radius, None, None, []) == DROP
    handler.drop_off.assert_called_once_with()
    assert planner.state is MissionState.DELIVER


def test_stale_cargo_failure_keeps_current_target():
    planner, _, _ = make_planner()
    old_goal = planner.step(START, None, None, [box(2.0)])
    current = planner.step(START, None, None, [box(2.1)])
    assert old_goal is not None and current is not None and old_goal != current

    planner.unreachable(old_goal)

    assert planner.state is MissionState.APPROACH
    assert planner.step(START, None, None, [box(2.1)]) == current


def test_only_active_frontier_failure_is_forwarded_once():
    planner, selector, _ = make_planner(goal=FRONTIER)
    selector.unreachable = Mock()
    cargo_goal = planner.step(START, None, None, [box(1.0)])
    planner.unreachable(cargo_goal)
    assert planner.state is MissionState.EXPLORE

    planner.unreachable(cargo_goal)
    assert planner.step(START, None, None, []) == FRONTIER
    planner.unreachable(cargo_goal)
    selector.unreachable.assert_not_called()

    planner.unreachable(FRONTIER)
    planner.unreachable(FRONTIER)
    selector.unreachable.assert_called_once_with(FRONTIER)
    assert planner.state is MissionState.EXPLORE


def test_only_active_dropoff_failures_consume_navigation_retries():
    planner, _, handler = make_planner(max_delivery_navigation_failures=2)
    cargo_goal = start_delivery(planner)

    planner.unreachable(cargo_goal)
    planner.unreachable(DROP)
    assert planner.state is MissionState.DELIVER
    planner.unreachable(cargo_goal)
    planner.unreachable(DROP)

    assert planner.state is MissionState.FAILED
    assert planner.failure == "dropoff_unreachable"
    assert planner.delivered == 0
    assert handler.carrying


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pickup_distance", 0.0),
        ("dropoff_radius", math.inf),
        ("blacklist_radius", math.nan),
        ("max_attempts", True),
        ("max_deliveries", math.nan),
        ("max_target_misses", 1.5),
        ("max_dropoff_attempts", 0),
        ("max_delivery_navigation_failures", -1),
    ],
)
def test_invalid_mission_setting_is_rejected(field, value):
    with pytest.raises(ValueError):
        TaskPlannerConfig(**{field: value})


def test_dispatcher_forwards_only_its_current_frontier_failure():
    selector = FakeGoalSelector(FRONTIER)
    selector.unreachable = Mock()
    dispatcher = Dispatcher(selector, FakeCargoHandler(), DROP)

    dispatcher.unreachable(FRONTIER)
    assert dispatcher.step(START, None, None, []) == FRONTIER
    dispatcher.unreachable(Waypoint(FRONTIER.x + 0.01, FRONTIER.y))
    selector.unreachable.assert_not_called()

    equivalent = Waypoint(FRONTIER.x + 0.0000005, FRONTIER.y, math.pi)
    dispatcher.unreachable(equivalent)
    assert selector.unreachable.call_count == 1
    assert dispatcher.state is MissionState.EXPLORE


def test_dispatcher_routes_current_cargo_and_dropoff_navigation_failures():
    dispatcher = Dispatcher(FakeGoalSelector(), FakeCargoHandler(), DROP)
    cargo_goal = dispatcher.step(START, None, None, [box(1.0)])

    dispatcher.unreachable(DROP)
    assert dispatcher.state is MissionState.APPROACH
    dispatcher.unreachable(cargo_goal)
    assert dispatcher.state is MissionState.EXPLORE

    assert dispatcher.step(START, None, None, [box(1.0)]) == cargo_goal
    assert dispatcher.step(NEAR_CARGO, None, None, []) == DROP
    dispatcher.unreachable(cargo_goal)
    assert dispatcher.state is MissionState.DELIVER
    dispatcher.unreachable(DROP)

    assert dispatcher.state is MissionState.FAILED
    assert dispatcher.step(AT_DROPOFF, None, None, []) is None
