"""Student-owned mission and evaluation contracts, isolated from navigation quality."""

import json
import math

import pytest

from test_task_planner import DROP, box, make_planner
from warebot.metrics import RunMetrics, aggregate
from warebot.mission.task_planner import TaskPlannerConfig
from warebot.pipeline import Snapshot
from warebot.types import MissionState, Pose2D, Twist, Waypoint


@pytest.mark.parametrize("acknowledged", [True, False])
def test_conflicting_pickup_acknowledgement_and_carrying_state_stop_the_mission(acknowledged):
    planner, _, handler = make_planner()

    def conflicting_pickup():
        handler._carrying = not acknowledged
        return acknowledged

    handler.pick_up = conflicting_pickup
    planner.step(Pose2D(0, 0, 0), None, None, [box(1)])
    assert planner.step(Pose2D(0.9, 0, 0), None, None, [box(0.1)]) is None
    assert planner.state is MissionState.FAILED
    assert planner.delivered == 0
    assert planner.failure == "pickup_state_mismatch"


@pytest.mark.parametrize("acknowledged", [True, False])
def test_conflicting_dropoff_acknowledgement_never_counts_a_delivery(acknowledged):
    planner, _, handler = make_planner()
    planner.step(Pose2D(0, 0, 0), None, None, [box(1)])
    planner.step(Pose2D(0.9, 0, 0), None, None, [box(0.1)])

    def conflicting_dropoff():
        handler._carrying = acknowledged
        return acknowledged

    handler.drop_off = conflicting_dropoff
    assert planner.step(Pose2D(DROP.x, DROP.y, 0), None, None, []) is None
    assert planner.state is MissionState.FAILED
    assert planner.delivered == 0
    assert planner.failure == "dropoff_state_mismatch"


def test_old_failed_waypoint_does_not_blacklist_the_current_cargo():
    planner, _, _ = make_planner()
    pose = Pose2D(0, 0, 0)
    target = planner.step(pose, None, None, [box(1)])
    planner.unreachable(Waypoint(9, 9))
    assert planner.state is MissionState.APPROACH
    assert planner.blacklisted_count == 0
    assert planner.step(pose, None, None, [box(1)]) == target


def test_old_cargo_failure_is_not_forwarded_as_an_exploration_failure():
    planner, selector, _ = make_planner()
    failures = []
    selector.unreachable = failures.append
    target = planner.step(Pose2D(0, 0, 0), None, None, [box(1)])
    planner.unreachable(target)
    assert planner.state is MissionState.EXPLORE
    # A second callback can arrive after the first callback changed the state.
    planner.unreachable(target)
    assert failures == []


def test_old_cargo_failure_does_not_exhaust_delivery_retry_budget():
    planner, _, _ = make_planner(max_delivery_navigation_failures=1)
    pose = Pose2D(0, 0, 0)
    cargo_goal = planner.step(pose, None, None, [box(1)])
    planner.step(Pose2D(0.9, 0, 0), None, None, [box(0.1)])
    planner.unreachable(cargo_goal)
    assert planner.state is MissionState.DELIVER


def test_dropoff_retry_floor_never_enlarges_the_configured_delivery_radius():
    planner, _, handler = make_planner(dropoff_radius=0.01)
    planner.step(Pose2D(0, 0, 0), None, None, [box(1)])
    planner.step(Pose2D(0.9, 0, 0), None, None, [box(0.1)])
    assert planner.step(Pose2D(DROP.x - 0.04, DROP.y, 0), None, None, []) == DROP
    assert planner.delivered == 0
    assert handler.carrying


@pytest.mark.parametrize("field", ["max_attempts", "max_target_misses", "max_deliveries"])
def test_non_integer_retry_and_delivery_limits_are_rejected(field):
    with pytest.raises(ValueError):
        TaskPlannerConfig(**{field: math.nan})


def sample(time=0.0, state=MissionState.EXPLORE):
    return Snapshot(time, Pose2D(0, 0, 0), state, None, None, [], Twist(0, 0))


def test_non_success_termination_cannot_be_labelled_a_success(tmp_path):
    metrics = RunMetrics(tmp_path / "run", 1)
    metrics.update(sample(state=MissionState.DONE), Pose2D(0, 0, 0), 1, False, 0.5)
    summary = metrics.finish(reason="controller_error", metadata={})
    assert not summary["success"]
    assert summary["completion_time_s"] is None


def test_invalid_telemetry_does_not_corrupt_the_following_valid_sample(tmp_path):
    metrics = RunMetrics(tmp_path / "run", 1)
    metrics.update(sample(), Pose2D(0, 0, 0), 0, False, 0.5)
    with pytest.raises(ValueError):
        metrics.update(sample(1), Pose2D(math.nan, 0, 0), 0, True, 0.5)
    metrics.update(sample(2), Pose2D(0, 0, 0), 0, False, 0.5)
    summary = metrics.finish(reason="time_limit", metadata={})
    assert summary["samples"] == 2
    assert summary["collision_episodes"] == 0
    assert summary["position_rmse_m"] == 0


@pytest.mark.parametrize("invalid", ["backward_time", "count_decrease", "coverage_range"])
def test_impossible_telemetry_is_rejected(tmp_path, invalid):
    metrics = RunMetrics(tmp_path / "run", 2)
    metrics.update(sample(1), Pose2D(0, 0, 0), 1, False, 0.5)
    with pytest.raises(ValueError):
        metrics.update(
            sample(0 if invalid == "backward_time" else 2),
            Pose2D(0, 0, 0),
            0 if invalid == "count_decrease" else 1,
            False,
            1.1 if invalid == "coverage_range" else 0.5,
        )
    metrics.finish(reason="time_limit", metadata={})


def summaries(tmp_path):
    base = {
        "success": True,
        "completion_time_s": 10,
        "target_deliveries": 1,
        "position_rmse_m": 0.1,
        "collision_episodes": 0,
        "metadata": {
            "scenario": "single",
            "strategy": "lidar_frontier",
            "max_time_s": 300,
            "source_sha256": {"detector.py": "version-a"},
        },
    }
    paths = [tmp_path / "a.json", tmp_path / "b.json"]
    for p in paths:
        p.write_text(json.dumps(base))
    return paths


def test_repeated_input_file_cannot_inflate_the_experiment_sample_count(tmp_path):
    path = summaries(tmp_path)[0]
    with pytest.raises(ValueError):
        aggregate([path, path], tmp_path / "combined.json")


@pytest.mark.parametrize("field", ["max_time_s", "source_sha256"])
def test_aggregate_rejects_incompatible_experiment_conditions(tmp_path, field):
    paths = summaries(tmp_path)
    data = json.loads(paths[1].read_text())
    data["metadata"][field] = 600 if field == "max_time_s" else {"detector.py": "version-b"}
    paths[1].write_text(json.dumps(data))
    with pytest.raises(ValueError):
        aggregate(paths, tmp_path / "combined.json")
