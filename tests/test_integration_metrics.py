import json
import math
from dataclasses import replace

import numpy as np
import pytest

from warebot.config import load_config
from warebot.grid import OccupancyGrid
from warebot.integration import CameraFootprint, ScanMapper, WheelOdometry
from warebot.metrics import RunMetrics, aggregate
from warebot.pipeline import Snapshot
from warebot.types import LaserScan, MissionState, Observation, Pose2D, Twist, WheelEncoders


def scan():
    return LaserScan(np.array([1.0], np.float32), np.array([0.0], np.float32), 0.1, 3.5)


def test_odometry_uses_encoder_deltas_including_heading():
    robot = load_config().robot
    localizer = WheelOdometry(robot)
    first = Observation(0, WheelEncoders(20, 20), scan())
    assert localizer.update(first, None) == Pose2D(0, 0, 0)
    pose = localizer.update(replace(first, wheels=WheelEncoders(21, 21)), None)
    assert pose.x == pytest.approx(robot.wheel_radius)
    turning = localizer.update(replace(first, wheels=WheelEncoders(20, 22)), None)
    assert turning.x == pytest.approx(pose.x)
    assert turning.theta == pytest.approx(2 * robot.wheel_radius / robot.axle_length)


def test_scan_mapper_marks_free_ray_and_occupied_endpoint():
    mapper = ScanMapper(replace(load_config().map, size=4, resolution=0.1))
    grid = mapper.update(Pose2D(0, 0, 0), scan())
    assert grid.free[grid.spec.world_to_cell(0.5, 0)]
    assert grid.occupied[grid.spec.world_to_cell(1.0, 0)]
    assert grid.unknown[grid.spec.world_to_cell(-1.0, 0)]


def test_camera_coverage_does_not_extend_behind_a_wall():
    grid = OccupancyGrid.from_config(replace(load_config().map, size=4, resolution=0.1))
    grid.log_odds[:] = -2
    _, col = grid.spec.world_to_cell(0.5, 0)
    grid.log_odds[:, col] = 2
    coverage = CameraFootprint(grid.spec, math.pi / 3).update(Pose2D(0, 0, 0), grid)
    assert coverage.inspected(0.9)[grid.spec.world_to_cell(0.3, 0)]
    assert not coverage.inspected(0.9)[grid.spec.world_to_cell(1.0, 0)]


def test_metrics_count_collision_episodes_and_failed_time_is_not_completion(tmp_path):
    metrics = RunMetrics(tmp_path / "run", 1)
    sample = Snapshot(0, Pose2D(0, 0, 0), MissionState.EXPLORE, None, None, [], Twist(0, 0))
    for time, collision in enumerate((False, True, True, False, True)):
        metrics.update(replace(sample, time=float(time)), Pose2D(0.1, 0, 0), 0, collision, 0.3)
    summary = metrics.finish(reason="time_limit", metadata={"scenario": "single"})
    assert not summary["success"]
    assert summary["completion_time_s"] is None
    assert summary["collision_episodes"] == 2
    assert summary["position_rmse_m"] == pytest.approx(0.1)
    assert summary["camera_coverage_fraction"] == 0.3


def test_aggregation_keeps_failed_trials_in_success_rate(tmp_path):
    base = {
        "success": True,
        "completion_time_s": 10,
        "target_deliveries": 1,
        "position_rmse_m": 0.1,
        "collision_episodes": 0,
        "metadata": {"scenario": "single", "strategy": "lidar_frontier"},
    }
    paths = [tmp_path / "a.json", tmp_path / "b.json"]
    paths[0].write_text(json.dumps(base))
    paths[1].write_text(json.dumps({**base, "success": False, "completion_time_s": None}))
    result = aggregate(paths, tmp_path / "combined.json")
    assert result["success_rate"] == 0.5
    assert result["mean_completion_time_s_successes_only"] == 10
    base["metadata"]["scenario"] = "multi"
    paths[1].write_text(json.dumps(base))
    with pytest.raises(ValueError):
        aggregate(paths, tmp_path / "invalid.json")
