"""Verify fixture fairness, failure accounting and independent object matching."""

import json
import math
import sys
from pathlib import Path

import pytest

from warebot.experiments import obstacle_position, paired_summary
from warebot.perception.detection import CargoCandidate
from warebot.perception.evaluation import score_frame
from warebot.types import Detection

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_experiment import scenario_world  # noqa: E402
from run_paired_experiments import read_trial  # noqa: E402


def test_seeded_five_box_worlds_match_and_motion_really_changes_position(tmp_path):
    a, meta_a = scenario_world(tmp_path / "baseline", "multi_dynamic", 19)
    b, meta_b = scenario_world(tmp_path / "camera", "multi_dynamic", 19)
    assert a.read_bytes() == b.read_bytes()
    assert meta_a == meta_b
    assert len(meta_a["cargo_positions_world"]) == 5
    for i, point in enumerate(meta_a["cargo_positions_world"]):
        assert all(math.dist(point, other) >= 0.65 for other in meta_a["cargo_positions_world"][:i])
    moving = meta_a["moving_obstacle"]
    assert obstacle_position(0, moving) != obstacle_position(4.5, moving)
    _, different = scenario_world(tmp_path / "different", "multi_dynamic", 20)
    assert different["cargo_positions_world"] != meta_a["cargo_positions_world"]


def pair_files(tmp_path):
    folders = []
    for strategy, success in (("lidar_frontier", True), ("camera_priority", False)):
        folder = tmp_path / strategy
        folder.mkdir()
        config = {
            "scenario": "multi_dynamic",
            "seed": 0,
            "strategy": strategy,
            "fixture_sha256": "same",
            "max_time_s": 600,
            "source_sha256": {"x": "same"},
            "dependencies": {"numpy": "example"},
            "python_version": "example",
        }
        summary = {
            "success": success,
            "target_deliveries": 5,
            "delivered": 5 if success else 2,
            "completion_time_s": 100 if success else None,
            "position_rmse_m": 0.2,
            "cargo_retrieval_fraction": 1 if success else 0.4,
            "camera_coverage_fraction": 0.8,
            "collision_episodes": 0,
            "elapsed_s": 100,
            "termination_reason": "done" if success else "time_limit",
        }
        (folder / "run_config.json").write_text(json.dumps(config))
        (folder / "summary.json").write_text(json.dumps(summary))
        folders.append(folder)
    return folders


def test_failed_paired_trial_remains_in_the_results_without_fake_completion_time(tmp_path):
    result = paired_summary(pair_files(tmp_path))
    camera = result["strategies"]["camera_priority"]
    assert camera["success_rate"] == 0
    assert camera["mean_retrieval_fraction"] == 0.4
    assert camera["mean_completion_time_s_successes_only"] is None


@pytest.mark.parametrize("field", ["fixture_sha256", "source_sha256", "max_time_s"])
def test_mismatched_paired_trials_are_rejected(tmp_path, field):
    folders = pair_files(tmp_path)
    path = folders[1] / "run_config.json"
    config = json.loads(path.read_text())
    config[field] = 601 if field == "max_time_s" else "different"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        paired_summary(folders)


@pytest.fixture
def timed_out_trial(tmp_path):
    _, folder = pair_files(tmp_path)
    config_path = folder / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    world, fixture = scenario_world(folder, config["scenario"], config["seed"])
    config.update(fixture)
    config_path.write_text(json.dumps(config), encoding="utf-8")

    summary_path = folder / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.update(
        acceptance_passed=False,
        elapsed_s=config["max_time_s"],
        metadata=config,
        mission_failure=None,
    )
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    log = folder / "webots.log"
    log.write_text("ACCEPTANCE: FAIL; reason=time_limit\n", encoding="utf-8")
    return folder, summary_path, world, log


def test_read_trial_accepts_valid_time_limit(timed_out_trial):
    folder, _, _, _ = timed_out_trial

    report = read_trial(folder, returncode=1)

    assert report["termination_reason"] == "time_limit"
    assert report["success"] is False
    assert report["delivered"] == 2
    assert report["completion_time_s"] is None


@pytest.mark.parametrize("defect", ["webots_error", "simulation_closed", "world_hash_mismatch"])
def test_read_trial_rejects_invalid_evidence(timed_out_trial, defect):
    folder, summary_path, world, log = timed_out_trial
    if defect == "webots_error":
        log.write_text("Error: controller disconnected\n", encoding="utf-8")
    elif defect == "simulation_closed":
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["termination_reason"] = "simulation_closed"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
    else:
        world.write_bytes(world.read_bytes() + b"\n# fixture changed\n")

    with pytest.raises(ValueError):
        read_trial(folder, returncode=1)


def test_duplicate_detections_cannot_both_match_one_box():
    candidate = CargoCandidate(Detection("red", 0, 1), (10, 10, 20, 20), "lidar")
    truth = [{"id": 0, "color": "red", "bbox": [10, 10, 20, 20], "robot_xy": [1, 0]}]
    result = score_frame([candidate, candidate], truth)
    assert result["true_positives"] == result["false_positives"] == 1
    assert result["false_negatives"] == 0
