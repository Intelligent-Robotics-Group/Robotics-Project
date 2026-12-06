"""Per-run metrics and offline aggregation from actual simulation logs."""

import argparse
import csv
import json
import math
import statistics
from numbers import Integral
from pathlib import Path

from warebot.geometry import wrap_angle


class RunMetrics:
    def __init__(self, output, target_deliveries):
        if (
            isinstance(target_deliveries, bool)
            or not isinstance(target_deliveries, Integral)
            or target_deliveries < 1
        ):
            raise ValueError("target_deliveries must be a positive integer")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.target = int(target_deliveries)
        self._file = (self.output / "telemetry.csv").open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(
            self._file,
            fieldnames=(
                "time_s",
                "state",
                "estimated_x_m",
                "estimated_y_m",
                "truth_x_m",
                "truth_y_m",
                "position_error_m",
                "heading_error_rad",
                "delivered",
                "collision",
                "camera_coverage_fraction",
                "linear_mps",
                "angular_radps",
                "detection_count",
            ),
        )
        self._writer.writeheader()
        self._rows = []
        self._colliding = False
        self.collisions = 0
        self.distance = 0.0
        self._previous = None

    def update(self, snapshot, truth, delivered, collision, coverage):
        pose = snapshot.pose
        values = (
            snapshot.time,
            pose.x,
            pose.y,
            pose.theta,
            truth.x,
            truth.y,
            truth.theta,
            snapshot.command.linear,
            snapshot.command.angular,
            coverage,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("telemetry must contain only finite values")
        if not 0 <= coverage <= 1:
            raise ValueError("coverage must be between zero and one")
        if (
            isinstance(delivered, bool)
            or not isinstance(delivered, Integral)
            or not 0 <= delivered <= self.target
        ):
            raise ValueError("delivered must be an integer within the mission target")
        if self._rows:
            if snapshot.time < self._rows[-1]["time_s"]:
                raise ValueError("observation time must not go backwards")
            if delivered < self._rows[-1]["delivered"]:
                raise ValueError("the delivered count must not decrease")
        if self._previous is not None:
            self.distance += math.hypot(pose.x - self._previous.x, pose.y - self._previous.y)
        self._previous = pose
        self.collisions += int(collision and not self._colliding)
        self._colliding = collision
        row = dict(
            zip(
                self._writer.fieldnames,
                (
                    snapshot.time,
                    snapshot.state.value,
                    pose.x,
                    pose.y,
                    truth.x,
                    truth.y,
                    math.hypot(pose.x - truth.x, pose.y - truth.y),
                    abs(wrap_angle(pose.theta - truth.theta)),
                    int(delivered),
                    bool(collision),
                    coverage,
                    snapshot.command.linear,
                    snapshot.command.angular,
                    len(snapshot.detections),
                ),
                strict=True,
            )
        )
        self._writer.writerow(row)
        self._file.flush()
        self._rows.append(row)

    def finish(self, *, reason, metadata):
        self._file.close()
        if not self._rows:
            raise ValueError("cannot summarise a run with no observations")
        last = self._rows[-1]
        success = reason == "done" and last["state"] == "done" and last["delivered"] == self.target
        result = {
            "success": success,
            "termination_reason": reason,
            "delivered": last["delivered"],
            "target_deliveries": self.target,
            "cargo_retrieval_fraction": last["delivered"] / self.target,
            "elapsed_s": last["time_s"] - self._rows[0]["time_s"],
            "completion_time_s": (last["time_s"] - self._rows[0]["time_s"]) if success else None,
            "collision_episodes": self.collisions,
            "camera_coverage_fraction": last["camera_coverage_fraction"],
            "position_rmse_m": math.sqrt(
                statistics.mean(row["position_error_m"] ** 2 for row in self._rows)
            ),
            "heading_rmse_rad": math.sqrt(
                statistics.mean(row["heading_error_rad"] ** 2 for row in self._rows)
            ),
            "estimated_path_length_m": self.distance,
            "samples": len(self._rows),
            "metadata": metadata,
        }
        (self.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result


def aggregate(paths, output):
    paths = [Path(path).resolve() for path in paths]
    if len(set(paths)) != len(paths):
        raise ValueError("the same summary file must not be counted more than once")
    if Path(output).resolve() in paths:
        raise ValueError("aggregate output must not overwrite an input summary")
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if not runs:
        raise ValueError("provide at least one summary.json")
    conditions = {
        (run["metadata"].get("scenario"), run["metadata"].get("strategy"), run["target_deliveries"])
        for run in runs
    }
    if len(conditions) != 1:
        raise ValueError("aggregate only runs with the same scenario, strategy and target")
    compatibility_fields = (
        "max_time_s",
        "source_sha256",
        "dependencies",
        "python_version",
        "mission_config",
        "coverage_definition",
        "integration_localization",
    )
    verified, unrecorded = [], []
    for field in compatibility_fields:
        values = [run["metadata"].get(field) for run in runs]
        if any(value != values[0] for value in values[1:]):
            raise ValueError(f"aggregate runs differ in {field}")
        (unrecorded if values[0] is None else verified).append(field)
    times = [run["completion_time_s"] for run in runs if run["success"]]
    result = {
        "runs": len(runs),
        "success_rate": sum(run["success"] for run in runs) / len(runs),
        "mean_completion_time_s_successes_only": statistics.mean(times) if times else None,
        "mean_position_rmse_m": statistics.mean(run["position_rmse_m"] for run in runs),
        "total_collision_episodes": sum(run["collision_episodes"] for run in runs),
        "sources": [str(Path(path).resolve()) for path in paths],
        "condition_fields_verified": verified,
        "condition_fields_not_recorded": unrecorded,
        "unique_recorded_seeds": sorted(
            {run["metadata"]["seed"] for run in runs if "seed" in run["metadata"]}
        ),
        "warning": "Fixed fixtures and chosen seeds are not a generalisation guarantee.",
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(aggregate(args.summaries, args.output), indent=2))


if __name__ == "__main__":
    main()
