"""Deterministic fixture motion and honest paired experiment summaries."""

import hashlib
import json
import math
import statistics
from pathlib import Path


def obstacle_position(time_s, config):
    """Environment motion independent of robot state and exploration strategy."""
    if "waypoints_y_m" in config:
        points = config["waypoints_y_m"]
        segments = list(zip(points, points[1:] + points[:1], strict=True))
        durations = [abs(b - a) / config["speed_mps"] for a, b in segments]
        remaining = time_s % sum(durations)
        for (a, b), duration in zip(segments, durations, strict=True):
            if duration > 0 and remaining <= duration:
                return config["x"], a + (b - a) * remaining / duration, 0.22
            remaining -= duration
        return config["x"], points[0], 0.22
    return (
        config["x"],
        config["centre_y"]
        + config["amplitude_m"]
        * math.sin(2 * math.pi * time_s / config["period_s"] + config["phase_rad"]),
        0.22,
    )


def source_fingerprint(root):
    root = Path(root)
    return {
        str(path.relative_to(root)).replace("\\", "/"): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for folder in ("src", "controllers", "scripts", "config")
        for path in sorted((root / folder).rglob("*"))
        if path.is_file() and path.suffix in (".py", ".toml")
    }


def paired_summary(directories):
    runs = []
    for folder in map(Path, directories):
        run = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        config = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
        runs.append((run, config, str(folder.resolve())))
    if not runs:
        raise ValueError("no complete runs")
    conditions = {
        (config["scenario"], config["max_time_s"], run["target_deliveries"])
        for run, config, _ in runs
    }
    if len(conditions) != 1:
        raise ValueError("compare only one scenario, time limit and delivery target")
    pairs = {}
    for run, config, folder in runs:
        key = (config["scenario"], config["seed"])
        group = pairs.setdefault(key, {})
        if config["strategy"] in group:
            raise ValueError("duplicate strategy for the same scenario and seed")
        group[config["strategy"]] = (run, config, folder)
    for group in pairs.values():
        if set(group) != {"lidar_frontier", "camera_priority"}:
            raise ValueError("every seed requires both strategies")
        baseline, camera = (group[name] for name in ("lidar_frontier", "camera_priority"))
        if baseline[1]["fixture_sha256"] != camera[1]["fixture_sha256"]:
            raise ValueError("paired runs did not use identical worlds")
        for name in ("max_time_s", "source_sha256", "dependencies", "python_version"):
            if baseline[1][name] != camera[1][name]:
                raise ValueError("paired runs differ in " + name)
        if baseline[0]["target_deliveries"] != camera[0]["target_deliveries"]:
            raise ValueError("paired runs differ in delivery target")
    result = {"paired_seeds": len(pairs), "strategies": {}, "runs": []}
    result["scenario"], result["max_time_s"], result["target_deliveries"] = next(iter(conditions))
    source_sets = {json.dumps(config["source_sha256"], sort_keys=True) for _, config, _ in runs}
    if len(source_sets) != 1:
        raise ValueError("all seeds must use the same source revision")
    for strategy in ("lidar_frontier", "camera_priority"):
        selected = [
            (run, config, folder) for run, config, folder in runs if config["strategy"] == strategy
        ]
        times = [run["completion_time_s"] for run, _, _ in selected if run["success"]]
        result["strategies"][strategy] = {
            "runs": len(selected),
            "success_rate": sum(run["success"] for run, _, _ in selected) / len(selected),
            "mean_retrieval_fraction": statistics.mean(
                run["cargo_retrieval_fraction"] for run, _, _ in selected
            ),
            "mean_completion_time_s_successes_only": statistics.mean(times) if times else None,
            "total_collision_episodes": sum(run["collision_episodes"] for run, _, _ in selected),
            "mean_position_rmse_m": statistics.mean(
                run["position_rmse_m"] for run, _, _ in selected
            ),
            "mean_camera_coverage_fraction": statistics.mean(
                run["camera_coverage_fraction"] for run, _, _ in selected
            ),
        }
    for run, config, folder in runs:
        result["runs"].append(
            {
                "seed": config["seed"],
                "scenario": config["scenario"],
                "strategy": config["strategy"],
                "directory": folder,
                **{
                    key: run[key]
                    for key in (
                        "success",
                        "delivered",
                        "termination_reason",
                        "collision_episodes",
                        "elapsed_s",
                    )
                },
            }
        )
    result["limitations"] = (
        "Local camera-grid adapter, not the team's unavailable final algorithm. "
        "Small seeded sample; failures remain in every denominator. "
        "Coverage and collision counting remain approximations."
    )
    return result
