"""Run reproducible local acceptance cases; never upload or rewrite observed outcomes."""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--full", action="store_true", help="include warehouse, multi-box and comparison"
    )
    args = parser.parse_args()
    output = (
        args.output or ROOT / "artifacts" / f"acceptance_{datetime.now():%Y%m%d-%H%M%S-%f}"
    ).resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    jobs = [("detection", ["scripts/run_detection_demo.py", "--output", str(output / "detection")])]
    cases = [("single", seed, "lidar_frontier") for seed in (0, 1, 2)]
    cases += [("pickup-failure", 0, "lidar_frontier"), ("dropoff-failure", 0, "lidar_frontier")]
    if args.full:
        cases += [
            ("warehouse", 0, "lidar_frontier"),
            ("multi", 0, "lidar_frontier"),
            ("empty", 0, "lidar_frontier"),
            ("warehouse", 0, "camera_priority"),
        ]
    for scenario, seed, strategy in cases:
        name = f"{scenario}_{seed}_{strategy}"
        jobs.append(
            (
                name,
                [
                    "scripts/run_experiment.py",
                    "--scenario",
                    scenario,
                    "--seed",
                    str(seed),
                    "--strategy",
                    strategy,
                    "--max-time",
                    "500",
                    "--output",
                    str(output / name),
                ],
            )
        )
    results = []
    for name, command in jobs:
        print(f"START {name}", flush=True)
        with (output / f"{name}.log").open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                [sys.executable, *command],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=330,
            )
        result = {
            "category": "comparison" if "camera_priority" in name else "core",
            "case": name,
            "passed": completed.returncode == 0,
            "process_exit": completed.returncode,
            "directory": str(output / name),
        }
        summary = output / name / "summary.json"
        if summary.is_file():
            observed = json.loads(summary.read_text(encoding="utf-8"))
            result.update(
                {
                    key: observed[key]
                    for key in (
                        "success",
                        "delivered",
                        "elapsed_s",
                        "termination_reason",
                        "collision_episodes",
                    )
                }
            )
        results.append(result)
        (output / "acceptance.json").write_text(
            json.dumps(
                {
                    "all_passed": all(item["passed"] for item in results),
                    "core_all_passed": all(
                        item["passed"] for item in results if item["category"] == "core"
                    ),
                    "cases": results,
                    "remote_latest_verified": False,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"{'PASS' if result['passed'] else 'FAIL'} {name}", flush=True)
    return 0 if all(item["passed"] for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
