"""Run paired Webots trials with identical generated worlds for each seed."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from webots_runner import ROOT

from warebot.experiments import paired_summary

STRATEGIES = ("lidar_frontier", "camera_priority")
TERMINATIONS = {"done", "failed", "time_limit", "explore_exhausted"}


def read_trial(folder, returncode):
    """Read a completed mission and verify the simulator and fixture evidence."""
    if returncode not in (0, 1):
        raise ValueError(f"unexpected child exit code {returncode}")

    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    log = (folder / "webots.log").read_text(encoding="utf-8")
    if "Error:" in log:
        raise ValueError("Webots reported an error")
    reason = report["termination_reason"]
    if reason not in TERMINATIONS:
        raise ValueError(f"incomplete mission termination: {reason}")
    if report["acceptance_passed"] != (returncode == 0) or report["success"] != (reason == "done"):
        raise ValueError("mission summary disagrees with termination or exit status")
    if (report["completion_time_s"] is not None) != report["success"]:
        raise ValueError("invalid completion time for mission outcome")

    world = folder / "project/worlds/scenario.wbt"
    digest = hashlib.sha256(world.read_bytes()).hexdigest()
    if digest != config["fixture_sha256"]:
        raise ValueError("generated world hash differs from the run configuration")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--scenario", choices=("multi_dynamic", "warehouse", "multi"), default="multi_dynamic"
    )
    parser.add_argument("--max-time", type=float, default=600)
    parser.add_argument("--port", type=int, default=1259)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be unique")
    if not math.isfinite(args.max_time) or args.max_time <= 0:
        parser.error("--max-time must be finite and positive")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    output = (
        args.output or ROOT / "artifacts" / f"paired_{datetime.now():%Y%m%d-%H%M%S-%f}"
    ).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("output must be an empty directory")
    output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "scenario": args.scenario,
        "seeds": args.seeds,
        "strategies": STRATEGIES,
        "max_time_s": args.max_time,
        "camera_strategy": "Local camera-grid adapter.",
        "valid_mission_outcomes": "All completed simulator runs enter the comparison.",
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    folders, processes = [], []
    for seed in args.seeds:
        strategies = STRATEGIES if seed % 2 == 0 else STRATEGIES[::-1]
        for strategy in strategies:
            folder = output / f"{args.scenario}_{seed}_{strategy}"
            log_path = output / f"{seed}_{strategy}.log"
            print(f"START seed={seed} strategy={strategy}", flush=True)

            returncode, error = None, None
            report = None
            try:
                with log_path.open("w", encoding="utf-8") as log:
                    process = subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            str(ROOT / "scripts/run_experiment.py"),
                            "--scenario",
                            args.scenario,
                            "--seed",
                            str(seed),
                            "--strategy",
                            strategy,
                            "--max-time",
                            str(args.max_time),
                            "--port",
                            str(args.port),
                            "--output",
                            str(folder),
                        ],
                        cwd=ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=340,
                    )
                returncode = process.returncode
                report = read_trial(folder, returncode)
            except (subprocess.TimeoutExpired, OSError, ValueError, KeyError, TypeError) as exc:
                error = str(exc)

            processes.append(
                {
                    "seed": seed,
                    "strategy": strategy,
                    "returncode": returncode,
                    "summary_present": (folder / "summary.json").is_file(),
                    "valid_trial": report is not None,
                    "error": error,
                }
            )
            (output / "processes.json").write_text(
                json.dumps(processes, indent=2), encoding="utf-8"
            )
            if report is not None:
                folders.append(folder)
                print(
                    f"RESULT seed={seed} strategy={strategy}: delivered={report['delivered']} "
                    f"success={report['success']} reason={report['termination_reason']}",
                    flush=True,
                )
            else:
                print(f"INCOMPLETE seed={seed} strategy={strategy}: {error}", flush=True)

    if len(folders) != len(args.seeds) * len(STRATEGIES):
        print(f"Incomplete experiment. See {output / 'processes.json'}.")
        return 2
    result = paired_summary(folders)
    (output / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["strategies"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
