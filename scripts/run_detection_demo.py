"""Launch the one-frame Webots detection fixture and check its evidence."""

import argparse
import csv
import sys
from pathlib import Path
from subprocess import TimeoutExpired
from tempfile import mkdtemp

from webots_runner import default_home, run_webots

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_COLORS = {"red", "green", "blue", "yellow"}


def check_evidence(output):
    for suffix in ("raw", "detected"):
        expected = output / f"frame_00000_{suffix}.png"
        if list(output.glob(f"frame_*_{suffix}.png")) != [expected]:
            raise RuntimeError(f"Expected exactly one {suffix} frame named {expected.name}")
        if not expected.is_file() or not expected.stat().st_size:
            raise RuntimeError(f"Missing or empty evidence file: {expected.name}")

    with (output / "detections.csv").open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    colors = {row.get("color") for row in rows}
    if len(rows) != len(EXPECTED_COLORS) or colors != EXPECTED_COLORS:
        raise RuntimeError("Expected exactly one detection of each fixture color in detections.csv")
    if any(row.get("detected") != "True" or not row.get("time_s") for row in rows):
        raise RuntimeError("Detection rows are missing their status or time")
    if len({row["time_s"] for row in rows}) != 1:
        raise RuntimeError("Detection rows must come from the same observation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="empty directory for this run")
    parser.add_argument("--show", action="store_true", help="show Webots during capture")
    parser.add_argument("--port", type=int, default=1259, help="Webots external-controller port")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in 1..65535")

    if args.output is None:
        runs = ROOT / "artifacts" / "detection_demo"
        runs.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix="run_", dir=runs))
    else:
        output = args.output.resolve()
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            parser.error("--output must be an empty directory")
        output.mkdir(parents=True, exist_ok=True)

    print(f"Detection output: {output}", flush=True)
    try:
        exit_code = run_webots(
            default_home(),
            ROOT / "worlds" / "detection_demo.wbt",
            ROOT / "controllers" / "detection_demo" / "detection_demo.py",
            ["--output", output],
            output,
            show=args.show,
            realtime=args.show,
            port=args.port,
            timeout=90,
        )
        if exit_code != 0:
            raise RuntimeError(f"Webots controller returned exit code {exit_code}")
        check_evidence(output)
    except (OSError, RuntimeError, TimeoutExpired) as error:
        print(f"Detection demo failed: {error}. See {output / 'webots.log'}.", file=sys.stderr)
        return 1
    print("Captured one frame and verified four cargo colors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
