"""Score the current detector on the original saved Webots observations."""

import argparse
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from warebot.config import load_config  # noqa: E402
from warebot.experiments import source_fingerprint  # noqa: E402
from warebot.perception.detection import ColorCargoDetector  # noqa: E402
from warebot.perception.evaluation import score_frame, summarise_frames  # noqa: E402
from warebot.types import LaserScan  # noqa: E402

SCORE_KEYS = ("true_positives", "false_positives", "false_negatives", "matches")


def verify_replay(frames, results, summary, original_summary):
    original_cases = original_summary["cases"]
    expected = {
        (case, seed, sample) for case in original_cases for seed in range(3) for sample in range(2)
    }
    observed = {(row["case"], row["seed"], row["sample"]) for row in results}
    if len(original_cases) != 12 or len(results) != 72 or observed != expected:
        raise ValueError("Verification requires 72 unique observations across all 12 cases")

    for frame, result in zip(frames, results, strict=True):
        different = [key for key in SCORE_KEYS if frame.get(key) != result[key]]
        if different:
            label = f"{frame['case']}, seed {frame['seed']}, sample {frame['sample']}"
            raise ValueError(f"Replay score differs for {label}: {', '.join(different)}")

    for key in ("overall", "cases"):
        if summary[key] != original_summary[key]:
            raise ValueError(f"Replay summary differs from capture in {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="check against the original scores")
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("output must be an empty directory")
    if (args.input / "INVALID_FIXTURE.json").exists():
        parser.error("input fixture is marked invalid")

    detector = ColorCargoDetector.from_camera(load_config().camera)
    frames = [
        json.loads(line)
        for line in (args.input / "frames.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if not frames:
        parser.error("input fixture contains no observations")

    results, fingerprints = [], {}
    for frame in frames:
        name = f"{frame['seed']}_{frame['case']}_{frame['sample']}.npz"
        if name in fingerprints:
            parser.error(f"duplicate observation: {name}")
        data_bytes = (args.input / "replay" / name).read_bytes()
        fingerprints[name] = hashlib.sha256(data_bytes).hexdigest()
        with np.load(BytesIO(data_bytes), allow_pickle=False) as data:
            scan = LaserScan(
                data["ranges"], data["angles"], float(data["range_min"]), float(data["range_max"])
            )
            candidates = detector.detect_candidates(data["image"], scan)
        results.append(
            {
                "case": frame["case"],
                "seed": frame["seed"],
                "sample": frame["sample"],
                **score_frame(candidates, frame["truth"]),
            }
        )

    summary = {
        "overall": summarise_frames(results),
        "cases": {
            case: summarise_frames([row for row in results if row["case"] == case])
            for case in sorted({row["case"] for row in results})
        },
        "source_sha256": source_fingerprint(ROOT),
        "sensor_file_sha256": fingerprints,
        "original_sensor_directory": str(args.input.resolve()),
        "scope": "Replay of the original camera and LiDAR observations. "
        "Simulator annotations are passed only to the evaluator.",
    }
    if args.verify:
        original_path = args.input / "stress_summary.json"
        original_summary = json.loads(original_path.read_text(encoding="utf-8"))
        try:
            verify_replay(frames, results, summary, original_summary)
        except ValueError as error:
            parser.error(str(error))

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "stress_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "frames.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in results), encoding="utf-8"
    )
    if args.verify:
        print(f"Replay verified: {len(results)} frames.")
    else:
        print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
