"""Real camera stress fixtures. Recognition masks are used ONLY by the evaluator."""

import argparse
import json
import math
import random
import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "controllers/turtlebot")]

import numpy as np  # noqa: E402
from controller import Supervisor  # noqa: E402

from devices import Devices  # noqa: E402
from warebot.config import load_config  # noqa: E402
from warebot.experiments import source_fingerprint  # noqa: E402
from warebot.perception.demo import DetectionDemo  # noqa: E402
from warebot.perception.detection import ColorCargoDetector  # noqa: E402
from warebot.perception.evaluation import score_frame, summarise_frames  # noqa: E402

COLOURS = {
    "red": (0.9, 0.05, 0.05),
    "green": (0.05, 0.9, 0.05),
    "blue": (0.05, 0.05, 0.9),
    "yellow": (0.9, 0.9, 0.05),
}
LABELS = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0)]
CASES = (
    "normal",
    "dim",
    "bright",
    "noise",
    "same_colour_gap",
    "side_occlusion",
    "full_occlusion",
    "distant",
    "off_axis",
    "edge_clipped",
    "floor_only",
    "shelf_only",
)


def configure(robot, case, seed):
    rng = random.Random(seed)
    positions = [(1.4 + rng.uniform(-0.05, 0.05), y) for y in (0.45, 0.15, -0.15, -0.45)]
    colours = list(COLOURS)
    occluder = [8, 8, 0.15]
    if case == "same_colour_gap":
        positions, colours = [(1.6, 0.106), (1.6, -0.106)], ["red", "red"]
    if case in ("side_occlusion", "full_occlusion"):
        positions, colours = [(1.4, 0)], ["red"]
        occluder = [1.0, 0.11 if case == "side_occlusion" else 0, 0.15]
    if case == "distant":
        positions = [(2.5, y) for y in (0.75, 0.25, -0.25, -0.75)]
    if case == "off_axis":
        positions, colours = [(1.4, 0.65), (1.2, -0.5)], ["red", "blue"]
    if case == "edge_clipped":
        positions, colours = [(1.0, 0.6)], ["yellow"]
    if case in ("floor_only", "shelf_only"):
        positions, colours = [], []
    for i in range(4):
        robot.getFromDef(f"STRESS_BOX_{i}").getField("translation").setSFVec3f(
            [*positions[i], 0.1] if i < len(positions) else [8 + i, 8, 0.1]
        )
        material = robot.getFromDef(f"STRESS_MATERIAL_{i}").getField("baseColor")
        desired = list(COLOURS[colours[i]] if i < len(colours) else COLOURS["red"])
        material.setSFColor(desired)
        if not np.allclose(material.getSFColor(), desired):
            raise RuntimeError("fixture material update failed")
    robot.getFromDef("OCCLUDER").getField("translation").setSFVec3f(occluder)
    robot.getFromDef("STRESS_LIGHT").getField("intensity").setSFFloat(
        {"dim": 0.35, "bright": 4.0}.get(case, 2.0)
    )
    noise = 0.03 if case == "noise" else 0.0
    robot.getFromDef("STRESS_CAMERA").getField("noise").setSFFloat(noise)
    return {"positions": positions, "colours": colours, "occluder": occluder, "geometry_seed": seed}


def annotations(robot, camera, colours):
    # Segmentation IDs differ from material colours, including same-colour boxes.
    shape = (camera.getHeight(), camera.getWidth(), 4)
    mask = np.frombuffer(camera.getRecognitionSegmentationImage(), np.uint8).reshape(shape)
    pose = robot.getSelf().getPosition()
    orientation = robot.getSelf().getOrientation()
    theta = math.atan2(orientation[3], orientation[0])
    truth = []
    for i, colour in enumerate(colours):
        bgr = np.array(LABELS[i][::-1], dtype=np.uint8) * 255
        rows, cols = np.nonzero(np.all(mask[:, :, :3] == bgr, axis=2))
        # Ignore sub-pixel/sliver objects; do not use the detector's area threshold.
        if len(rows) < 32:
            continue
        point = robot.getFromDef(f"STRESS_BOX_{i}").getPosition()
        dx, dy = point[0] - pose[0], point[1] - pose[1]
        truth.append(
            {
                "id": i,
                "color": colour,
                "bbox": [
                    int(cols.min()),
                    int(rows.min()),
                    int(cols.max() - cols.min() + 1),
                    int(rows.max() - rows.min() + 1),
                ],
                "visible_pixels": len(rows),
                "robot_xy": [
                    math.cos(theta) * dx + math.sin(theta) * dy,
                    -math.sin(theta) * dx + math.cos(theta) * dy,
                ],
            }
        )
    return truth, mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    robot = Supervisor()
    step = int(robot.getBasicTimeStep())
    config = load_config()
    devices = Devices(robot, config)
    camera_steps = max(1, round(config.camera.frame_interval * 1000 / step))
    camera = robot.getDevice("camera")
    camera.recognitionEnable(camera_steps * step)
    camera.enableRecognitionSegmentation()
    detector = ColorCargoDetector.from_camera(config.camera)
    all_frames = []
    (args.output / "replay").mkdir()
    with (
        closing(DetectionDemo(detector, args.output / "images")) as demo,
        (args.output / "frames.jsonl").open("w", encoding="utf-8") as log,
    ):
        for seed in (0, 1, 2):
            for case in CASES:
                fixture = configure(robot, case, seed)
                sample = 0
                for i in range(16 + 2 * camera_steps):
                    if robot.step(step) == -1:
                        raise RuntimeError("simulation closed before stress fixtures finished")
                    observation = devices.observe()
                    if i < 16 or observation.image is None:
                        continue
                    candidates = demo.update(
                        observation.time, observation.image, observation.scan, save_frame=True
                    )
                    truth, mask = annotations(robot, camera, fixture["colours"])
                    scoring = score_frame(candidates, truth)
                    frame = {
                        "case": case,
                        "seed": seed,
                        "sample": sample,
                        "fixture": fixture,
                        "truth": truth,
                        **scoring,
                        "image_index": len(all_frames),
                    }
                    log.write(json.dumps(frame) + "\n")
                    log.flush()
                    np.savez_compressed(
                        args.output / "replay" / f"{seed}_{case}_{sample}.npz",
                        image=observation.image,
                        ranges=observation.scan.ranges,
                        angles=observation.scan.angles,
                        segmentation=mask,
                        range_min=observation.scan.range_min,
                        range_max=observation.scan.range_max,
                    )
                    all_frames.append(frame)
                    sample += 1
                if sample != 2:
                    raise RuntimeError(
                        f"{case} seed {seed}: expected 2 camera frames, got {sample}"
                    )
    result = {
        "overall": summarise_frames(all_frames),
        "cases": {
            case: summarise_frames([x for x in all_frames if x["case"] == case]) for case in CASES
        },
        "source_sha256": source_fingerprint(ROOT),
        "scope": "Twelve controlled Webots fixtures, three geometry seeds, two frames each. "
        "Repeated frames are not independent trials. Edge clipping is measured "
        "as a miss even when intentional abstention is safer. Simulator segmentation "
        "and truth are evaluator-only. No dataset-generalisation claim.",
        "matching": "Same colour and one-to-one bounding-box IoU >= 0.3; visible mask >=32 px. "
        "Position errors compare visible-surface estimates to box centres.",
    }
    (args.output / "stress_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["overall"]), flush=True)
    robot.simulationQuit(0)


if __name__ == "__main__":
    main()
