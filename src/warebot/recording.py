from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from warebot.types import LaserScan, Observation, Pose2D, WheelEncoders


@dataclass(frozen=True, slots=True)
class Frame:
    observation: Observation
    truth: Pose2D


def save(path: Path, frames: Sequence[Frame]) -> None:
    if not frames:
        raise ValueError("a recording needs at least one frame")
    observations = [frame.observation for frame in frames]
    scan = observations[0].scan
    encoded = {
        index: cv2.imencode(".png", observation.image)[1].ravel()
        for index, observation in enumerate(observations)
        if observation.image is not None
    }
    sizes = [len(data) for data in encoded.values()]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        time=np.array([o.time for o in observations]),
        wheels=np.array([(o.wheels.left, o.wheels.right) for o in observations]),
        ranges=np.stack([o.scan.ranges for o in observations]),
        angles=np.stack([o.scan.angles for o in observations]),
        range_limits=np.array([scan.range_min, scan.range_max]),
        truth=np.array([(f.truth.x, f.truth.y, f.truth.theta) for f in frames]),
        image_frames=np.array(list(encoded), dtype=np.int64),
        image_offsets=np.concatenate(([0], np.cumsum(sizes))).astype(np.int64),
        image_bytes=np.concatenate([*encoded.values(), np.empty(0, dtype=np.uint8)]),
    )


def load(path: Path) -> list[Frame]:
    with np.load(path) as data:
        range_min, range_max = data["range_limits"]
        offsets = data["image_offsets"]
        images = {
            int(frame): cv2.imdecode(
                data["image_bytes"][offsets[i] : offsets[i + 1]], cv2.IMREAD_COLOR
            )
            for i, frame in enumerate(data["image_frames"])
        }
        return [
            Frame(
                Observation(
                    time=float(time),
                    wheels=WheelEncoders(float(wheels[0]), float(wheels[1])),
                    scan=LaserScan(ranges, angles, float(range_min), float(range_max)),
                    image=images.get(index),
                ),
                Pose2D(float(truth[0]), float(truth[1]), float(truth[2])),
            )
            for index, (time, wheels, ranges, angles, truth) in enumerate(
                zip(
                    data["time"],
                    data["wheels"],
                    data["ranges"],
                    data["angles"],
                    data["truth"],
                    strict=True,
                )
            )
        ]
