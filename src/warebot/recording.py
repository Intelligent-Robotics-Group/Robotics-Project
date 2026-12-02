import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from warebot.types import LaserScan, Observation, Pose2D, WheelEncoders


@dataclass(frozen=True, slots=True)
class Frame:
    observation: Observation
    truth: Pose2D


class Recorder:
    def __init__(self) -> None:
        self._time: list[float] = []
        self._wheels: list[tuple[float, float]] = []
        self._ranges: list[NDArray[np.float32]] = []
        self._angles: list[NDArray[np.float32]] = []
        self._truth: list[tuple[float, float, float]] = []
        self._image_frames: list[int] = []
        self._images: list[NDArray[np.uint8]] = []
        self._range_limits = (0.0, 0.0)

    def __len__(self) -> int:
        return len(self._time)

    def add(self, observation: Observation, truth: Pose2D) -> None:
        if observation.image is not None:
            self._image_frames.append(len(self._time))
            self._images.append(cv2.imencode(".png", observation.image)[1].ravel())
        scan = observation.scan
        self._time.append(observation.time)
        self._wheels.append((observation.wheels.left, observation.wheels.right))
        self._ranges.append(scan.ranges)
        self._angles.append(scan.angles)
        self._truth.append((truth.x, truth.y, truth.theta))
        self._range_limits = (scan.range_min, scan.range_max)

    def save(self, path: Path, compress: bool = True) -> None:
        if not self._time:
            raise ValueError("a recording needs at least one frame")
        sizes = [len(image) for image in self._images]
        write = np.savez_compressed if compress else np.savez
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        with partial.open("wb") as file:
            write(
                file,
                time=np.array(self._time),
                wheels=np.array(self._wheels),
                ranges=np.stack(self._ranges),
                angles=np.stack(self._angles),
                range_limits=np.array(self._range_limits),
                truth=np.array(self._truth),
                image_frames=np.array(self._image_frames, dtype=np.int64),
                image_offsets=np.concatenate(([0], np.cumsum(sizes))).astype(np.int64),
                image_bytes=np.concatenate([*self._images, np.empty(0, dtype=np.uint8)]),
            )
        os.replace(partial, path)


def save(path: Path, frames: Sequence[Frame]) -> None:
    recorder = Recorder()
    for frame in frames:
        recorder.add(frame.observation, frame.truth)
    recorder.save(path)


def load(path: Path) -> list[Frame]:
    with np.load(path) as data:
        range_min, range_max = data["range_limits"]
        offsets = data["image_offsets"]
        encoded = data["image_bytes"]
        images = {
            int(frame): cv2.imdecode(encoded[offsets[i] : offsets[i + 1]], cv2.IMREAD_COLOR)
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
