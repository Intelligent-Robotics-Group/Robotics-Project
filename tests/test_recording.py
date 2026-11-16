import numpy as np
import pytest

from warebot.recording import Frame, load, save
from warebot.types import LaserScan, Observation, Pose2D, WheelEncoders


def frame(index: int, with_image: bool) -> Frame:
    rng = np.random.default_rng(index)
    ranges = rng.uniform(0.2, 3.5, 360).astype(np.float32)
    ranges[index] = np.inf
    scan = LaserScan(
        ranges=ranges,
        angles=rng.uniform(-np.pi, np.pi, 360).astype(np.float32),
        range_min=0.12,
        range_max=3.5,
    )
    image = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8) if with_image else None
    observation = Observation(0.032 * index, WheelEncoders(0.1 * index, 0.2 * index), scan, image)
    return Frame(observation, Pose2D(0.01 * index, -0.02 * index, 0.03 * index))


def assert_same(actual: Frame, expected: Frame) -> None:
    assert actual.truth == expected.truth
    assert actual.observation.time == expected.observation.time
    assert actual.observation.wheels == expected.observation.wheels
    assert np.array_equal(actual.observation.scan.ranges, expected.observation.scan.ranges)
    assert np.array_equal(actual.observation.scan.angles, expected.observation.scan.angles)
    assert actual.observation.scan.range_min == pytest.approx(expected.observation.scan.range_min)
    assert actual.observation.scan.range_max == pytest.approx(expected.observation.scan.range_max)
    if expected.observation.image is None:
        assert actual.observation.image is None
    else:
        assert np.array_equal(actual.observation.image, expected.observation.image)


def test_recording_survives_a_round_trip(tmp_path):
    frames = [frame(0, True), frame(1, False), frame(2, False), frame(3, True)]
    path = tmp_path / "runs" / "lap.npz"

    save(path, frames)
    loaded = load(path)

    assert len(loaded) == len(frames)
    for actual, expected in zip(loaded, frames, strict=True):
        assert_same(actual, expected)


def test_recording_without_camera_frames(tmp_path):
    frames = [frame(0, False), frame(1, False)]
    path = tmp_path / "lap.npz"

    save(path, frames)

    assert all(loaded.observation.image is None for loaded in load(path))


def test_empty_recording_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        save(tmp_path / "lap.npz", [])
