"""Tests for :mod:`warebot.perception.detection`."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from warebot.config import load_config
from warebot.perception.detection import ColorCargoDetector, DetectionConfig
from warebot.types import LaserScan

BGR = {
    "red": (0, 0, 255),
    "green": (0, 255, 0),
    "blue": (255, 0, 0),
    "yellow": (0, 255, 255),
}

WIDTH, HEIGHT = 640, 480


def blank_image() -> NDArray[np.uint8]:
    return np.full((HEIGHT, WIDTH, 3), 255, np.uint8)


def paint(
    image: NDArray[np.uint8],
    colour: str,
    left: int,
    top: int,
    width: int,
    height: int,
) -> NDArray[np.uint8]:
    image[top : top + height, left : left + width] = BGR[colour]
    return image


def scan_all(value: float, beams: int = 360) -> LaserScan:
    angles = np.linspace(-math.pi, math.pi, beams, endpoint=False, dtype=np.float32)
    ranges = np.full(beams, value, np.float32)
    return LaserScan(ranges=ranges, angles=angles, range_min=0.1, range_max=12.0)


def scan_blind(beams: int = 360) -> LaserScan:
    """A scan whose beams never return a usable range."""
    angles = np.linspace(-math.pi, math.pi, beams, endpoint=False, dtype=np.float32)
    ranges = np.full(beams, np.inf, np.float32)
    return LaserScan(ranges=ranges, angles=angles, range_min=0.1, range_max=12.0)


def focal(config: DetectionConfig) -> float:
    return (WIDTH / 2.0) / math.tan(config.horizontal_fov / 2.0)


def test_empty_scene_returns_no_detections() -> None:
    assert ColorCargoDetector().detect(blank_image(), scan_all(2.0)) == []


def test_single_red_box_on_the_left() -> None:
    image = paint(blank_image(), "red", 120, 180, 80, 120)
    detections = ColorCargoDetector().detect(image, scan_all(2.4))

    # The box spans columns 120 to 200, so its centre is 160.
    expected = math.atan2(WIDTH / 2 - 160, focal(DetectionConfig()))
    assert [d.color for d in detections] == ["red"]
    assert detections[0].bearing == pytest.approx(expected, abs=0.01)
    assert detections[0].distance == pytest.approx(2.4, abs=0.01)


def test_four_colours_are_sorted_left_to_right() -> None:
    image = blank_image()
    for index, colour in enumerate(("red", "green", "blue", "yellow")):
        paint(image, colour, 40 + index * 150, 160, 90, 140)

    detections = ColorCargoDetector().detect(image, scan_all(3.0))

    assert {d.color for d in detections} == set(BGR)
    bearings = [d.bearing for d in detections]
    assert bearings == sorted(bearings)
    # The list runs right (negative bearing) to left (positive bearing), so the
    # leftmost box, red, gets the largest bearing and yellow the smallest.
    by_colour = {d.color: d.bearing for d in detections}
    assert bearings[0] < 0.0 < bearings[-1]
    assert by_colour["red"] == max(bearings)
    assert by_colour["yellow"] == min(bearings)


def test_small_blobs_are_ignored() -> None:
    image = paint(blank_image(), "blue", 300, 220, 12, 12)
    assert ColorCargoDetector().detect(image, scan_all(2.0)) == []


def test_distance_falls_back_to_box_height_when_scan_is_blind() -> None:
    image = paint(blank_image(), "yellow", 280, 170, 80, 120)
    config = DetectionConfig()
    detections = ColorCargoDetector(config).detect(image, scan_blind())

    expected = focal(config) * config.box_height / 120
    assert detections[0].distance == pytest.approx(expected, rel=0.02)


def test_greyscale_image_is_rejected() -> None:
    grey = np.full((HEIGHT, WIDTH), 127, np.uint8)
    assert ColorCargoDetector().detect(grey, scan_all(2.0)) == []


def test_defaults_match_the_project_configuration() -> None:
    config = load_config()
    defaults = DetectionConfig()

    assert defaults.horizontal_fov == config.camera.horizontal_fov
    # The cargo in worlds/mvp.wbt is a 0.2 m cube.
    assert defaults.box_height == 0.2


def test_from_camera_copies_the_field_of_view() -> None:
    config = load_config()
    detector = ColorCargoDetector.from_camera(config.camera)

    assert detector.config.horizontal_fov == config.camera.horizontal_fov
    assert detector.config.box_height == DetectionConfig().box_height


def test_from_camera_accepts_overrides() -> None:
    config = load_config()
    detector = ColorCargoDetector.from_camera(config.camera, box_height=0.3)

    assert detector.config.box_height == 0.3
