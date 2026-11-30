"""Tests for :mod:`warebot.perception.detection`."""

from __future__ import annotations

import math

import cv2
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
    config = DetectionConfig()
    depth = focal(config) * config.box_height / 120
    left = (WIDTH / 2 - 160) * config.box_height / 120
    expected = math.atan2(left, depth + config.camera_forward_offset)
    assert [d.color for d in detections] == ["red"]
    assert detections[0].bearing == pytest.approx(expected, abs=0.01)
    assert detections[0].distance == pytest.approx(2.4, abs=0.01)


def test_four_colours_are_sorted_left_to_right() -> None:
    image = blank_image()
    for index, colour in enumerate(("red", "green", "blue", "yellow")):
        paint(image, colour, 40 + index * 150, 160, 90, 140)

    detections = ColorCargoDetector().detect(image, scan_all(3.0))

    assert [d.color for d in detections] == ["red", "green", "blue", "yellow"]
    bearings = [d.bearing for d in detections]
    assert bearings == sorted(bearings, reverse=True)
    assert bearings[-1] < 0.0 < bearings[0]


def test_candidates_keep_pixel_rectangles_and_planner_detections() -> None:
    image = blank_image()
    paint(image, "red", 100, 160, 80, 100)
    paint(image, "blue", 450, 170, 75, 120)
    detector = ColorCargoDetector()
    scan = scan_blind()

    candidates = detector.detect_candidates(image, scan)

    assert [item.bbox for item in candidates] == [(100, 160, 80, 100), (450, 170, 75, 120)]
    assert [item.detection.color for item in candidates] == ["red", "blue"]
    assert candidates[1].detection.bearing < 0.0 < candidates[0].detection.bearing
    assert detector.detect(image, scan) == [item.detection for item in candidates]


def test_small_blobs_are_ignored() -> None:
    image = paint(blank_image(), "blue", 300, 220, 12, 12)
    assert ColorCargoDetector().detect(image, scan_all(2.0)) == []


def test_distance_falls_back_to_box_height_when_scan_is_blind() -> None:
    image = paint(blank_image(), "yellow", 280, 170, 80, 120)
    config = DetectionConfig()
    candidate, = ColorCargoDetector(config).detect_candidates(image, scan_blind())

    expected = focal(config) * config.box_height / 120 + config.camera_forward_offset
    assert candidate.detection.distance == pytest.approx(expected, rel=0.02)
    assert candidate.distance_source == "camera_height"


def test_nearest_valid_in_range_lidar_beam_is_used() -> None:
    image = paint(blank_image(), "yellow", 280, 170, 80, 120)
    scan = LaserScan(
        ranges=np.array([np.inf, 2.5, 15.0, 1.6], dtype=np.float32),
        angles=np.array([0.0, np.nan, 0.002, 0.02], dtype=np.float32),
        range_min=0.1,
        range_max=12.0,
    )

    candidate, = ColorCargoDetector().detect_candidates(image, scan)

    assert candidate.detection.distance == pytest.approx(1.6)
    assert candidate.distance_source == "lidar"


def test_off_axis_camera_fallback_returns_robot_frame_radial_distance() -> None:
    image = paint(blank_image(), "red", 120, 180, 80, 120)
    scan = LaserScan(
        ranges=np.array([2.5], dtype=np.float32),
        angles=np.array([-0.5], dtype=np.float32),
        range_min=0.1,
        range_max=12.0,
    )
    config = DetectionConfig()

    candidate, = ColorCargoDetector(config).detect_candidates(image, scan)
    distance = candidate.detection.distance
    bearing = candidate.detection.bearing

    assert candidate.distance_source == "camera_height"
    assert distance * math.cos(bearing) == pytest.approx(
        focal(config) * config.box_height / 120 + config.camera_forward_offset
    )
    assert distance * math.sin(bearing) == pytest.approx(160 * config.box_height / 120)


def test_vertical_clipping_requires_a_lidar_distance() -> None:
    image = paint(blank_image(), "red", 280, 0, 80, 120)
    detector = ColorCargoDetector()

    assert detector.detect_candidates(image, scan_blind()) == []
    candidate, = detector.detect_candidates(image, scan_all(2.0))
    assert candidate.distance_source == "lidar"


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


def test_floor_colour_below_the_horizon_is_filtered() -> None:
    floor_patch = paint(blank_image(), "green", 120, 300, 200, 150)
    assert ColorCargoDetector().detect(floor_patch, scan_all(2.0)) == []

    settings = DetectionConfig(require_above_horizon=False)
    detections = ColorCargoDetector(settings).detect(floor_patch, scan_all(2.0))
    assert [item.color for item in detections] == ["green"]


def test_desaturated_shelf_is_filtered_but_blue_cargo_remains() -> None:
    image = blank_image()
    image[160:300, 200:350] = (128, 107, 89)  # Shelf material in BGR.
    paint(image, "blue", 420, 160, 90, 140)

    candidates = ColorCargoDetector().detect_candidates(image, scan_all(2.0))

    assert [item.detection.color for item in candidates] == ["blue"]
    assert candidates[0].bbox == (420, 160, 90, 140)


def test_side_clipping_is_filtered_even_when_lidar_is_available() -> None:
    detector = ColorCargoDetector()
    for left in (0, WIDTH - 80):
        image = paint(blank_image(), "red", left, 170, 80, 120)
        assert detector.detect(image, scan_all(2.0)) == []


def test_wide_colour_strip_is_filtered_by_shape() -> None:
    image = paint(blank_image(), "red", 190, 170, 210, 44)
    assert ColorCargoDetector().detect(image, scan_all(2.0)) == []


def test_adjacent_red_hue_bands_keep_two_boxes() -> None:
    hsv = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    hsv[170:270, 200:280] = (3, 255, 255)
    hsv[170:270, 283:363] = (176, 255, 255)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    boxes = ColorCargoDetector().detect_candidates(image, scan_blind())

    assert [(item.detection.color, item.bbox[0]) for item in boxes] == [
        ("red", 200), ("red", 283)
    ]


def test_four_channel_frame_and_invalid_sensor_inputs() -> None:
    detector = ColorCargoDetector()
    image = paint(blank_image(), "red", 220, 170, 80, 120)
    bgra = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    assert [item.color for item in detector.detect(bgra, scan_blind())] == ["red"]

    invalid_frames = (
        "not an image",
        np.zeros((0, 3, 3), dtype=np.uint8),
        np.zeros((10, 10, 5), dtype=np.uint8),
        image.astype(np.float64),
    )
    for image in invalid_frames:
        assert detector.detect(image, scan_blind()) == []


def test_invalid_detector_calibration_is_rejected() -> None:
    for overrides in (
        {"horizontal_fov": math.pi},
        {"box_height": 0.0},
        {"min_area_ratio": 1.0},
        {"scan_tolerance": -0.1},
        {"camera_forward_offset": math.nan},
        {"min_aspect_ratio": 3.0, "max_aspect_ratio": 2.0},
    ):
        with pytest.raises(ValueError):
            DetectionConfig(**overrides)
