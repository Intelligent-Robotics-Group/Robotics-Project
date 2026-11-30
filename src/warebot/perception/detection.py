"""Colour-based cargo box detection.

Implements :class:`warebot.interfaces.CargoDetector`: one camera image plus the
latest LiDAR scan go in, a list of :class:`warebot.types.Detection` comes out.

The detector is deliberately simple and explainable: no training, no GPU, only
OpenCV colour segmentation. It works because the cargo boxes have four flat
colours, so hue alone separates them from the warehouse.

Conventions
-----------
* ``image`` is a BGR ``uint8`` array, as produced by OpenCV and by the Webots
  camera (``uint8``, ``(height, width, 3)``).
* ``bearing`` is measured from the robot's heading towards the left, in radians,
  matching :meth:`warebot.types.Pose2D.project`. A box on the left half of the
  image therefore has a positive bearing.
* ``distance`` is the LiDAR range at that bearing when the scan sees the box,
  otherwise an estimate from the apparent height of the box.

The HSV ranges are a starting point for the Webots warehouse materials and are
exposed on :class:`DetectionConfig` so they can be re-tuned without touching the
code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.typing import NDArray

from warebot.config import CameraConfig
from warebot.types import Detection, LaserScan

#: One colour is described by one or more (lower, upper) HSV ranges.
HsvRange = tuple[tuple[int, int, int], tuple[int, int, int]]

#: Starting HSV ranges, (hue, saturation, value). Red needs two ranges because
#: the hue circle wraps around at 0 / 180.
DEFAULT_HSV_RANGES: dict[str, tuple[HsvRange, ...]] = {
    "red": (
        ((0, 70, 50), (10, 255, 255)),
        ((170, 70, 50), (180, 255, 255)),
    ),
    "green": (((35, 70, 50), (85, 255, 255)),),
    "blue": (((95, 110, 50), (135, 255, 255)),),
    "yellow": (((20, 70, 50), (35, 255, 255)),),
}


@dataclass(slots=True)
class DetectionConfig:
    """Tunable settings for :class:`ColorCargoDetector`."""

    #: Horizontal field of view of the camera, in radians.
    #: Matches [camera] horizontal_fov in config/default.toml.
    horizontal_fov: float = 1.085
    #: Real height of a cargo box, in metres. Used when the scan cannot see it.
    #: The cargo in worlds/mvp.wbt is a 0.2 m cube.
    box_height: float = 0.2
    #: Minimum blob area as a fraction of the image, to ignore noise.
    min_area_ratio: float = 0.004
    #: A LiDAR beam closer than this to the box bearing is treated as the box.
    scan_tolerance: float = 0.06
    #: Colour name -> HSV ranges.
    colours: dict[str, tuple[HsvRange, ...]] = field(
        default_factory=lambda: {name: bands for name, bands in DEFAULT_HSV_RANGES.items()}
    )
    #: Distance from the robot origin to the camera along forward x, in metres.
    camera_forward_offset: float = 0.05
    #: Enable for a level camera mounted below the top of a standard cargo box.
    require_above_horizon: bool = True
    min_aspect_ratio: float = 0.4
    max_aspect_ratio: float = 2.5

    def __post_init__(self) -> None:
        if not 0 < self.horizontal_fov < math.pi:
            raise ValueError("horizontal_fov must be between 0 and pi")
        if not 0 < self.box_height < math.inf:
            raise ValueError("box_height must be finite and positive")
        if not 0 < self.min_area_ratio < 1:
            raise ValueError("min_area_ratio must be between 0 and 1")
        if not 0 <= self.scan_tolerance < math.pi:
            raise ValueError("scan_tolerance must be between 0 and pi")
        if not math.isfinite(self.camera_forward_offset):
            raise ValueError("camera_forward_offset must be finite")
        if not 0 < self.min_aspect_ratio <= self.max_aspect_ratio < math.inf:
            raise ValueError("expected finite, ordered aspect ratio limits")


@dataclass(frozen=True, slots=True)
class CargoCandidate:
    """A detection and the pixel rectangle used to locate it."""

    detection: Detection
    bbox: tuple[int, int, int, int]
    distance_source: str


class ColorCargoDetector:
    """Find coloured cargo boxes in a camera image.

    Example
    -------
    >>> detector = ColorCargoDetector()
    >>> detections = detector.detect(image, scan)   # doctest: +SKIP
    >>> [(d.color, round(d.bearing, 2), round(d.distance, 1)) for d in detections]
    [('red', 0.33, 2.4), ('green', -0.29, 3.1)]
    """

    def __init__(self, config: DetectionConfig | None = None) -> None:
        self.config = config or DetectionConfig()
        self._kernel = np.ones((5, 5), np.uint8)

    @classmethod
    def from_camera(cls, camera: CameraConfig, **overrides: float) -> ColorCargoDetector:
        """Build a detector whose field of view mirrors the robot's camera.

        ``camera`` is the ``[camera]`` section of the project config, so the
        bearing calculation stays correct when the camera settings change.
        """
        values: dict[str, float] = {"horizontal_fov": camera.horizontal_fov}
        values.update(overrides)
        return cls(DetectionConfig(**values))

    # ------------------------------------------------------------------ api --
    def detect(self, image: NDArray[np.uint8], scan: LaserScan) -> list[Detection]:
        """Return detections for the task planner, from left to right."""
        return [candidate.detection for candidate in self.detect_candidates(image, scan)]

    def detect_candidates(
        self, image: NDArray[np.uint8], scan: LaserScan | None
    ) -> list[CargoCandidate]:
        """Return every cargo box visible in ``image``, sorted left to right."""
        if not isinstance(image, np.ndarray):
            return []
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            return []
        if image.size == 0 or image.dtype != np.uint8:
            return []

        height, width = image.shape[:2]
        hsv = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2HSV)
        focal = (width / 2.0) / math.tan(self.config.horizontal_fov / 2.0)
        min_area = self.config.min_area_ratio * width * height

        candidates: list[CargoCandidate] = []
        for colour, bands in self.config.colours.items():
            mask = self._mask(hsv, bands)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.contourArea(contour) < min_area:
                    continue
                x, y, box_w, box_h = cv2.boundingRect(contour)
                if x == 0 or x + box_w >= width:
                    # A clipped box has an unreliable horizontal centre.
                    continue
                aspect = box_w / box_h
                if not self.config.min_aspect_ratio <= aspect <= self.config.max_aspect_ratio:
                    continue
                if self.config.require_above_horizon and y >= height / 2.0:
                    continue

                centre_x = x + box_w / 2.0
                depth = focal * self.config.box_height / box_h
                forward = depth + self.config.camera_forward_offset
                left = (width / 2.0 - centre_x) * depth / focal
                bearing = math.atan2(left, forward)

                distance = self._scan_range(bearing, scan)
                source = "lidar"
                if distance is None:
                    # A box cut off at the top or bottom has an unreliable pixel height.
                    if y == 0 or y + box_h >= height:
                        continue
                    distance = math.hypot(forward, left)
                    source = "camera_height"

                detection = Detection(colour, bearing, distance)
                candidates.append(CargoCandidate(detection, (x, y, box_w, box_h), source))

        candidates.sort(key=lambda candidate: candidate.detection.bearing, reverse=True)
        return candidates

    # ------------------------------------------------------------- internals --
    def _mask(self, hsv: NDArray[np.uint8], bands: tuple[HsvRange, ...]) -> NDArray[np.uint8]:
        combined = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in bands:
            lower_bound = np.array(lower, dtype=np.uint8)
            upper_bound = np.array(upper, dtype=np.uint8)
            band_mask = cv2.inRange(hsv, lower_bound, upper_bound)
            combined = cv2.bitwise_or(combined, band_mask)
        return cv2.morphologyEx(combined, cv2.MORPH_OPEN, self._kernel)

    def _scan_range(self, bearing: float, scan: LaserScan | None) -> float | None:
        if scan is None:
            return None
        ranges = np.asarray(scan.ranges, dtype=float)
        angles = np.asarray(scan.angles, dtype=float)
        if ranges.ndim != 1 or ranges.shape != angles.shape or ranges.size == 0:
            return None

        valid = np.isfinite(angles) & np.isfinite(ranges)
        valid &= (ranges > 0) & (ranges >= scan.range_min) & (ranges <= scan.range_max)
        if not valid.any():
            return None

        ranges = ranges[valid]
        delta = angles[valid] - bearing
        wrapped = np.arctan2(np.sin(delta), np.cos(delta))
        index = int(np.argmin(np.abs(wrapped)))
        if abs(wrapped[index]) > self.config.scan_tolerance:
            return None
        return float(ranges[index])


def make_detector(**overrides: float) -> ColorCargoDetector:
    """Convenience constructor, for example ``make_detector(horizontal_fov=1.0)``."""
    return ColorCargoDetector(DetectionConfig(**overrides))
