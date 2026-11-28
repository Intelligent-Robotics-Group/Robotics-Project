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
    "blue": (((95, 70, 50), (135, 255, 255)),),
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
        """Return every cargo box visible in ``image``, sorted left to right."""
        if image is None or image.size == 0 or image.ndim != 3 or image.shape[2] < 3:
            return []

        height, width = image.shape[:2]
        hsv = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2HSV)
        focal = (width / 2.0) / math.tan(self.config.horizontal_fov / 2.0)
        min_area = self.config.min_area_ratio * width * height

        detections: list[Detection] = []
        for colour, bands in self.config.colours.items():
            mask = self._mask(hsv, bands)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.contourArea(contour) < min_area:
                    continue
                _, _, box_w, box_h = cv2.boundingRect(contour)
                centre_x = cv2.boundingRect(contour)[0] + box_w / 2.0
                bearing = -math.atan2(centre_x - width / 2.0, focal)
                distance = self._distance(bearing, box_h, focal, scan)
                if distance is None:
                    continue
                detections.append(Detection(colour, bearing, distance))

        detections.sort(key=lambda det: det.bearing)
        return detections

    # ------------------------------------------------------------- internals --
    def _mask(self, hsv: NDArray[np.uint8], bands: tuple[HsvRange, ...]) -> NDArray[np.uint8]:
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lower, upper in bands:
            mask |= cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)

    def _distance(
        self,
        bearing: float,
        box_px: int,
        focal: float,
        scan: LaserScan | None,
    ) -> float | None:
        measured = self._scan_range(bearing, scan)
        if measured is not None:
            return measured
        if box_px <= 0:
            return None
        return focal * self.config.box_height / box_px

    def _scan_range(self, bearing: float, scan: LaserScan | None) -> float | None:
        if scan is None:
            return None
        ranges = np.asarray(scan.ranges, dtype=float)
        angles = np.asarray(scan.angles, dtype=float)
        if ranges.size == 0 or angles.size != ranges.size:
            return None
        offset = np.arctan2(np.sin(angles - bearing), np.cos(angles - bearing))
        index = int(np.argmin(np.abs(offset)))
        if abs(offset[index]) > self.config.scan_tolerance:
            return None
        value = float(ranges[index])
        if not math.isfinite(value):
            return None
        if value < scan.range_min or value > scan.range_max:
            return None
        return value


def make_detector(**overrides: float) -> ColorCargoDetector:
    """Convenience constructor, for example ``make_detector(horizontal_fov=1.0)``."""
    return ColorCargoDetector(DetectionConfig(**overrides))
