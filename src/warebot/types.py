import math
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class Pose2D:
    x: float
    y: float
    theta: float

    @property
    def position(self) -> Point:
        return Point(self.x, self.y)

    def project(self, bearing: float, distance: float) -> Point:
        heading = self.theta + bearing
        return Point(
            self.x + distance * math.cos(heading),
            self.y + distance * math.sin(heading),
        )


@dataclass(frozen=True, slots=True)
class Waypoint:
    x: float
    y: float
    heading: float | None = None

    def matches_position(self, other: "Waypoint") -> bool:
        """Check that a navigation callback refers to the same XY goal."""
        return math.hypot(self.x - other.x, self.y - other.y) <= 1e-6


@dataclass(frozen=True, slots=True)
class Twist:
    linear: float
    angular: float


@dataclass(frozen=True, slots=True)
class WheelEncoders:
    left: float
    right: float


@dataclass(frozen=True, slots=True, eq=False)
class LaserScan:
    ranges: NDArray[np.float32]
    angles: NDArray[np.float32]
    range_min: float
    range_max: float


@dataclass(frozen=True, slots=True, eq=False)
class Observation:
    time: float
    wheels: WheelEncoders
    scan: LaserScan
    image: NDArray[np.uint8] | None = None


@dataclass(frozen=True, slots=True)
class Detection:
    color: str
    bearing: float
    distance: float


class MissionState(Enum):
    EXPLORE = "explore"
    APPROACH = "approach"
    PICKUP = "pickup"
    DELIVER = "deliver"
    DROP = "drop"
    DONE = "done"
    EXPLORE_EXHAUSTED = "explore_exhausted"
    FAILED = "failed"
