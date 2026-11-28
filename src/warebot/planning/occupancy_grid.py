import math
from collections.abc import Sequence
from enum import IntEnum

import numpy as np

from warebot.planning.transforms import Pose2D

ORIGIN = Pose2D(0.0, 0.0, 0.0)


class CellState(IntEnum):
    FREE = 0
    OCCUPIED = 1
    UNKNOWN = 2


class OccupancyGridMap:
    def __init__(
        self,
        data: Sequence[int],
        width: int,
        height: int,
        resolution: float,
        origin: Pose2D = ORIGIN,
        occupied_threshold: int = 65,
        free_threshold: int = 25,
    ):
        if width <= 0 or height <= 0:
            raise ValueError(f"grid must be non-empty, got {width} x {height}")
        if not math.isfinite(resolution) or resolution <= 0.0:
            raise ValueError(f"resolution must be positive, got {resolution}")
        if not 0 <= free_threshold < occupied_threshold <= 100:
            raise ValueError("thresholds must satisfy 0 <= free < occupied <= 100")

        if not all(math.isfinite(v) for v in origin):
            raise ValueError("map origin must be finite")
        values = np.asarray(data, dtype=np.int16)
        if values.size != width * height:
            raise ValueError(f"expected {width * height} cells, got {values.size}")

        self.width = int(width)
        self.height = int(height)
        self.resolution = float(resolution)
        self.origin = Pose2D(*origin)
        # 2D view indexed [row, col], i.e. [y, x].
        self.values = values.reshape(self.height, self.width)
        self.occupied = self.values >= occupied_threshold
        self.free = (self.values >= 0) & (self.values <= free_threshold)
        self.unknown = ~(self.occupied | self.free)

        self._cos = math.cos(self.origin.yaw)
        self._sin = math.sin(self.origin.yaw)

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:

        dx = x - self.origin.x
        dy = y - self.origin.y

        gx = self._cos * dx + self._sin * dy
        gy = -self._sin * dx + self._cos * dy

        return math.floor(gx / self.resolution), math.floor(gy / self.resolution)

    def grid_to_world(self, col: int, row: int) -> tuple[float, float]:

        gx = (col + 0.5) * self.resolution
        gy = (row + 0.5) * self.resolution
        return (
            self.origin.x + self._cos * gx - self._sin * gy,
            self.origin.y + self._sin * gx + self._cos * gy,
        )

    def in_bounds(self, col: int, row: int) -> bool:
        return 0 <= col < self.width and 0 <= row < self.height

    def world_in_bounds(self, x: float, y: float) -> bool:
        return self.in_bounds(*self.world_to_grid(x, y))

    def cell_state(self, col: int, row: int) -> CellState | None:

        if not self.in_bounds(col, row):
            return None
        if self.occupied[row, col]:
            return CellState.OCCUPIED
        if self.free[row, col]:
            return CellState.FREE
        return CellState.UNKNOWN
