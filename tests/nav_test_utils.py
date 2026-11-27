"""Helpers shared by the unit tests: synthetic maps and a tiny kinematic robot."""

import math

import numpy as np

from warebot.planning.occupancy_grid import ORIGIN, OccupancyGridMap
from warebot.planning.transforms import Pose2D


class GridBuilder:
    """Draw rectangles (in grid-frame metres) onto a blank occupancy grid."""

    def __init__(
        self,
        width_m: float,
        height_m: float,
        resolution: float = 0.05,
        fill: int = 0,
        border: bool = False,
    ):
        self.resolution = resolution
        self.width = int(round(width_m / resolution))
        self.height = int(round(height_m / resolution))
        self.values = np.full((self.height, self.width), fill, dtype=np.int16)
        if border:
            self.values[0, :] = self.values[-1, :] = 100
            self.values[:, 0] = self.values[:, -1] = 100

    def rect(self, x0: float, y0: float, x1: float, y1: float, value: int = 100):
        """Fill every cell whose centre lies inside [x0, x1] × [y0, y1]."""
        res = self.resolution
        c0 = max(0, int(math.ceil(x0 / res - 0.5)))
        c1 = min(self.width - 1, int(math.floor(x1 / res - 0.5)))
        r0 = max(0, int(math.ceil(y0 / res - 0.5)))
        r1 = min(self.height - 1, int(math.floor(y1 / res - 0.5)))
        self.values[r0 : r1 + 1, c0 : c1 + 1] = value
        return self

    def cell(self, col: int, row: int, value: int = 100):
        self.values[row, col] = value
        return self

    def build(self, origin: Pose2D = ORIGIN) -> OccupancyGridMap:
        return OccupancyGridMap(
            self.values.ravel(), self.width, self.height, self.resolution, origin
        )


def corridor_with_wall(gap_top: bool = True) -> OccupancyGridMap:
    """4 m × 3 m room with a wall at x = 2 m that leaves a 0.75 m gap at the top."""
    b = GridBuilder(4.0, 3.0, border=True)
    b.rect(1.95, 0.0, 2.05, 2.2)
    return b.build()
