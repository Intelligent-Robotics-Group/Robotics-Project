import math

import cv2
import numpy as np
from numpy.typing import NDArray

from warebot.config import MapConfig
from warebot.grid import OccupancyGrid
from warebot.types import LaserScan, Pose2D


def _log_odds(probability: float) -> float:
    return math.log(probability / (1.0 - probability))


class LidarMapper:
    def __init__(self, config: MapConfig) -> None:
        self.grid = OccupancyGrid.from_config(config)
        self._hit = _log_odds(config.hit_probability)
        self._miss = _log_odds(config.miss_probability)
        self._lower = _log_odds(config.min_probability)
        self._upper = _log_odds(config.max_probability)

    def update(self, pose: Pose2D, scan: LaserScan) -> OccupancyGrid:
        ranges = scan.ranges.astype(np.float64)
        angles = scan.angles.astype(np.float64)
        usable = np.isfinite(angles) & ~np.isnan(ranges) & (ranges >= scan.range_min)
        if not usable.any():
            return self.grid

        ranges = ranges[usable]
        headings = pose.theta + angles[usable]
        hit = ranges <= scan.range_max
        reach = np.minimum(ranges, scan.range_max)
        ends = np.column_stack(
            (pose.x + reach * np.cos(headings), pose.y + reach * np.sin(headings))
        )

        spec = self.grid.spec
        start = spec.world_to_cell(pose.x, pose.y)
        end_cells = spec.world_to_cells(ends)

        free = self._traced(start, end_cells)
        occupied = np.zeros(spec.shape, dtype=bool)
        hit_cells = end_cells[hit]
        inside = (
            (hit_cells[:, 0] >= 0)
            & (hit_cells[:, 0] < spec.height)
            & (hit_cells[:, 1] >= 0)
            & (hit_cells[:, 1] < spec.width)
        )
        occupied[hit_cells[inside, 0], hit_cells[inside, 1]] = True
        free &= ~occupied

        log_odds = self.grid.log_odds
        log_odds[free] += self._miss
        log_odds[occupied] += self._hit
        np.clip(log_odds, self._lower, self._upper, out=log_odds)
        return self.grid

    def _traced(self, start: tuple[int, int], ends: NDArray[np.intp]) -> NDArray[np.bool_]:
        canvas = np.zeros(self.grid.spec.shape, dtype=np.uint8)
        row, col = start
        lines = [
            np.array([[col, row], [end_col, end_row]], dtype=np.int32) for end_row, end_col in ends
        ]
        cv2.polylines(canvas, lines, isClosed=False, color=1, thickness=1, lineType=cv2.LINE_8)
        return canvas.astype(bool)
