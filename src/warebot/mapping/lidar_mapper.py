import math

import cv2
import numpy as np
from numpy.typing import NDArray

from warebot.config import MapConfig
from warebot.grid import GridSpec, OccupancyGrid
from warebot.types import LaserScan, Pose2D

MAX_RAY_GAP = math.radians(1.5)
MIN_SURFACE_INCIDENCE = math.sin(math.radians(3.0))
GAP_CLEARANCE = 1.5
SUBPIXEL_BITS = 8


def _log_odds(probability: float) -> float:
    return math.log(probability / (1.0 - probability))


class _Neighbours:
    def __init__(
        self, angles: NDArray[np.float64], reach: NDArray[np.float64], hit: NDArray[np.bool_]
    ) -> None:
        self.angles = angles
        self.reach = reach
        self.next_angles = np.roll(angles, -1)
        self.next_reach = np.roll(reach, -1)
        gap = np.mod(self.next_angles - angles, 2 * math.pi)
        self.linked = (gap <= MAX_RAY_GAP) & (hit == np.roll(hit, -1))
        self.both_hit = self.linked & hit
        across = np.hypot(self.next_reach * np.sin(gap), self.next_reach * np.cos(gap) - self.reach)
        self.incidence = _ratio(self.next_reach * np.sin(gap), across)
        self.next_incidence = _ratio(self.reach * np.sin(gap), across)


class LidarMapper:
    def __init__(self, config: MapConfig) -> None:
        self.grid = OccupancyGrid.from_config(config)
        self._hit = _log_odds(config.hit_probability)
        self._miss = _log_odds(config.miss_probability)
        self._lower = _log_odds(config.min_probability)
        self._upper = _log_odds(config.max_probability)
        self._occupied = _log_odds(config.occupied_threshold)

    def update(self, pose: Pose2D, scan: LaserScan) -> OccupancyGrid:
        ranges = scan.ranges.astype(np.float64)
        angles = scan.angles.astype(np.float64)
        usable = np.isfinite(angles) & ~np.isnan(ranges) & (ranges >= scan.range_min)
        if not usable.any():
            return self.grid

        order = np.argsort(angles[usable])
        angles = angles[usable][order]
        ranges = ranges[usable][order]
        hit = ranges <= scan.range_max
        reach = np.minimum(ranges, scan.range_max)
        neighbours = _Neighbours(angles, reach, hit)

        spec = self.grid.spec
        start = spec.world_to_cell(pose.x, pose.y)
        end_cells = spec.world_to_cells(_points(pose, angles, reach))

        log_odds = self.grid.log_odds
        between = self._between(pose, neighbours) & (log_odds <= self._occupied)
        free = self._traced(start, end_cells) | between
        free &= ~self._surface(pose, neighbours)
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

    def _surface(self, pose: Pose2D, neighbours: _Neighbours) -> NDArray[np.bool_]:
        spec = self.grid.spec
        canvas = np.zeros(spec.shape, dtype=np.uint8)
        joined = neighbours.both_hit & (
            np.minimum(neighbours.incidence, neighbours.next_incidence) >= MIN_SURFACE_INCIDENCE
        )
        if not joined.any():
            return canvas.astype(bool)

        first = _points(pose, neighbours.angles[joined], neighbours.reach[joined])
        second = _points(pose, neighbours.next_angles[joined], neighbours.next_reach[joined])
        segments = list(np.stack((_pixels(spec, first), _pixels(spec, second)), axis=1))
        cv2.polylines(
            canvas, segments, isClosed=False, color=1, lineType=cv2.LINE_8, shift=SUBPIXEL_BITS
        )
        return canvas.astype(bool)

    def _between(self, pose: Pose2D, neighbours: _Neighbours) -> NDArray[np.bool_]:
        spec = self.grid.spec
        canvas = np.zeros(spec.shape, dtype=np.uint8)
        nearer = np.minimum(neighbours.reach, neighbours.next_reach)
        incidence = np.where(
            neighbours.reach <= neighbours.next_reach,
            neighbours.incidence,
            neighbours.next_incidence,
        )
        depth = nearer - GAP_CLEARANCE * spec.resolution / np.maximum(incidence, 1e-6)
        depth = np.where(neighbours.linked & (depth > 0), depth, 0.0)
        if not depth.any():
            return canvas.astype(bool)

        corners = np.stack((neighbours.angles, neighbours.next_angles), axis=1).ravel()
        polygon = _pixels(spec, _points(pose, corners, np.repeat(depth, 2)))
        cv2.fillPoly(canvas, [polygon], color=1, lineType=cv2.LINE_8, shift=SUBPIXEL_BITS)
        return canvas.astype(bool)


def _ratio(part: NDArray[np.float64], whole: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.divide(part, whole, out=np.ones_like(whole), where=whole > 0)


def _points(
    pose: Pose2D, angles: NDArray[np.float64], distances: NDArray[np.float64]
) -> NDArray[np.float64]:
    headings = pose.theta + angles
    return np.column_stack(
        (pose.x + distances * np.cos(headings), pose.y + distances * np.sin(headings))
    )


def _pixels(spec: GridSpec, points: NDArray[np.float64]) -> NDArray[np.int32]:
    offset = (points - np.array([spec.origin.x, spec.origin.y])) / spec.resolution - 0.5
    return np.round(offset * (1 << SUBPIXEL_BITS)).astype(np.int32)
