from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from warebot.grid import OccupancyGrid
from warebot.types import Point


@dataclass(frozen=True, slots=True, eq=False)
class Frontier:
    cells: NDArray[np.intp]
    centroid: Point
    target: Point

    @property
    def size(self) -> int:
        return len(self.cells)


def frontier_mask(grid: OccupancyGrid, wall_clearance: float = 0.0) -> NDArray[np.bool_]:
    reach = round(wall_clearance / grid.spec.resolution)
    kernel = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
    by_walls = cv2.dilate(grid.occupied.astype(np.uint8), kernel).astype(bool)
    unsure = by_walls & (grid.log_odds != 0)
    unknown = np.pad(grid.unknown & ~unsure, 1, constant_values=False)
    touches_unknown = (
        unknown[:-2, 1:-1] | unknown[2:, 1:-1] | unknown[1:-1, :-2] | unknown[1:-1, 2:]
    )
    return grid.free & touches_unknown


def detect_frontiers(
    grid: OccupancyGrid, min_length: float, wall_clearance: float = 0.0
) -> list[Frontier]:
    mask = frontier_mask(grid, wall_clearance)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return []

    rows, cols = np.nonzero(labels)
    order = np.argsort(labels[rows, cols], kind="stable")
    cells = np.column_stack((rows, cols))[order].astype(np.intp)
    areas = stats[1:, cv2.CC_STAT_AREA]
    clusters = np.split(cells, np.cumsum(areas)[:-1])

    min_cells = max(1, round(min_length / grid.spec.resolution))
    frontiers = [_frontier(grid, cluster) for cluster in clusters if len(cluster) >= min_cells]
    frontiers.sort(key=lambda frontier: frontier.size, reverse=True)
    return frontiers


def _frontier(grid: OccupancyGrid, cells: NDArray[np.intp]) -> Frontier:
    positions = grid.spec.cells_to_world(cells)
    centroid = positions.mean(axis=0)
    nearest = positions[np.argmin(np.sum((positions - centroid) ** 2, axis=1))]
    return Frontier(
        cells=cells,
        centroid=Point(float(centroid[0]), float(centroid[1])),
        target=Point(float(nearest[0]), float(nearest[1])),
    )
