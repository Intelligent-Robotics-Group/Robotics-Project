import math
from dataclasses import dataclass, field
from typing import Self

import numpy as np
from numpy.typing import NDArray

from warebot.config import MapConfig
from warebot.types import Point


@dataclass(frozen=True, slots=True)
class GridSpec:
    resolution: float
    width: int
    height: int
    origin: Point

    @classmethod
    def centered(cls, size: float, resolution: float) -> Self:
        cells = round(size / resolution)
        half = cells * resolution / 2
        return cls(resolution, cells, cells, Point(-half, -half))

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        row = math.floor((y - self.origin.y) / self.resolution)
        col = math.floor((x - self.origin.x) / self.resolution)
        return row, col

    def cell_to_world(self, row: int, col: int) -> Point:
        return Point(
            self.origin.x + (col + 0.5) * self.resolution,
            self.origin.y + (row + 0.5) * self.resolution,
        )

    def contains(self, row: int, col: int) -> bool:
        return 0 <= row < self.height and 0 <= col < self.width

    def world_to_cells(self, points: NDArray[np.floating]) -> NDArray[np.intp]:
        offset = points - np.array([self.origin.x, self.origin.y])
        return np.floor(offset / self.resolution).astype(np.intp)[:, ::-1]

    def cells_to_world(self, cells: NDArray[np.integer]) -> NDArray[np.float64]:
        centres = (cells[:, ::-1] + 0.5) * self.resolution
        return centres + np.array([self.origin.x, self.origin.y])


def _log_odds(probability: float) -> float:
    return math.log(probability / (1.0 - probability))


@dataclass(eq=False, slots=True)
class OccupancyGrid:
    spec: GridSpec
    occupied_threshold: float
    free_threshold: float
    log_odds: NDArray[np.float32] = field(init=False)

    def __post_init__(self) -> None:
        self.log_odds = np.zeros(self.spec.shape, dtype=np.float32)

    @classmethod
    def from_config(cls, config: MapConfig) -> Self:
        spec = GridSpec.centered(config.size, config.resolution)
        return cls(spec, config.occupied_threshold, config.free_threshold)

    @property
    def occupied(self) -> NDArray[np.bool_]:
        return self.log_odds > _log_odds(self.occupied_threshold)

    @property
    def free(self) -> NDArray[np.bool_]:
        return self.log_odds < _log_odds(self.free_threshold)

    @property
    def unknown(self) -> NDArray[np.bool_]:
        return ~(self.occupied | self.free)

    def probability(self) -> NDArray[np.float32]:
        return 1.0 / (1.0 + np.exp(-self.log_odds))


@dataclass(eq=False, slots=True)
class CoverageGrid:
    spec: GridSpec
    detection_probability: NDArray[np.float32] = field(init=False)

    def __post_init__(self) -> None:
        self.detection_probability = np.zeros(self.spec.shape, dtype=np.float32)

    def inspected(self, threshold: float) -> NDArray[np.bool_]:
        return self.detection_probability >= threshold
