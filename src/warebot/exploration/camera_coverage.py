import math

import numpy as np
from numpy.typing import NDArray

from warebot.config import CameraConfig
from warebot.grid import CoverageGrid, GridSpec, OccupancyGrid
from warebot.types import Pose2D


class CameraCoverageTracker:
    def __init__(self, spec: GridSpec, camera: CameraConfig, step_time: float) -> None:
        self.coverage = CoverageGrid(spec)
        self._distances = np.asarray(camera.detection_distances, dtype=np.float64)
        self._rates = np.asarray(camera.detection_rates, dtype=np.float64)
        self._frames = step_time / camera.frame_interval
        half_view = camera.horizontal_fov / 2
        reach = self._distances[-1]
        spacing = spec.resolution / 2
        rays = math.ceil(2 * half_view * reach / spacing) + 1
        self._bearings = np.linspace(-half_view, half_view, rays)
        self._steps = np.arange(spacing, reach + spacing / 2, spacing)

    def update(self, pose: Pose2D, grid: OccupancyGrid) -> CoverageGrid:
        rows, cols = self._seen(pose, grid)
        centres = grid.spec.cells_to_world(np.column_stack((rows, cols)))
        distances = np.hypot(centres[:, 0] - pose.x, centres[:, 1] - pose.y)
        missed = 1.0 - np.interp(distances, self._distances, self._rates, right=0.0)
        probability = self.coverage.detection_probability
        probability[rows, cols] = 1.0 - (1.0 - probability[rows, cols]) * missed**self._frames
        return self.coverage

    def _seen(self, pose: Pose2D, grid: OccupancyGrid) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
        spec = grid.spec
        headings = pose.theta + self._bearings
        x = pose.x + np.outer(np.cos(headings), self._steps)
        y = pose.y + np.outer(np.sin(headings), self._steps)
        cells = spec.world_to_cells(np.column_stack((x.ravel(), y.ravel())))
        rows = cells[:, 0].reshape(x.shape)
        cols = cells[:, 1].reshape(x.shape)
        inside = (rows >= 0) & (rows < spec.height) & (cols >= 0) & (cols < spec.width)
        rows_in = np.clip(rows, 0, spec.height - 1)
        cols_in = np.clip(cols, 0, spec.width - 1)
        free = grid.free[rows_in, cols_in] & inside
        occupied = grid.occupied[rows_in, cols_in] & inside

        samples = np.arange(len(self._steps))
        blocked = ~free
        first = np.where(blocked.any(axis=1), blocked.argmax(axis=1), len(self._steps))
        seen = samples < first[:, None]
        seen |= (samples == first[:, None]) & occupied
        flat = np.unique(rows[seen] * spec.width + cols[seen])
        return np.divmod(flat, spec.width)
