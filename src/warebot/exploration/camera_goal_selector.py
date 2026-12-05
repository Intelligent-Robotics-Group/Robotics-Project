import math

import cv2
import numpy as np
from numpy.typing import NDArray

from warebot.config import ExplorationConfig
from warebot.exploration.lidar_frontier import (
    STILL_ANGLE,
    STILL_DISTANCE,
    LidarFrontierSelector,
)
from warebot.geometry import wrap_angle
from warebot.grid import CoverageGrid, GridSpec, OccupancyGrid
from warebot.types import Point, Pose2D, Waypoint


class CameraAwareGoalSelector:
    def __init__(self, config: ExplorationConfig) -> None:
        self._config = config
        self._frontiers = LidarFrontierSelector(config)
        self._goal: Waypoint | None = None
        self._visited: list[Point] = []
        self._anchor: Pose2D | None = None
        self._still = 0
        self._empty = 0

    @property
    def exhausted(self) -> bool:
        return self._empty >= self._config.idle_steps

    def select(self, pose: Pose2D, grid: OccupancyGrid, coverage: CoverageGrid) -> Waypoint | None:
        unseen = grid.free & ~coverage.inspected(self._config.inspected_threshold)

        if self._goal is not None:
            if self._arrived(pose):
                self._visited.append(Point(self._goal.x, self._goal.y))
                self._goal = None
            elif unseen[grid.spec.world_to_cell(self._goal.x, self._goal.y)]:
                return self._goal
            else:
                self._goal = None

        target = self._choose(pose, unseen, grid.spec)
        if target is None:
            return self._frontier(pose, grid, coverage)
        self._goal = Waypoint(target.x, target.y)
        self._anchor = pose
        self._still = 0
        self._empty = 0
        return self._goal

    def _frontier(
        self, pose: Pose2D, grid: OccupancyGrid, coverage: CoverageGrid
    ) -> Waypoint | None:
        goal = self._frontiers.select(pose, grid, coverage)
        if goal is not None:
            self._empty = 0
        elif grid.free.any():
            self._empty += 1
        return goal

    def _arrived(self, pose: Pose2D) -> bool:
        if _distance(pose, self._goal) < self._config.min_goal_distance:
            return True
        moved = _distance(pose, self._anchor) > STILL_DISTANCE
        turned = abs(wrap_angle(pose.theta - self._anchor.theta)) > STILL_ANGLE
        if moved or turned:
            self._anchor = pose
            self._still = 0
            return False
        self._still += 1
        return self._still >= self._config.idle_steps

    def _choose(self, pose: Pose2D, unseen: NDArray[np.bool_], spec: GridSpec) -> Point | None:
        cells = np.argwhere(unseen)
        centres = spec.cells_to_world(cells)
        clear = _away(centres, pose, self._config.min_goal_distance)
        for point in self._visited:
            clear &= _away(centres, point, self._config.goal_separation)
        cells = cells[clear]
        centres = centres[clear]

        mask = np.zeros(spec.shape, dtype=np.uint8)
        mask[cells[:, 0], cells[:, 1]] = 1
        count, labels, _, middles = cv2.connectedComponentsWithStats(mask, connectivity=8)
        region = labels[cells[:, 0], cells[:, 1]]
        middle = middles[region]
        offset = np.hypot(cells[:, 1] - middle[:, 0], cells[:, 0] - middle[:, 1])

        best: Point | None = None
        best_score = 0.0
        for label in range(1, count):
            members = np.flatnonzero(region == label)
            x, y = centres[members[np.argmin(offset[members])]]
            target = Point(float(x), float(y))
            score = len(members) / _distance(pose, target)
            if score > best_score:
                best = target
                best_score = score
        return best


def _away(
    centres: NDArray[np.float64], point: Pose2D | Point, distance: float
) -> NDArray[np.bool_]:
    return np.hypot(centres[:, 0] - point.x, centres[:, 1] - point.y) >= distance


def _distance(a: Pose2D | Point | Waypoint, b: Pose2D | Point | Waypoint) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)
