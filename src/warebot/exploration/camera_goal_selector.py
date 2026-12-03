import math
import cv2
import numpy as np

from warebot.config import ExplorationConfig
from warebot.grid import CoverageGrid, OccupancyGrid
from warebot.types import Point, Pose2D, Waypoint

class CameraAwareGoalSelector:
    def __init__(
        self,
        config: ExplorationConfig,
        inspected_threshold: float = 0.9,
    ) -> None:
        self._config = config
        self._inspected_threshold = inspected_threshold

        self._goal: Waypoint | None = None
        self._visited: list[Point] = []
        self._failed: list[Point] = []
        self._empty = 0

    @property
    def exhausted(self) -> bool:
        return self._empty >= self._config.idle_steps

    def select(
        self,
        pose: Pose2D,
        grid: OccupancyGrid,
        coverage: CoverageGrid,
    ) -> Waypoint | None:
        unseen = grid.free & ~coverage.inspected(self._inspected_threshold)
      
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(
            unseen.astype(np.uint8),
            connectivity=8,
        )

        if self._goal is not None:
            if self._arrived(pose):
                self._visited.append(Point(self._goal.x, self._goal.y))
                self._goal = None
            elif self._goal_still_valid(grid, coverage):
                return self._goal
            else:
                self._goal = None

        candidates: list[tuple[float, Waypoint]] = []

        for label in range(1, count):
            size = int(stats[label, cv2.CC_STAT_AREA])

            if size == 0:
                continue

            rows, cols = np.where(labels == label)
            cells = np.column_stack((rows, cols))
            positions = grid.spec.cells_to_world(cells)

            centre = centroids[label]
            distances_to_centre = np.sum(
                (positions - centre) ** 2,
                axis=1,
            )
            index = int(np.argmin(distances_to_centre))
            target = positions[index]

            point = Point(float(target[0]), float(target[1]))
            distance = math.hypot(point.x - pose.x, point.y - pose.y)

            if distance < self._config.min_goal_distance:
                continue

            if self._near(point, self._visited):
                continue

            if self._attempts(point) >= self._config.goal_attempts:
                continue
              
            score = size / (distance + 1e-6)

            heading = math.atan2(
                point.y - pose.y,
                point.x - pose.x,
            )

            goal = Waypoint(point.x, point.y, heading)
            candidates.append((score, goal))

        if candidates:
            _, self._goal = max(candidates, key=lambda item: item[0])
            self._empty = 0
            return self._goal

        self._goal = None

        if grid.free.any():
            self._empty += 1

        return None

    def unreachable(self, goal: Waypoint) -> None:
        self._failed.append(Point(goal.x, goal.y))

        if self._goal == goal:
            self._goal = None

    def _arrived(self, pose: Pose2D) -> bool:
        if self._goal is None:
            return False

        return math.hypot(
            self._goal.x - pose.x,
            self._goal.y - pose.y,
        ) < self._config.min_goal_distance

    def _goal_still_valid(
        self,
        grid: OccupancyGrid,
        coverage: CoverageGrid,
    ) -> bool:
        if self._goal is None:
            return False

        row, col = grid.spec.world_to_cell(
            self._goal.x,
            self._goal.y,
        )

        if not grid.spec.contains(row, col):
            return False

        return bool(
            grid.free[row, col]
            and not coverage.inspected(self._inspected_threshold)[row, col]
        )

    def _near(self, point: Point, others: list[Point]) -> bool:
        return any(
            self._distance(point, other) < self._config.goal_separation
            for other in others
        )

    def _attempts(self, point: Point) -> int:
        return sum(
            self._distance(point, failed) < self._config.goal_separation
            for failed in self._failed
        )

    @staticmethod
    def _distance(a: Point, b: Point) -> float:
        return math.hypot(a.x - b.x, a.y - b.y)
