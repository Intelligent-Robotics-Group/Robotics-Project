"""Local two-grid comparison baseline; independent of the team's final implementation."""

import math

import cv2
import numpy as np

from warebot.exploration.lidar_frontier import LidarFrontierSelector
from warebot.planning.navigation import AStarPathPlanner
from warebot.types import Point, Waypoint


class CameraCoverageSelector(LidarFrontierSelector):
    """Prefer unseen frontiers, then inspect mapped-free camera blind spots.

    A bounded sweep at an inspection goal observes different headings. Neither
    fixture geometry nor simulator poses enter goal selection.
    """

    def __init__(self, config, planning):
        super().__init__(config)
        self._planner = AStarPathPlanner(planning)
        self._inspection = None
        self._sweep_left = 0
        self.inspection_goals = 0
        self.sweeps = 0
        self._coverage_complete = False

    @property
    def sweeping(self):
        return self._sweep_left > 0

    @property
    def exhausted(self):
        return self._coverage_complete or super().exhausted

    def select(self, pose, grid, coverage):
        self._coverage = coverage
        if self._sweep_left:
            self._sweep_left -= 1
            self._coverage_complete = False
            return None
        if self._inspection is not None:
            if math.hypot(pose.x - self._inspection.x, pose.y - self._inspection.y) > 0.2:
                return self._inspection
            self._visited.append(Point(self._inspection.x, self._inspection.y))
            self._inspection = None
            self._sweep_left = 59  # 59 camera periods at 0.128 s and 0.85 rad/s.
            self.sweeps += 1
            self._coverage_complete = False
            return None
        goal = super().select(pose, grid, coverage)
        if goal is not None:
            return goal
        clearance = cv2.distanceTransform(grid.free.astype(np.uint8), cv2.DIST_L2, 3)
        eligible = grid.free & ~coverage.inspected(self._config.inspected_threshold)
        eligible &= clearance * grid.spec.resolution > 0.22
        rows, cols = np.nonzero(eligible)
        stride = max(1, round(0.35 / grid.spec.resolution))
        candidates = []
        for row, col in zip(rows, cols, strict=True):
            if row % stride or col % stride:
                continue
            point = grid.spec.cell_to_world(int(row), int(col))
            distance = math.hypot(point.x - pose.x, point.y - pose.y)
            if distance < 0.3 or self._near(point, self._visited):
                continue
            if self._attempts(point) >= self._config.goal_attempts:
                continue
            candidates.append((distance, point))
        for _, point in sorted(candidates, key=lambda item: item[0]):
            target = Waypoint(point.x, point.y)
            if self._planner.plan(pose, target, grid) is None:
                self._failed.append(point)
                continue
            self._inspection = target
            self.inspection_goals += 1
            self._coverage_complete = False
            return target
        self._coverage_complete = bool(grid.free.any())
        return None

    def unreachable(self, goal):
        super().unreachable(goal)
        if goal == self._inspection:
            self._inspection = None

    def _choose(self, pose, targets):
        eligible = [
            point
            for point in targets
            if math.hypot(point.x - pose.x, point.y - pose.y) >= self._config.min_goal_distance
            and not self._near(point, self._visited)
            and self._attempts(point) < self._config.goal_attempts
        ]
        untried = [point for point in eligible if self._attempts(point) == 0]

        def score(point):
            row, col = self._coverage.spec.world_to_cell(point.x, point.y)
            patch = self._coverage.detection_probability[
                max(0, row - 6) : row + 7, max(0, col - 6) : col + 7
            ]
            covered = float(patch.mean()) if patch.size else 0.0
            return math.hypot(point.x - pose.x, point.y - pose.y) + 2 * covered

        return min(untried or eligible, key=score, default=None)
