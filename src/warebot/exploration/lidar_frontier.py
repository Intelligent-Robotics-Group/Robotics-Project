import math

from warebot.config import ExplorationConfig
from warebot.exploration.frontier import detect_frontiers
from warebot.geometry import wrap_angle
from warebot.grid import CoverageGrid, OccupancyGrid
from warebot.types import Point, Pose2D, Waypoint

STILL_DISTANCE = 0.02
STILL_ANGLE = 0.05


class LidarFrontierSelector:
    def __init__(self, config: ExplorationConfig) -> None:
        self._config = config
        self._goal: Waypoint | None = None
        self._visited: list[Point] = []
        self._failed: list[Point] = []
        self._anchor: Pose2D | None = None
        self._still = 0
        self._empty = 0

    @property
    def exhausted(self) -> bool:
        return self._empty >= self._config.idle_steps

    def select(self, pose: Pose2D, grid: OccupancyGrid, coverage: CoverageGrid) -> Waypoint | None:
        frontiers = detect_frontiers(
            grid, self._config.min_frontier_length, self._config.frontier_wall_clearance
        )
        targets = [frontier.target for frontier in frontiers]

        if self._goal is not None:
            if self._arrived(pose):
                self._visited.append(Point(self._goal.x, self._goal.y))
                self._goal = None
            elif self._near(self._goal, targets):
                return self._goal
            else:
                self._goal = None

        target = self._choose(pose, targets)
        if target is not None:
            self._goal = Waypoint(target.x, target.y)
            self._anchor = pose
            self._still = 0
            self._empty = 0
        elif grid.free.any():
            self._empty += 1
        return self._goal

    def unreachable(self, goal: Waypoint) -> None:
        self._failed.append(Point(goal.x, goal.y))
        if self._goal == goal:
            self._goal = None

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

    def _choose(self, pose: Pose2D, targets: list[Point]) -> Point | None:
        candidates = [
            target
            for target in targets
            if _distance(pose, target) >= self._config.min_goal_distance
            and not self._near(target, self._visited)
        ]
        untried = [target for target in candidates if self._attempts(target) == 0]
        retries = [
            target
            for target in candidates
            if 0 < self._attempts(target) < self._config.goal_attempts
        ]
        return min(untried or retries, key=lambda target: _distance(pose, target), default=None)

    def _near(self, point: Point | Waypoint, others: list[Point]) -> bool:
        return any(_distance(point, other) < self._config.goal_separation for other in others)

    def _attempts(self, target: Point) -> int:
        return sum(
            _distance(target, failed) < self._config.goal_separation for failed in self._failed
        )


def _distance(a: Pose2D | Point | Waypoint, b: Pose2D | Point | Waypoint) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)
