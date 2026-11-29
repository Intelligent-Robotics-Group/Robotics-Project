import math

import numpy as np
from numpy.typing import NDArray

from warebot.config import PlanningConfig
from warebot.grid import GridSpec, OccupancyGrid
from warebot.planning import transforms
from warebot.planning.astar import AStarPlanner
from warebot.planning.controller import PurePursuitController
from warebot.planning.costmap import Costmap
from warebot.planning.occupancy_grid import OccupancyGridMap
from warebot.types import LaserScan, Point, Pose2D, Twist, Waypoint

FREE = 0
OCCUPIED = 100
UNKNOWN = -1
STOP = Twist(0.0, 0.0)


class AStarPathPlanner:
    def __init__(self, config: PlanningConfig) -> None:
        self._config = config
        self._planner = AStarPlanner()

    def plan(self, start: Pose2D, goal: Waypoint, grid: OccupancyGrid) -> list[Point] | None:
        radius = self._config.robot_radius
        costmap = Costmap(_grid_map(grid, start, radius), radius, self._config.safety_margin)
        result = self._planner.plan(costmap, (start.x, start.y), (goal.x, goal.y))
        if not result.success:
            return None
        return [Point(x, y) for x, y in result.path]


class PurePursuitFollower:
    def __init__(self, config: PlanningConfig) -> None:
        self._goal_tolerance = config.goal_tolerance
        self._controller = PurePursuitController()
        self._path: list[Point] | None = None

    def follow(self, pose: Pose2D, path: list[Point], scan: LaserScan) -> Twist:
        if len(path) < 2 or _distance(pose, path[-1]) <= self._goal_tolerance:
            return STOP
        if path != self._path:
            self._controller.set_path([(point.x, point.y) for point in path])
            self._path = list(path)
        output = self._controller.compute(transforms.Pose2D(pose.x, pose.y, pose.theta))
        return Twist(output.linear, output.angular)


def _grid_map(grid: OccupancyGrid, robot: Pose2D, radius: float) -> OccupancyGridMap:
    spec = grid.spec
    values = np.full(spec.shape, UNKNOWN, dtype=np.int16)
    values[grid.free] = FREE
    values[grid.occupied] = OCCUPIED
    values[_under(spec, robot, radius)] = FREE
    origin = transforms.Pose2D(spec.origin.x, spec.origin.y, 0.0)
    return OccupancyGridMap(values.ravel(), spec.width, spec.height, spec.resolution, origin)


def _under(spec: GridSpec, robot: Pose2D, radius: float) -> NDArray[np.bool_]:
    rows, cols = np.indices(spec.shape)
    x = spec.origin.x + (cols + 0.5) * spec.resolution
    y = spec.origin.y + (rows + 0.5) * spec.resolution
    return np.hypot(x - robot.x, y - robot.y) <= radius + 2 * spec.resolution


def _distance(pose: Pose2D, point: Point) -> float:
    return math.hypot(point.x - pose.x, point.y - pose.y)
