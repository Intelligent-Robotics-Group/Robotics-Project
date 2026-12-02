import math

import numpy as np
import pytest

from warebot.config import load_config
from warebot.geometry import wrap_angle
from warebot.grid import GridSpec, OccupancyGrid
from warebot.planning.navigation import STOP, AStarPathPlanner, PurePursuitFollower
from warebot.types import LaserScan, Point, Pose2D, Waypoint

CONFIG = load_config()
SPEC = GridSpec(resolution=0.05, width=120, height=80, origin=Point(-1.0, -2.0))
WALL_COLUMN = 60
GAP_ROWS = slice(56, 79)
START = Pose2D(0.0, -1.0, 0.0)
GOAL = Waypoint(4.0, -1.0)
OCCUPIED = 2.0
FREE = -2.0
UNKNOWN = 0.0
SCAN = LaserScan(
    ranges=np.full(360, np.inf, dtype=np.float32),
    angles=np.linspace(-np.pi, np.pi, 360, endpoint=False, dtype=np.float32),
    range_min=0.12,
    range_max=3.5,
)


def room(gap: bool = True) -> OccupancyGrid:
    grid = OccupancyGrid(SPEC, occupied_threshold=0.65, free_threshold=0.35)
    grid.log_odds[:] = FREE
    grid.log_odds[[0, -1], :] = OCCUPIED
    grid.log_odds[:, [0, -1]] = OCCUPIED
    grid.log_odds[:, WALL_COLUMN] = OCCUPIED
    if gap:
        grid.log_odds[GAP_ROWS, WALL_COLUMN] = FREE
    return grid


def clearance(grid: OccupancyGrid, point: Point | Pose2D, unknown: bool = False) -> float:
    cells = grid.spec.cells_to_world(np.argwhere(grid.unknown if unknown else grid.occupied))
    return float(np.min(np.hypot(cells[:, 0] - point.x, cells[:, 1] - point.y)))


def drive(grid: OccupancyGrid, pose: Pose2D, goal: Waypoint, seconds: float, step: float = 0.032):
    planner = AStarPathPlanner(CONFIG.planning)
    follower = PurePursuitFollower(CONFIG.planning)
    trail = [pose]
    commands = []
    path = None
    for tick in range(round(seconds / step)):
        if tick % round(1.0 / step) == 0:
            path = planner.plan(pose, goal, grid)
            assert path is not None
        command = follower.follow(pose, path, SCAN)
        commands.append(command)
        if command == STOP:
            break
        pose = Pose2D(
            pose.x + command.linear * math.cos(pose.theta) * step,
            pose.y + command.linear * math.sin(pose.theta) * step,
            wrap_angle(pose.theta + command.angular * step),
        )
        trail.append(pose)
    return trail, commands


@pytest.fixture
def planner() -> AStarPathPlanner:
    return AStarPathPlanner(CONFIG.planning)


def test_path_runs_from_start_to_goal_through_the_gap(planner):
    grid = room()

    path = planner.plan(START, GOAL, grid)

    assert (path[0].x, path[0].y) == pytest.approx((START.x, START.y))
    assert (path[-1].x, path[-1].y) == pytest.approx((GOAL.x, GOAL.y))
    assert max(point.y for point in path) > 0.8
    assert all(clearance(grid, point) > CONFIG.planning.robot_radius for point in path)


def test_path_goes_around_an_unexplored_block(planner):
    grid = room()
    grid.log_odds[20:60, 30:50] = UNKNOWN
    goal = Waypoint(1.8, -1.0)

    path = planner.plan(START, goal, grid)

    assert (path[-1].x, path[-1].y) == pytest.approx((goal.x, goal.y))
    assert min(point.y for point in path) < START.y
    assert all(
        clearance(grid, point, unknown=True) > CONFIG.planning.robot_radius for point in path
    )


@pytest.mark.parametrize("under_robot", [UNKNOWN, OCCUPIED])
def test_cells_under_the_robot_do_not_stop_planning(planner, under_robot):
    grid = room()
    row, col = SPEC.world_to_cell(START.x, START.y)
    grid.log_odds[row - 1 : row + 2, col - 1 : col + 2] = under_robot

    path = planner.plan(START, GOAL, grid)

    assert (path[-1].x, path[-1].y) == pytest.approx((GOAL.x, GOAL.y))


def test_closed_wall_gives_no_path(planner):
    assert planner.plan(START, GOAL, room(gap=False)) is None


def test_unexplored_map_gives_no_path(planner):
    grid = OccupancyGrid(SPEC, occupied_threshold=0.65, free_threshold=0.35)

    assert planner.plan(START, GOAL, grid) is None


def test_goal_on_an_obstacle_ends_in_free_space_beside_it(planner):
    grid = room()
    row, col = SPEC.world_to_cell(GOAL.x, GOAL.y)
    grid.log_odds[row - 1 : row + 2, col - 1 : col + 2] = OCCUPIED

    path = planner.plan(START, GOAL, grid)

    end = path[-1]
    assert 0.0 < math.hypot(end.x - GOAL.x, end.y - GOAL.y) <= 0.5
    assert clearance(grid, end) > CONFIG.planning.robot_radius


def test_robot_reaches_the_goal_and_stops():
    grid = room()

    trail, commands = drive(grid, START, GOAL, seconds=120.0)

    last = trail[-1]
    assert math.hypot(last.x - GOAL.x, last.y - GOAL.y) <= CONFIG.planning.goal_tolerance
    assert commands[-1] == STOP
    assert min(clearance(grid, pose) for pose in trail) > CONFIG.planning.robot_radius
    assert max(abs(command.linear) for command in commands) <= CONFIG.robot.max_linear_speed
    assert max(abs(command.angular) for command in commands) <= CONFIG.robot.max_angular_speed


def test_follower_stops_on_a_path_it_has_already_finished():
    follower = PurePursuitFollower(CONFIG.planning)
    path = [Point(0.0, 0.0), Point(1.0, 0.0)]

    assert follower.follow(Pose2D(0.95, 0.0, 0.0), path, SCAN) == STOP


def test_follower_switches_to_a_new_path():
    follower = PurePursuitFollower(CONFIG.planning)
    follower.follow(Pose2D(0.0, 0.0, 0.0), [Point(0.0, 0.0), Point(1.0, 0.0)], SCAN)

    turned = Pose2D(1.0, 0.0, math.pi / 2)
    command = follower.follow(turned, [Point(1.0, 0.0), Point(1.0, 2.0)], SCAN)

    assert command.linear == pytest.approx(0.18)
    assert command.angular == pytest.approx(0.0, abs=1e-9)
