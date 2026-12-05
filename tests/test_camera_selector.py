import math

import pytest

from warebot.config import load_config
from warebot.exploration.camera_goal_selector import CameraAwareGoalSelector
from warebot.grid import CoverageGrid, GridSpec, OccupancyGrid
from warebot.types import Point, Pose2D, Waypoint

SPEC = GridSpec(resolution=0.05, width=80, height=40, origin=Point(-1.0, -0.5))
CONFIG = load_config().exploration
LEFT = (slice(18, 23), slice(8, 13))
RIGHT = (slice(17, 24), slice(62, 69))
WIDE = (slice(8, 31), slice(20, 61))
GAP = (slice(17, 24), 4)
LEFT_GOAL = Waypoint(-0.475, 0.525)
RIGHT_GOAL = Waypoint(2.275, 0.525)
WIDE_GOAL = Waypoint(1.025, 0.475)
GAP_GOAL = Waypoint(-0.725, 0.525)
MIDDLE = Pose2D(0.9, 0.525, 0.0)
NEAR_LEFT = Pose2D(0.125, 0.525, 0.0)
OCCUPIED = 2.0
FREE = -2.0
UNKNOWN = 0.0


def room(*gaps: tuple[slice, int]) -> OccupancyGrid:
    grid = OccupancyGrid(SPEC, occupied_threshold=0.65, free_threshold=0.35)
    grid.log_odds[4:36, 4:76] = OCCUPIED
    grid.log_odds[5:35, 5:75] = FREE
    for gap in gaps:
        grid.log_odds[gap] = UNKNOWN
    return grid


def seen_except(*patches: tuple[slice, slice]) -> CoverageGrid:
    coverage = CoverageGrid(SPEC)
    coverage.detection_probability[:] = 1.0
    for patch in patches:
        coverage.detection_probability[patch] = 0.0
    return coverage


def unseen(coverage: CoverageGrid, goal: Waypoint) -> bool:
    return coverage.detection_probability[SPEC.world_to_cell(goal.x, goal.y)] == 0.0


@pytest.fixture
def selector() -> CameraAwareGoalSelector:
    return CameraAwareGoalSelector(CONFIG)


def approx(goal: Waypoint) -> tuple[float, float]:
    return pytest.approx((goal.x, goal.y))


def test_goal_is_the_region_middle(selector):
    goal = selector.select(MIDDLE, room(), seen_except(RIGHT))

    assert (goal.x, goal.y) == approx(RIGHT_GOAL)
    assert goal.heading is None


def test_larger_region_wins(selector):
    goal = selector.select(MIDDLE, room(), seen_except(LEFT, RIGHT))

    assert (goal.x, goal.y) == approx(RIGHT_GOAL)


def test_nearer_region_wins(selector):
    goal = selector.select(NEAR_LEFT, room(), seen_except(LEFT, RIGHT))

    assert (goal.x, goal.y) == approx(LEFT_GOAL)


def test_ignores_cells_that_are_not_free(selector):
    grid = room()
    grid.log_odds[RIGHT] = OCCUPIED
    grid.log_odds[LEFT] = OCCUPIED

    assert selector.select(MIDDLE, grid, seen_except(LEFT, RIGHT)) is None


def test_holds_goal_while_unseen(selector):
    grid = room()
    coverage = seen_except(LEFT, RIGHT)

    short = Pose2D(RIGHT_GOAL.x - 0.45, RIGHT_GOAL.y, 0.0)

    first = selector.select(MIDDLE, grid, coverage)
    second = selector.select(short, grid, coverage)

    assert second is first


def test_drops_goal_once_seen(selector):
    grid = room()
    selector.select(MIDDLE, grid, seen_except(LEFT, RIGHT))

    goal = selector.select(MIDDLE, grid, seen_except(LEFT))

    assert (goal.x, goal.y) == approx(LEFT_GOAL)


def test_skips_cells_under_the_robot(selector):
    at_left = Pose2D(LEFT_GOAL.x, LEFT_GOAL.y, 0.0)

    assert selector.select(at_left, room(), seen_except(LEFT)) is None


def test_reached_goal_is_not_chosen_again(selector):
    grid = room()
    coverage = seen_except(LEFT, RIGHT)
    selector.select(MIDDLE, grid, coverage)
    selector.select(Pose2D(2.0, 0.525, 0.0), grid, coverage)

    goal = selector.select(MIDDLE, grid, coverage)

    assert (goal.x, goal.y) == approx(LEFT_GOAL)


def test_wide_region_gets_another_goal(selector):
    grid = room()
    coverage = seen_except(WIDE)
    first = selector.select(Pose2D(-0.5, 0.475, 0.0), grid, coverage)
    assert (first.x, first.y) == approx(WIDE_GOAL)
    selector.select(Pose2D(0.8, 0.475, 0.0), grid, coverage)

    goal = selector.select(Pose2D(-0.5, 0.475, 0.0), grid, coverage)

    assert unseen(coverage, goal)
    assert math.hypot(goal.x - first.x, goal.y - first.y) >= CONFIG.goal_separation


def test_gives_up_when_the_robot_stops(selector):
    grid = room()
    coverage = seen_except(LEFT, RIGHT)
    stopped = Pose2D(1.0, 0.525, 0.0)
    first = selector.select(MIDDLE, grid, coverage)

    for _ in range(CONFIG.idle_steps):
        assert selector.select(stopped, grid, coverage) is first
    goal = selector.select(stopped, grid, coverage)

    assert (goal.x, goal.y) == approx(LEFT_GOAL)


def test_new_goal_restarts_the_stop_count(selector):
    grid = room()
    stopped = Pose2D(1.0, 0.525, 0.0)
    selector.select(MIDDLE, grid, seen_except(LEFT, RIGHT))
    for _ in range(CONFIG.idle_steps - 1):
        selector.select(stopped, grid, seen_except(LEFT, RIGHT))

    second = selector.select(stopped, grid, seen_except(LEFT))

    assert (second.x, second.y) == approx(LEFT_GOAL)
    for _ in range(CONFIG.idle_steps - 1):
        assert selector.select(stopped, grid, seen_except(LEFT)) is second


def test_turning_is_not_stopping(selector):
    grid = room()
    coverage = seen_except(LEFT, RIGHT)
    first = selector.select(MIDDLE, grid, coverage)

    for step in range(3 * CONFIG.idle_steps):
        turning = Pose2D(MIDDLE.x, MIDDLE.y, 0.03 * step)
        assert selector.select(turning, grid, coverage) is first


def test_falls_back_to_a_frontier(selector):
    goal = selector.select(MIDDLE, room(GAP), seen_except())

    assert (goal.x, goal.y) == approx(GAP_GOAL)


def test_region_comes_before_a_frontier(selector):
    goal = selector.select(NEAR_LEFT, room(GAP), seen_except(RIGHT))

    assert (goal.x, goal.y) == approx(RIGHT_GOAL)


def test_seen_room_is_exhausted(selector):
    grid = room()

    for _ in range(CONFIG.idle_steps - 1):
        assert selector.select(MIDDLE, grid, seen_except()) is None
    assert not selector.exhausted

    selector.select(MIDDLE, grid, seen_except())
    assert selector.exhausted


def test_new_region_cancels_exhaustion(selector):
    grid = room()
    for _ in range(CONFIG.idle_steps - 1):
        selector.select(MIDDLE, grid, seen_except())

    goal = selector.select(MIDDLE, grid, seen_except(RIGHT))
    selector.select(MIDDLE, grid, seen_except())

    assert (goal.x, goal.y) == approx(RIGHT_GOAL)
    assert not selector.exhausted


def test_new_frontier_cancels_exhaustion(selector):
    for _ in range(CONFIG.idle_steps - 1):
        selector.select(MIDDLE, room(), seen_except())

    goal = selector.select(MIDDLE, room(GAP), seen_except())
    selector.select(MIDDLE, room(), seen_except())

    assert (goal.x, goal.y) == approx(GAP_GOAL)
    assert not selector.exhausted


def test_empty_map_is_never_exhausted(selector):
    grid = OccupancyGrid(SPEC, occupied_threshold=0.65, free_threshold=0.35)

    for _ in range(CONFIG.idle_steps + 1):
        assert selector.select(MIDDLE, grid, CoverageGrid(SPEC)) is None
    assert not selector.exhausted
