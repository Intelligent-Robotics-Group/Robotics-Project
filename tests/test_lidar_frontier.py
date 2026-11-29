import pytest

from warebot.config import load_config
from warebot.exploration.lidar_frontier import LidarFrontierSelector
from warebot.grid import CoverageGrid, GridSpec, OccupancyGrid
from warebot.types import Point, Pose2D, Waypoint

SPEC = GridSpec(resolution=0.05, width=80, height=40, origin=Point(-1.0, -0.5))
LEFT_GAP = (slice(17, 24), 4)
RIGHT_GAP = (slice(10, 17), 75)
LEFT_GOAL = Waypoint(-0.725, 0.525)
RIGHT_GOAL = Waypoint(2.725, 0.175)
NEAR_LEFT = Pose2D(-0.2, 0.4, 0.0)
IDLE_STEPS = load_config().exploration.idle_steps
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


@pytest.fixture
def selector() -> LidarFrontierSelector:
    return LidarFrontierSelector(load_config().exploration)


@pytest.fixture
def coverage() -> CoverageGrid:
    return CoverageGrid(SPEC)


def approx(goal: Waypoint) -> tuple[float, float]:
    return pytest.approx((goal.x, goal.y))


def test_nearest_frontier_is_chosen_in_world_coordinates(selector, coverage):
    goal = selector.select(NEAR_LEFT, room(LEFT_GAP, RIGHT_GAP), coverage)

    assert (goal.x, goal.y) == approx(LEFT_GOAL)
    assert goal.heading is None


def test_frontier_closer_than_the_minimum_distance_is_skipped(selector, coverage):
    goal = selector.select(Pose2D(-0.5, 0.475, 0.0), room(LEFT_GAP, RIGHT_GAP), coverage)

    assert (goal.x, goal.y) == approx(RIGHT_GOAL)


def test_goal_is_held_while_its_frontier_remains(selector, coverage):
    grid = room(LEFT_GAP, RIGHT_GAP)

    first = selector.select(NEAR_LEFT, grid, coverage)
    second = selector.select(Pose2D(0.0, 0.3, 0.2), grid, coverage)

    assert second is first


def test_goal_is_replaced_when_its_frontier_disappears(selector, coverage):
    selector.select(NEAR_LEFT, room(LEFT_GAP, RIGHT_GAP), coverage)

    goal = selector.select(NEAR_LEFT, room(RIGHT_GAP), coverage)

    assert (goal.x, goal.y) == approx(RIGHT_GOAL)


def test_reached_goal_is_not_chosen_again(selector, coverage):
    grid = room(LEFT_GAP, RIGHT_GAP)
    selector.select(NEAR_LEFT, grid, coverage)
    selector.select(Pose2D(-0.6, 0.475, 0.0), grid, coverage)

    goal = selector.select(Pose2D(0.5, 0.4, 0.0), grid, coverage)

    assert (goal.x, goal.y) == approx(RIGHT_GOAL)


def test_unreachable_goal_is_retried_only_after_the_others(selector, coverage):
    both = room(LEFT_GAP, RIGHT_GAP)
    left = selector.select(NEAR_LEFT, both, coverage)
    selector.unreachable(left)

    other = selector.select(NEAR_LEFT, both, coverage)
    assert (other.x, other.y) == approx(RIGHT_GOAL)

    retried = selector.select(NEAR_LEFT, room(LEFT_GAP), coverage)
    assert (retried.x, retried.y) == approx(LEFT_GOAL)
    assert not selector.exhausted


def test_goal_is_dropped_after_the_allowed_attempts(selector, coverage):
    grid = room(LEFT_GAP)
    for _ in range(load_config().exploration.goal_attempts):
        selector.unreachable(selector.select(NEAR_LEFT, grid, coverage))

    assert selector.select(NEAR_LEFT, grid, coverage) is None


def test_closed_room_is_exhausted_once_nothing_turns_up(selector, coverage):
    grid = room()

    for _ in range(IDLE_STEPS - 1):
        assert selector.select(NEAR_LEFT, grid, coverage) is None
    assert not selector.exhausted

    selector.select(NEAR_LEFT, grid, coverage)
    assert selector.exhausted


def test_frontier_that_turns_up_in_time_cancels_exhaustion(selector, coverage):
    for _ in range(IDLE_STEPS - 1):
        selector.select(NEAR_LEFT, room(), coverage)

    goal = selector.select(NEAR_LEFT, room(RIGHT_GAP), coverage)
    selector.select(NEAR_LEFT, room(), coverage)

    assert (goal.x, goal.y) == approx(RIGHT_GOAL)
    assert not selector.exhausted


def test_goal_is_given_up_when_the_robot_stops_short_of_it(selector, coverage):
    grid = room(LEFT_GAP, RIGHT_GAP)
    stopped = Pose2D(-0.3, 0.45, 0.0)
    first = selector.select(NEAR_LEFT, grid, coverage)

    for _ in range(IDLE_STEPS):
        assert selector.select(stopped, grid, coverage) is first
    goal = selector.select(stopped, grid, coverage)

    assert (goal.x, goal.y) == approx(RIGHT_GOAL)


def test_turning_on_the_spot_does_not_count_as_stopped(selector, coverage):
    grid = room(LEFT_GAP, RIGHT_GAP)
    first = selector.select(NEAR_LEFT, grid, coverage)

    for step in range(3 * IDLE_STEPS):
        turning = Pose2D(NEAR_LEFT.x, NEAR_LEFT.y, 0.03 * step)
        assert selector.select(turning, grid, coverage) is first


def test_empty_map_is_never_exhausted(selector, coverage):
    grid = OccupancyGrid(SPEC, occupied_threshold=0.65, free_threshold=0.35)

    for _ in range(IDLE_STEPS + 1):
        assert selector.select(NEAR_LEFT, grid, coverage) is None
    assert not selector.exhausted
