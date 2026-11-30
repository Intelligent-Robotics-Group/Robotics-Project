import dataclasses
import math

import numpy as np
import pytest

from warebot.config import load_config
from warebot.exploration.frontier import detect_frontiers
from warebot.mapping.lidar_mapper import LidarMapper
from warebot.types import LaserScan, Pose2D

CONFIG = dataclasses.replace(load_config().map, size=4.0)
ORIGIN = Pose2D(0.01, 0.01, 0.0)
RANGE_MIN = 0.12
RANGE_MAX = 3.5


def log_odds(probability: float) -> float:
    return math.log(probability / (1.0 - probability))


HIT = log_odds(CONFIG.hit_probability)
MISS = log_odds(CONFIG.miss_probability)
LOWER = log_odds(CONFIG.min_probability)
UPPER = log_odds(CONFIG.max_probability)


def scan(ranges, angles, range_max: float = RANGE_MAX) -> LaserScan:
    return LaserScan(
        ranges=np.array(ranges, dtype=np.float32),
        angles=np.array(angles, dtype=np.float32),
        range_min=RANGE_MIN,
        range_max=range_max,
    )


@pytest.fixture
def mapper() -> LidarMapper:
    return LidarMapper(CONFIG)


def cell(mapper: LidarMapper, x: float, y: float) -> tuple[int, int]:
    return mapper.grid.spec.world_to_cell(x, y)


def test_new_map_is_unknown(mapper):
    assert mapper.grid.unknown.all()
    assert mapper.grid.spec.shape == (80, 80)


def test_ray_marks_the_hit_occupied_and_the_space_before_it_free(mapper):
    for _ in range(2):
        grid = mapper.update(ORIGIN, scan([1.02], [0.0]))

    assert grid.occupied[cell(mapper, 1.03, 0.01)]
    for x in np.arange(0.01, 1.0, 0.05):
        assert grid.free[cell(mapper, x, 0.01)]
    assert grid.unknown[cell(mapper, 1.2, 0.01)]
    assert grid.occupied.sum() == 1


def test_update_returns_the_mapper_grid(mapper):
    assert mapper.update(ORIGIN, scan([1.02], [0.0])) is mapper.grid


def test_ray_without_a_return_clears_space_up_to_the_maximum_range(mapper):
    for _ in range(2):
        grid = mapper.update(ORIGIN, scan([np.inf], [0.0], range_max=1.5))

    assert not grid.occupied.any()
    assert grid.free[cell(mapper, 1.45, 0.01)]
    assert grid.unknown[cell(mapper, 1.6, 0.01)]


def test_reading_beyond_the_maximum_range_is_not_an_obstacle(mapper):
    grid = mapper.update(ORIGIN, scan([1.8], [0.0], range_max=1.5))

    assert not grid.occupied.any()
    assert grid.log_odds[cell(mapper, 1.45, 0.01)] == pytest.approx(MISS)


def test_readings_below_the_minimum_range_and_nan_are_ignored(mapper):
    grid = mapper.update(ORIGIN, scan([0.05, np.nan], [0.0, 1.0]))

    assert not grid.log_odds.any()


def test_ray_follows_the_robot_heading_and_position(mapper):
    pose = Pose2D(0.51, -0.49, math.pi / 2)

    grid = mapper.update(pose, scan([1.02, 1.02], [0.0, -math.pi / 2]))

    assert grid.occupied[cell(mapper, 0.51, 0.54)]
    assert grid.occupied[cell(mapper, 1.54, -0.49)]
    assert grid.occupied.sum() == 2


def test_each_cell_is_updated_once_per_scan(mapper):
    angles = np.linspace(-math.pi, math.pi, 360, endpoint=False)

    grid = mapper.update(ORIGIN, scan(np.full(360, 1.0), angles))

    assert grid.log_odds[cell(mapper, ORIGIN.x, ORIGIN.y)] == pytest.approx(MISS)


def test_hit_wins_over_a_ray_passing_through_the_same_cell(mapper):
    grid = mapper.update(ORIGIN, scan([0.52, 1.02], [0.0, 0.0]))

    assert grid.log_odds[cell(mapper, 0.53, 0.01)] == pytest.approx(HIT)
    assert grid.log_odds[cell(mapper, 0.8, 0.01)] == pytest.approx(MISS)


def test_repeated_evidence_stays_within_the_probability_limits(mapper):
    for _ in range(100):
        grid = mapper.update(ORIGIN, scan([1.02], [0.0]))

    assert grid.log_odds[cell(mapper, 1.03, 0.01)] == pytest.approx(UPPER)
    assert grid.log_odds[cell(mapper, 0.5, 0.01)] == pytest.approx(LOWER)


def test_obstacle_that_moves_away_is_cleared(mapper):
    for _ in range(100):
        mapper.update(ORIGIN, scan([1.02], [0.0]))
    for _ in range(100):
        grid = mapper.update(ORIGIN, scan([1.52], [0.0]))

    assert grid.free[cell(mapper, 1.03, 0.01)]
    assert grid.occupied[cell(mapper, 1.53, 0.01)]


def test_rays_leaving_the_map_are_clipped(mapper):
    pose = Pose2D(1.9, 1.9, 0.0)

    grid = mapper.update(pose, scan([1.0, np.inf], [0.0, math.pi / 4]))

    assert not grid.occupied.any()
    assert grid.log_odds[cell(mapper, 1.97, 1.9)] == pytest.approx(MISS)


def test_robot_outside_the_map_does_not_fail(mapper):
    grid = mapper.update(Pose2D(5.0, 5.0, 0.0), scan([1.0], [0.0]))

    assert not grid.log_odds.any()


def test_closed_room_is_mapped_without_frontiers(mapper):
    half = 1.01
    angles = np.linspace(-math.pi, math.pi, 360, endpoint=False)
    with np.errstate(divide="ignore"):
        ranges = np.minimum(half / np.abs(np.cos(angles)), half / np.abs(np.sin(angles)))
    pose = Pose2D(0.0, 0.0, 0.0)

    for _ in range(3):
        grid = mapper.update(pose, scan(ranges, angles))

    row_low, col_low = cell(mapper, -half, -half)
    row_high, col_high = cell(mapper, half, half)
    walls = np.zeros(grid.spec.shape, dtype=bool)
    walls[row_low : row_high + 1, [col_low, col_high]] = True
    walls[[row_low, row_high], col_low : col_high + 1] = True
    assert grid.occupied[walls].mean() > 0.95
    assert grid.free[row_low + 1 : row_high, col_low + 1 : col_high].all()
    assert grid.unknown[: row_low - 1].all()
    assert detect_frontiers(grid, load_config().exploration.min_frontier_length) == []


def test_default_probabilities_are_ordered():
    config = load_config().map

    assert 0 < config.min_probability < config.miss_probability < 0.5
    assert 0.5 < config.hit_probability < config.max_probability < 1
    assert config.free_threshold < 0.5 < config.occupied_threshold
