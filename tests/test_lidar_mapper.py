import dataclasses
import math

import numpy as np
import pytest

from warebot.config import load_config
from warebot.exploration.frontier import detect_frontiers
from warebot.lidar import ray_angles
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
SCANS_TO_FREE = math.floor(log_odds(CONFIG.free_threshold) / MISS) + 1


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
    for _ in range(SCANS_TO_FREE):
        grid = mapper.update(ORIGIN, scan([1.02], [0.0]))

    assert grid.occupied[cell(mapper, 1.03, 0.01)]
    for x in np.arange(0.01, 1.0, 0.05):
        assert grid.free[cell(mapper, x, 0.01)]
    assert grid.unknown[cell(mapper, 1.2, 0.01)]
    assert grid.occupied.sum() == 1


def test_update_returns_the_mapper_grid(mapper):
    assert mapper.update(ORIGIN, scan([1.02], [0.0])) is mapper.grid


def test_ray_without_a_return_clears_space_up_to_the_maximum_range(mapper):
    for _ in range(SCANS_TO_FREE):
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

    for _ in range(SCANS_TO_FREE):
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


LDS_ANGLES = ray_angles(2 * math.pi, 360)
CELL_CENTRE = Pose2D(0.025, 0.025, 0.0)
SIDE_RAYS = [math.radians(0.7), -math.radians(0.7)]


@pytest.fixture
def full_mapper() -> LidarMapper:
    return LidarMapper(load_config().map)


def test_space_between_rays_far_from_the_robot_is_free(full_mapper):
    for _ in range(SCANS_TO_FREE):
        grid = full_mapper.update(ORIGIN, scan(np.full(360, np.inf), LDS_ANGLES))

    rows, cols = np.indices(grid.spec.shape)
    centres = grid.spec.cells_to_world(np.column_stack((rows.ravel(), cols.ravel())))
    away = np.hypot(centres[:, 0] - ORIGIN.x, centres[:, 1] - ORIGIN.y).reshape(grid.spec.shape)
    assert grid.free[away < RANGE_MAX - 0.1].all()
    assert len(detect_frontiers(grid, load_config().exploration.min_frontier_length)) == 1


def test_space_between_rays_stops_short_of_the_wall(full_mapper):
    grid = full_mapper.update(CELL_CENTRE, scan([3.0, 3.0], SIDE_RAYS))

    assert grid.log_odds[full_mapper.grid.spec.world_to_cell(2.85, 0.025)] == pytest.approx(MISS)
    assert grid.log_odds[full_mapper.grid.spec.world_to_cell(3.01, 0.025)] == 0


def test_wall_seen_at_a_glancing_angle_is_not_cleared(full_mapper):
    wall_y = 0.325
    angles = np.radians([8.4, 7.0])
    ranges = (wall_y - CELL_CENTRE.y) / np.sin(angles)

    grid = full_mapper.update(CELL_CENTRE, scan(ranges, angles))

    before_the_hits = full_mapper.grid.spec.world_to_cell(1.85, wall_y)
    between_the_hits = full_mapper.grid.spec.world_to_cell(2.35, wall_y)
    assert grid.log_odds[before_the_hits] == 0
    assert grid.log_odds[between_the_hits] == 0


def test_object_edge_in_front_of_a_far_wall_is_not_joined_to_it(full_mapper):
    grid = full_mapper.update(CELL_CENTRE, scan([1.0, 3.0], SIDE_RAYS))

    behind_edge = full_mapper.grid.spec.world_to_cell(1.5, 0.007)
    assert grid.log_odds[behind_edge] == pytest.approx(MISS)


def test_space_between_a_hit_and_an_open_ray_is_not_filled(full_mapper):
    grid = full_mapper.update(CELL_CENTRE, scan([3.0, np.inf], SIDE_RAYS))

    assert grid.log_odds[full_mapper.grid.spec.world_to_cell(2.5, 0.025)] == 0


def test_space_between_rays_keeps_a_known_obstacle(full_mapper):
    obstacle = full_mapper.grid.spec.world_to_cell(3.0, 0.025)
    full_mapper.grid.log_odds[obstacle] = UPPER

    grid = full_mapper.update(CELL_CENTRE, scan([3.4, 3.4], SIDE_RAYS))

    assert grid.log_odds[obstacle] == pytest.approx(UPPER)
    assert grid.log_odds[full_mapper.grid.spec.world_to_cell(2.9, 0.025)] == pytest.approx(MISS)


def test_space_is_not_filled_across_missing_rays(full_mapper):
    ranges = np.full(360, 3.0)
    ranges[170:190] = 0.05

    grid = full_mapper.update(CELL_CENTRE, scan(ranges, LDS_ANGLES))

    assert grid.log_odds[full_mapper.grid.spec.world_to_cell(1.5, 0.025)] == 0
    assert grid.log_odds[full_mapper.grid.spec.world_to_cell(-1.5, 0.025)] == pytest.approx(MISS)


def test_widely_spaced_rays_are_not_filled_between(mapper):
    grid = mapper.update(ORIGIN, scan([1.5, 1.5], [0.0, math.pi / 2]))

    assert grid.log_odds[cell(mapper, 0.7, 0.7)] == 0


def test_default_probabilities_are_ordered():
    config = load_config().map

    assert 0 < config.min_probability < config.miss_probability < 0.5
    assert 0.5 < config.hit_probability < config.max_probability < 1
    assert config.free_threshold < 0.5 < config.occupied_threshold
