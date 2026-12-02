import dataclasses
import math

import numpy as np
import pytest

from warebot.config import CameraConfig, load_config
from warebot.exploration.camera_coverage import CameraCoverageTracker
from warebot.grid import GridSpec, OccupancyGrid
from warebot.lidar import ray_angles
from warebot.mapping.lidar_mapper import LidarMapper
from warebot.types import LaserScan, Pose2D

FREE = -2.0
OCCUPIED = 2.0
STEP_TIME = 0.032
CAMERA = CameraConfig(
    horizontal_fov=1.085,
    frame_interval=0.128,
    detection_distances=[0.4, 2.0, 3.0],
    detection_rates=[0.8, 0.8, 0.4],
)
STEPS_PER_FRAME = round(CAMERA.frame_interval / STEP_TIME)
CENTRE = Pose2D(0.025, 0.025, 0.0)


@pytest.fixture
def grid() -> OccupancyGrid:
    grid = OccupancyGrid(GridSpec.centered(8.0, 0.05), occupied_threshold=0.65, free_threshold=0.35)
    grid.log_odds[:] = FREE
    return grid


@pytest.fixture
def tracker(grid) -> CameraCoverageTracker:
    return CameraCoverageTracker(grid.spec, CAMERA, STEP_TIME)


def seen(tracker, grid, x: float, y: float) -> float:
    return float(tracker.coverage.detection_probability[grid.spec.world_to_cell(x, y)])


def look(tracker, grid, pose: Pose2D = CENTRE, steps: int = STEPS_PER_FRAME):
    for _ in range(steps):
        coverage = tracker.update(pose, grid)
    return coverage


def test_new_coverage_is_empty(tracker):
    assert not tracker.coverage.detection_probability.any()


def test_update_returns_the_tracker_coverage(tracker, grid):
    assert tracker.update(CENTRE, grid) is tracker.coverage


def test_one_frame_interval_in_view_gives_the_detection_rate_of_one_frame(tracker, grid):
    look(tracker, grid)

    assert seen(tracker, grid, 1.025, 0.025) == pytest.approx(0.8, abs=1e-6)


def test_detection_rate_follows_the_table_with_distance(tracker, grid):
    look(tracker, grid)

    assert seen(tracker, grid, 2.525, 0.025) == pytest.approx(0.6, abs=1e-6)


def test_cells_beyond_the_last_distance_are_not_seen(tracker, grid):
    look(tracker, grid)

    assert seen(tracker, grid, 3.225, 0.025) == 0


def test_cells_outside_the_field_of_view_are_not_seen(tracker, grid):
    look(tracker, grid)

    assert seen(tracker, grid, -1.025, 0.025) == 0
    assert seen(tracker, grid, 0.525, 0.925) == 0
    assert seen(tracker, grid, 0.525, -0.875) == 0


def test_view_has_no_holes(tracker, grid):
    look(tracker, grid, steps=1)

    rows, cols = np.indices(grid.spec.shape)
    centres = grid.spec.cells_to_world(np.column_stack((rows.ravel(), cols.ravel())))
    away = np.hypot(centres[:, 0] - CENTRE.x, centres[:, 1] - CENTRE.y)
    bearing = np.arctan2(centres[:, 1] - CENTRE.y, centres[:, 0] - CENTRE.x)
    inner = ((away > 0.1) & (away < 2.9) & (np.abs(bearing) < 0.5)).reshape(grid.spec.shape)
    assert (tracker.coverage.detection_probability[inner] > 0).all()


def test_walls_hide_what_is_behind_them(tracker, grid):
    wall_col = grid.spec.world_to_cell(1.525, 0.0)[1]
    grid.log_odds[:, wall_col] = OCCUPIED

    look(tracker, grid)

    assert seen(tracker, grid, 1.025, 0.025) > 0
    assert seen(tracker, grid, 1.525, 0.025) > 0
    assert seen(tracker, grid, 2.025, 0.025) == 0


def test_unknown_space_is_not_inspected_and_hides_what_is_behind_it(tracker, grid):
    unknown_col = grid.spec.world_to_cell(1.525, 0.0)[1]
    grid.log_odds[:, unknown_col] = 0.0

    look(tracker, grid)

    assert seen(tracker, grid, 1.025, 0.025) > 0
    assert seen(tracker, grid, 1.525, 0.025) == 0
    assert seen(tracker, grid, 2.025, 0.025) == 0


def test_view_follows_the_robot_heading_and_position(tracker, grid):
    look(tracker, grid, Pose2D(1.025, 1.025, math.pi / 2))

    assert seen(tracker, grid, 1.025, 2.025) > 0
    assert seen(tracker, grid, 2.025, 1.025) == 0


def test_repeated_views_build_up_to_inspected(tracker, grid):
    threshold = load_config().exploration.inspected_threshold

    look(tracker, grid, steps=20 * STEPS_PER_FRAME)

    assert seen(tracker, grid, 2.525, 0.025) >= threshold
    assert tracker.coverage.detection_probability.max() <= 1.0


def test_robot_at_or_beyond_the_edge_of_the_map_does_not_fail(tracker, grid):
    look(tracker, grid, Pose2D(3.9, 0.0, 0.0), steps=1)
    look(tracker, grid, Pose2D(6.0, 6.0, 0.0), steps=1)

    assert seen(tracker, grid, 3.975, 0.025) > 0


def test_default_detection_table_is_valid():
    camera = load_config().camera
    distances = np.array(camera.detection_distances)
    rates = np.array(camera.detection_rates)

    assert len(distances) == len(rates) >= 2
    assert distances[0] > 0 and np.all(np.diff(distances) > 0)
    assert np.all((rates >= 0) & (rates <= 1))


def test_room_mapped_by_the_lidar_is_inspected_up_to_its_walls():
    config = load_config()
    map_config = dataclasses.replace(config.map, size=4.0)
    mapper = LidarMapper(map_config)
    tracker = CameraCoverageTracker(mapper.grid.spec, CAMERA, STEP_TIME)
    half = 1.01
    angles = ray_angles(2 * math.pi, 360)
    with np.errstate(divide="ignore"):
        ranges = np.minimum(half / np.abs(np.cos(angles)), half / np.abs(np.sin(angles)))
    scan = LaserScan(ranges.astype(np.float32), angles.astype(np.float32), 0.12, 3.5)
    pose = Pose2D(0.0, 0.0, 0.0)

    for _ in range(10):
        tracker.update(pose, mapper.update(pose, scan))

    probability = tracker.coverage.detection_probability
    assert probability[mapper.grid.spec.world_to_cell(0.9, 0.0)] > 0
    assert probability[mapper.grid.spec.world_to_cell(1.03, 0.0)] > 0
    assert probability[mapper.grid.spec.world_to_cell(1.3, 0.0)] == 0
