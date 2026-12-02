"""Mapped space is not necessarily camera-inspected space."""

from warebot.config import MapConfig, load_config
from warebot.exploration.camera_coverage import CameraCoverageSelector
from warebot.exploration.lidar_frontier import LidarFrontierSelector
from warebot.grid import CoverageGrid, OccupancyGrid
from warebot.types import Pose2D


def mapped_room():
    grid = OccupancyGrid.from_config(MapConfig(6.0, 0.1, 0.65, 0.35))
    grid.log_odds.fill(-4)
    return grid, CoverageGrid(grid.spec)


def test_camera_blind_spots_are_inspected_after_lidar_mapping_finishes():
    config = load_config()
    grid, coverage = mapped_room()
    pose = Pose2D(0, 0, 0)
    baseline = LidarFrontierSelector(config.exploration)
    for _ in range(config.exploration.idle_steps):
        assert baseline.select(pose, grid, coverage) is None
    assert baseline.exhausted
    selector = CameraCoverageSelector(config.exploration, config.planning)
    goal = selector.select(pose, grid, coverage)
    assert goal is not None
    assert not selector.exhausted
    assert selector.select(Pose2D(goal.x, goal.y, 0), grid, coverage) is None
    assert selector.sweeping


def test_fully_mapped_and_camera_inspected_room_can_finish_exploration():
    config = load_config()
    grid, coverage = mapped_room()
    coverage.detection_probability.fill(1)
    selector = CameraCoverageSelector(config.exploration, config.planning)
    assert selector.select(Pose2D(0, 0, 0), grid, coverage) is None
    assert selector.exhausted
