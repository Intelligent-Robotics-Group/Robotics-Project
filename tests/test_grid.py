import numpy as np
import pytest

from warebot.config import load_config
from warebot.grid import CoverageGrid, GridSpec, OccupancyGrid
from warebot.types import Point


@pytest.fixture
def spec() -> GridSpec:
    return GridSpec.centered(size=4.0, resolution=0.05)


@pytest.fixture
def grid(spec: GridSpec) -> OccupancyGrid:
    return OccupancyGrid(spec, occupied_threshold=0.65, free_threshold=0.35)


def test_centered_spec_puts_world_origin_in_the_middle(spec):
    assert spec.shape == (80, 80)
    assert spec.origin == Point(-2.0, -2.0)
    assert spec.world_to_cell(0.01, 0.01) == (40, 40)


def test_rows_follow_y_and_columns_follow_x(spec):
    assert spec.world_to_cell(1.02, 0.01) == (40, 60)
    assert spec.world_to_cell(0.01, 1.02) == (60, 40)


def test_cell_centre_maps_back_to_the_same_cell(spec):
    centre = spec.cell_to_world(12, 30)
    assert spec.world_to_cell(centre.x, centre.y) == (12, 30)


def test_contains_rejects_cells_outside_the_grid(spec):
    assert spec.contains(0, 0)
    assert spec.contains(79, 79)
    assert not spec.contains(-1, 0)
    assert not spec.contains(0, 80)


def test_array_conversion_matches_scalar_conversion(spec):
    points = np.array([[0.01, 0.01], [1.02, -0.51], [-1.99, 1.99]])
    cells = spec.world_to_cells(points)
    assert [tuple(cell) for cell in cells] == [spec.world_to_cell(x, y) for x, y in points]

    centres = [spec.cell_to_world(row, col) for row, col in cells]
    assert np.allclose(spec.cells_to_world(cells), [[c.x, c.y] for c in centres])


def test_new_occupancy_grid_is_unknown(grid):
    assert grid.unknown.all()
    assert np.allclose(grid.probability(), 0.5)


def test_occupancy_masks_follow_thresholds(grid):
    grid.log_odds[10, 20] = 2.0
    grid.log_odds[11, 20] = -2.0

    assert grid.occupied[10, 20] and not grid.free[10, 20]
    assert grid.free[11, 20] and not grid.occupied[11, 20]
    assert grid.unknown.sum() == grid.log_odds.size - 2


def test_occupancy_grid_from_config_uses_map_settings():
    config = load_config().map
    grid = OccupancyGrid.from_config(config)

    cells = round(config.size / config.resolution)
    assert grid.spec.shape == (cells, cells)
    assert grid.occupied_threshold == config.occupied_threshold


def test_coverage_grid_reports_cells_above_threshold(spec):
    coverage = CoverageGrid(spec)
    coverage.detection_probability[5, 5] = 0.95
    coverage.detection_probability[5, 6] = 0.5

    inspected = coverage.inspected(0.9)
    assert inspected[5, 5]
    assert inspected.sum() == 1
