import numpy as np
import pytest

from warebot.config import load_config
from warebot.exploration.frontier import detect_frontiers, frontier_mask
from warebot.grid import GridSpec, OccupancyGrid
from warebot.types import Point

FREE = -2.0
OCCUPIED = 2.0
MIN_LENGTH = 0.2


@pytest.fixture
def grid() -> OccupancyGrid:
    spec = GridSpec.centered(size=4.0, resolution=0.05)
    return OccupancyGrid(spec, occupied_threshold=0.65, free_threshold=0.35)


def cell_centres(grid: OccupancyGrid, cells: np.ndarray) -> set[tuple[float, float]]:
    return {tuple(np.round(p, 9)) for p in grid.spec.cells_to_world(cells)}


def rounded(point: Point) -> tuple[float, float]:
    return round(point.x, 9), round(point.y, 9)


def test_unexplored_grid_has_no_frontiers(grid):
    assert detect_frontiers(grid, MIN_LENGTH) == []


def test_fully_explored_grid_has_no_frontiers(grid):
    grid.log_odds[:] = FREE

    assert detect_frontiers(grid, MIN_LENGTH) == []


def test_free_square_in_unknown_has_its_border_as_one_frontier(grid):
    grid.log_odds[30:50, 30:50] = FREE

    frontiers = detect_frontiers(grid, MIN_LENGTH)

    assert len(frontiers) == 1
    frontier = frontiers[0]
    assert frontier.size == 20 * 4 - 4
    rows, cols = frontier.cells.T
    assert np.all((rows == 30) | (rows == 49) | (cols == 30) | (cols == 49))
    assert (frontier.centroid.x, frontier.centroid.y) == pytest.approx((0.0, 0.0), abs=1e-9)


def test_target_lies_on_the_frontier_even_when_the_centroid_does_not(grid):
    grid.log_odds[30:50, 30:50] = FREE

    frontier = detect_frontiers(grid, MIN_LENGTH)[0]

    assert rounded(frontier.target) in cell_centres(grid, frontier.cells)
    row, col = grid.spec.world_to_cell(frontier.target.x, frontier.target.y)
    assert grid.free[row, col]


def test_free_area_enclosed_by_walls_has_no_frontiers(grid):
    grid.log_odds[29:51, 29:51] = OCCUPIED
    grid.log_odds[30:50, 30:50] = FREE

    assert detect_frontiers(grid, MIN_LENGTH) == []


def test_gap_in_wall_becomes_a_frontier(grid):
    grid.log_odds[29:51, 29:51] = OCCUPIED
    grid.log_odds[30:50, 30:50] = FREE
    grid.log_odds[50, 37:43] = 0.0

    frontiers = detect_frontiers(grid, MIN_LENGTH)

    assert len(frontiers) == 1
    assert sorted(map(tuple, frontiers[0].cells)) == [(49, col) for col in range(37, 43)]


def test_frontiers_shorter_than_the_minimum_length_are_dropped(grid):
    grid.log_odds[29:51, 29:51] = OCCUPIED
    grid.log_odds[30:50, 30:50] = FREE
    grid.log_odds[50, 40:42] = 0.0

    assert detect_frontiers(grid, MIN_LENGTH) == []
    assert len(detect_frontiers(grid, 0.1)) == 1


def test_diagonal_frontier_cells_form_one_cluster(grid):
    for i in range(10):
        grid.log_odds[10 + i, 10 + i] = FREE

    frontiers = detect_frontiers(grid, MIN_LENGTH)

    assert len(frontiers) == 1
    assert frontiers[0].size == 10


def test_unknown_cells_only_touching_diagonally_do_not_make_a_frontier(grid):
    grid.log_odds[:] = FREE
    grid.log_odds[39:42, 40] = OCCUPIED
    grid.log_odds[40, 39:42] = OCCUPIED
    grid.log_odds[40, 40] = 0.0

    assert grid.free[39, 39] and grid.unknown[40, 40]
    assert not frontier_mask(grid).any()


def test_grid_edge_is_not_a_frontier(grid):
    grid.log_odds[0:20, :] = FREE

    frontiers = detect_frontiers(grid, MIN_LENGTH)

    assert len(frontiers) == 1
    assert np.all(frontiers[0].cells[:, 0] == 19)
    assert frontiers[0].size == grid.spec.width


def test_separate_frontiers_are_returned_largest_first(grid):
    grid.log_odds[10:15, 10:15] = FREE
    grid.log_odds[50:70, 50:70] = FREE

    frontiers = detect_frontiers(grid, MIN_LENGTH)

    assert [frontier.size for frontier in frontiers] == [76, 16]


def test_detection_runs_on_a_grid_built_from_the_config():
    config = load_config()
    grid = OccupancyGrid.from_config(config.map)
    grid.log_odds[190:210, 190:210] = FREE

    frontiers = detect_frontiers(grid, config.exploration.min_frontier_length)

    assert len(frontiers) == 1


UNSURE = 0.3
CLEARANCE = 0.1


def test_unsure_cells_beside_a_wall_are_not_a_frontier(grid):
    grid.log_odds[:] = FREE
    grid.log_odds[40, :] = OCCUPIED
    grid.log_odds[39, 20:40] = UNSURE

    assert len(detect_frontiers(grid, MIN_LENGTH)) == 1
    assert detect_frontiers(grid, MIN_LENGTH, CLEARANCE) == []


def test_unsure_cells_two_cells_from_a_wall_are_not_a_frontier(grid):
    grid.log_odds[:] = FREE
    grid.log_odds[40, :] = OCCUPIED
    grid.log_odds[38, 20:40] = UNSURE

    assert detect_frontiers(grid, MIN_LENGTH, CLEARANCE) == []


def test_unsure_cells_away_from_walls_are_still_a_frontier(grid):
    grid.log_odds[:] = FREE
    grid.log_odds[40, :] = OCCUPIED
    grid.log_odds[30:33, 20:30] = UNSURE

    assert len(detect_frontiers(grid, MIN_LENGTH, CLEARANCE)) == 1


def test_unscanned_gap_in_a_wall_is_still_a_frontier(grid):
    grid.log_odds[29:51, 29:51] = OCCUPIED
    grid.log_odds[30:50, 30:50] = FREE
    grid.log_odds[50, 37:43] = 0.0

    frontiers = detect_frontiers(grid, MIN_LENGTH, CLEARANCE)

    assert len(frontiers) == 1
    assert sorted(map(tuple, frontiers[0].cells)) == [(49, col) for col in range(37, 43)]
