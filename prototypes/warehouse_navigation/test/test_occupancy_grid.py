import math
from types import SimpleNamespace

import pytest

from warehouse_navigation.occupancy_grid import CellState, OccupancyGridMap
from warehouse_navigation.transforms import Pose2D, quaternion_from_yaw


def test_cell_classification_thresholds():
    values = [-1, 0, 25, 26, 50, 64, 65, 100]
    grid = OccupancyGridMap(values, width=8, height=1, resolution=1.0)
    states = [grid.cell_state(c, 0) for c in range(8)]
    unk, free, occ = CellState.UNKNOWN, CellState.FREE, CellState.OCCUPIED
    assert states == [unk, free, free, unk, unk, unk, occ, occ]


def test_row_major_layout():
    # index = row * width + col, so the 4th value (index 3) is col 0, row 1.
    grid = OccupancyGridMap([0, 0, 0, 100, 0, 0], width=3, height=2, resolution=1.0)
    assert grid.cell_state(0, 1) is CellState.OCCUPIED
    assert grid.cell_state(0, 0) is CellState.FREE


def test_world_to_grid_with_offset_origin():
    grid = OccupancyGridMap([0] * 100, 10, 10, 0.1, origin=Pose2D(-2.0, -3.0, 0.0))
    assert grid.world_to_grid(-2.0, -3.0) == (0, 0)
    assert grid.world_to_grid(-1.95, -2.85) == (0, 1)
    assert grid.world_to_grid(-1.01, -2.01) == (9, 9)
    assert not grid.world_in_bounds(-1.0, -2.0)        # exactly on the far edge
    # Just left of the origin must be column -1 (floor), not 0 (truncation).
    assert grid.world_to_grid(-2.01, -3.0) == (-1, 0)


def test_grid_to_world_returns_cell_centre():
    grid = OccupancyGridMap([0] * 100, 10, 10, 0.1, origin=Pose2D(1.0, 2.0, 0.0))
    assert grid.grid_to_world(0, 0) == pytest.approx((1.05, 2.05))
    assert grid.grid_to_world(3, 7) == pytest.approx((1.35, 2.75))


def test_rotated_origin():
    # Grid frame rotated +90 deg: the grid's +x axis points along world +y.
    grid = OccupancyGridMap([0] * 100, 10, 10, 0.1, origin=Pose2D(1.0, 2.0, math.pi / 2))
    # World point 0.15 m along world +y and 0.25 m along world -x from the origin
    # is 0.15 m along grid +x and 0.25 m along grid +y.
    assert grid.world_to_grid(1.0 - 0.25, 2.0 + 0.15) == (1, 2)
    x, y = grid.grid_to_world(1, 2)
    assert (x, y) == pytest.approx((1.0 - 0.25, 2.0 + 0.15))


@pytest.mark.parametrize('yaw', [0.0, 0.4, -2.0, math.pi])
def test_round_trip_any_origin(yaw):
    grid = OccupancyGridMap([0] * 400, 20, 20, 0.05, origin=Pose2D(-0.3, 0.7, yaw))
    for col, row in [(0, 0), (5, 11), (19, 19), (7, 0)]:
        assert grid.world_to_grid(*grid.grid_to_world(col, row)) == (col, row)


def test_from_msg_reads_ros_fields():
    q = quaternion_from_yaw(0.0)
    msg = SimpleNamespace(
        header=SimpleNamespace(frame_id='map'),
        info=SimpleNamespace(
            width=2, height=2, resolution=0.5,
            origin=SimpleNamespace(position=SimpleNamespace(x=-1.0, y=-1.0, z=0.0),
                                   orientation=SimpleNamespace(x=q[0], y=q[1], z=q[2], w=q[3]))),
        data=[0, 100, -1, 0])
    grid = OccupancyGridMap.from_msg(msg)
    assert grid.frame_id == 'map'
    assert grid.origin == Pose2D(-1.0, -1.0, 0.0)
    assert grid.cell_state(1, 0) is CellState.OCCUPIED
    assert grid.cell_state(0, 1) is CellState.UNKNOWN


def test_out_of_bounds_cell_state_is_none():
    grid = OccupancyGridMap([0] * 4, 2, 2, 1.0)
    assert grid.cell_state(2, 0) is None
    assert grid.cell_state(-1, 0) is None


@pytest.mark.parametrize('kwargs', [
    dict(data=[0] * 3, width=2, height=2, resolution=1.0),
    dict(data=[0] * 4, width=2, height=2, resolution=0.0),
    dict(data=[], width=0, height=0, resolution=1.0),
])
def test_invalid_grids_rejected(kwargs):
    with pytest.raises(ValueError):
        OccupancyGridMap(**kwargs)
