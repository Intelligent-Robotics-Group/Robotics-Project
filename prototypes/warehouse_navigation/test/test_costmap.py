import math

import numpy as np
import pytest

from nav_test_utils import GridBuilder
from warehouse_navigation.costmap import Costmap, _shifted, obstacle_distance


def test_shifted_moves_values_and_pads_with_false():
    m = np.zeros((3, 3), dtype=bool)
    m[1, 1] = True
    assert _shifted(m, 1, 0)[0, 1]       # out[r, c] = m[r + 1, c]
    assert _shifted(m, 0, -1)[1, 2]
    assert not _shifted(m, 5, 0).any()


def test_obstacle_distance_single_cell():
    occ = np.zeros((11, 11), dtype=bool)
    occ[5, 5] = True
    d = obstacle_distance(occ, 0.1, 0.35)
    assert d[5, 5] == 0.0
    assert d[5, 6] == pytest.approx(0.1)
    assert d[6, 6] == pytest.approx(math.sqrt(2) * 0.1)
    assert d[5, 8] == pytest.approx(0.3)
    assert math.isinf(d[5, 9])            # 0.4 m away, beyond max_distance


def test_inflation_matches_robot_radius_plus_margin():
    b = GridBuilder(2.0, 2.0, resolution=0.05).cell(20, 20)
    cm = Costmap(b.build(), robot_radius=0.10, safety_margin=0.05, cost_radius=0.3)
    assert cm.inflation_radius == pytest.approx(0.15)
    # Cells 3 cells (0.15 m) away are inflated, 4 cells (0.20 m) away are not.
    assert cm.is_blocked(23, 20) and cm.is_blocked(20, 17)
    assert not cm.is_blocked(24, 20)
    # Diagonal: 2 cells each way = 0.141 m (inflated), 3 each way = 0.212 m (free).
    assert cm.is_blocked(22, 22) and not cm.is_blocked(23, 23)


def test_soft_penalty_falls_off_with_distance():
    b = GridBuilder(3.0, 1.0, resolution=0.05).cell(0, 10)
    cm = Costmap(b.build(), robot_radius=0.10, safety_margin=0.05,
                 cost_radius=0.45, cost_weight=3.0)
    row = cm.penalty[10]
    assert row[3] == 0.0                         # inside the inflation: blocked, not penalised
    assert row[4] > row[6] > row[8] > 0.0         # decreasing away from the obstacle
    assert row[4] <= 3.0
    assert row[9] == 0.0 and row[20] == 0.0       # at/after cost_radius


def test_unknown_cells_blocked_unless_allowed():
    b = GridBuilder(1.0, 1.0, resolution=0.1).rect(0.0, 0.0, 0.3, 1.0, value=-1)
    strict = Costmap(b.build(), robot_radius=0.0, safety_margin=0.0)
    lenient = Costmap(b.build(), robot_radius=0.0, safety_margin=0.0, allow_unknown=True,
                      unknown_penalty=2.0)
    assert strict.is_blocked(1, 5) and not strict.is_blocked(6, 5)
    assert not lenient.is_blocked(1, 5)
    assert lenient.penalty[5, 1] == pytest.approx(2.0)


def test_unknown_is_not_inflated():
    b = GridBuilder(1.0, 1.0, resolution=0.1).cell(5, 5, value=-1)
    cm = Costmap(b.build(), robot_radius=0.2, safety_margin=0.0, allow_unknown=True)
    assert not cm.inflated.any()


def test_off_map_is_blocked():
    cm = Costmap(GridBuilder(1.0, 1.0).build())
    assert cm.is_blocked(-1, 0) and cm.is_point_blocked(5.0, 5.0)


def test_first_blocked_on_segment():
    b = GridBuilder(2.0, 1.0, resolution=0.05).rect(0.95, 0.0, 1.05, 1.0)
    cm = Costmap(b.build(), robot_radius=0.0, safety_margin=0.0)
    blocked, where = cm.first_blocked_on_segment(0.2, 0.5, 1.8, 0.5)
    assert blocked and where == pytest.approx(0.75, abs=0.03)
    assert cm.first_blocked_on_segment(0.2, 0.5, 0.8, 0.5) == (False, pytest.approx(0.6))


def test_visualisation_encoding():
    b = GridBuilder(2.0, 2.0, resolution=0.05).cell(20, 20).cell(0, 0, value=-1)
    out = Costmap(b.build(), robot_radius=0.1, safety_margin=0.0).to_occupancy_values()
    assert out[20, 20] == 100
    assert out[20, 21] == 99
    assert out[0, 0] == -1
    assert out.dtype == np.int8
    assert 0 < out[20, 24] < 99
