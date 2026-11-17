"""Level 1: A* on synthetic occupancy grids."""

import math

import pytest

from nav_test_utils import GridBuilder, corridor_with_wall
from warehouse_navigation.astar import AStarPlanner, PlanStatus
from warehouse_navigation.costmap import Costmap
from warehouse_navigation.transforms import Pose2D

RES = 0.05


def assert_path_is_safe(costmap, result):
    """Every A* cell is unblocked and every waypoint segment avoids blocked cells."""
    assert result.success, result.message
    for a, b in zip(result.path, result.path[1:]):
        assert costmap.segment_is_safe(a, b), "unsafe swept footprint"
    start_skip = 1 if result.start_adjusted else 0
    for col, row in result.cells:
        assert not costmap.is_blocked(col, row), f'cell {(col, row)} is blocked'
    for a, b in list(zip(result.path, result.path[1:]))[start_skip:]:
        blocked, _ = costmap.first_blocked_on_segment(a[0], a[1], b[0], b[1])
        assert not blocked, f'segment {a} -> {b} crosses a blocked cell'


def assert_moves_are_neighbours(cells, diagonal=True):
    for (c0, r0), (c1, r1) in zip(cells, cells[1:]):
        dc, dr = abs(c1 - c0), abs(r1 - r0)
        assert max(dc, dr) == 1, 'cells must be adjacent'
        if not diagonal:
            assert dc + dr == 1, '4-connected path made a diagonal move'


# ----------------------------------------------------------------- basic cases
def test_empty_grid_straight_line():
    cm = Costmap(GridBuilder(3.0, 3.0).build())
    r = AStarPlanner().plan(cm, (0.5, 0.5), (2.5, 0.5))
    assert_path_is_safe(cm, r)
    assert r.path[0] == (0.5, 0.5) and r.path[-1] == (2.5, 0.5)
    assert r.length == pytest.approx(2.0, abs=1e-9)
    assert len(r.path) == 2            # collinear cells pruned


def test_empty_grid_cost_is_octile_distance():
    cm = Costmap(GridBuilder(3.0, 3.0).build())
    r = AStarPlanner().plan(cm, (0.125, 0.125), (1.125, 0.625))   # 20 × 10 cells apart
    expected = ((20 + 10) + (math.sqrt(2) - 2) * 10) * RES
    assert r.cost == pytest.approx(expected)
    assert_moves_are_neighbours(r.cells)


def test_four_connected_uses_manhattan_moves():
    cm = Costmap(GridBuilder(3.0, 3.0).build())
    r = AStarPlanner(allow_diagonal=False).plan(cm, (0.125, 0.125), (1.125, 0.625))
    assert r.success
    assert r.cost == pytest.approx((20 + 10) * RES)
    assert_moves_are_neighbours(r.cells, diagonal=False)


def test_start_equals_goal_cell():
    cm = Costmap(GridBuilder(1.0, 1.0).build())
    r = AStarPlanner().plan(cm, (0.51, 0.51), (0.52, 0.53))
    assert r.success and r.path == [(0.51, 0.51), (0.52, 0.53)]


# ----------------------------------------------------------------- obstacles
def test_routes_around_a_wall():
    grid = corridor_with_wall()
    cm = Costmap(grid)
    r = AStarPlanner().plan(cm, (1.0, 0.5), (3.0, 0.5))
    assert_path_is_safe(cm, r)
    assert r.length > 2.0 + 2 * 1.5     # had to go up through the gap and back down
    assert max(y for _, y in r.path) > 2.2


def test_path_keeps_clearance_from_obstacles():
    grid = corridor_with_wall()
    cm = Costmap(grid, robot_radius=0.105, safety_margin=0.07)
    r = AStarPlanner().plan(cm, (1.0, 0.5), (3.0, 0.5))
    for col, row in r.cells:
        assert cm.distance[row, col] > 0.175 - 1e-9


def test_soft_cost_pulls_path_to_aisle_centre():
    # 1.2 m wide aisle along x. Start and goal are 0.3 m from the bottom wall.
    b = GridBuilder(4.0, 1.4, border=True)
    grid = b.build()
    hug = AStarPlanner().plan(Costmap(grid, cost_weight=0.0), (0.4, 0.35), (3.6, 0.35))
    centred = AStarPlanner().plan(Costmap(grid, cost_weight=3.0, cost_radius=0.6),
                                  (0.4, 0.35), (3.6, 0.35))
    mid_y = lambda r: sum(grid.grid_to_world(c, rr)[1] for c, rr in r.cells) / len(r.cells)
    assert mid_y(centred) > mid_y(hug) + 0.05


def test_no_diagonal_corner_cutting():
    # Two obstacle cells touching only at a corner. No inflation, so the
    # corner rule is the only thing stopping the diagonal squeeze.
    b = GridBuilder(1.0, 1.0, resolution=0.1).cell(5, 4).cell(4, 5)
    cm = Costmap(b.build(), robot_radius=0.0, safety_margin=0.0, cost_weight=0.0)
    r = AStarPlanner().plan(cm, (0.45, 0.45), (0.55, 0.55))      # cells (4,4) -> (5,5)
    assert r.success
    assert ((4, 4), (5, 5)) not in list(zip(r.cells, r.cells[1:]))
    assert len(r.cells) > 2


# --------------------------------------------------------------- unreachable
def test_unreachable_goal_in_closed_room():
    b = GridBuilder(3.0, 3.0, border=True).rect(1.8, 1.8, 2.8, 1.9).rect(1.8, 1.8, 1.9, 2.8)
    cm = Costmap(b.build())
    r = AStarPlanner().plan(cm, (0.5, 0.5), (2.4, 2.4))
    assert r.status is PlanStatus.NO_VALID_PATH
    assert r.path == [] and 'not connected' in r.message


def test_start_outside_map():
    cm = Costmap(GridBuilder(1.0, 1.0).build())
    assert AStarPlanner().plan(cm, (-0.5, 0.5), (0.5, 0.5)).status is PlanStatus.START_OUTSIDE_MAP


def test_goal_outside_map():
    cm = Costmap(GridBuilder(1.0, 1.0).build())
    assert AStarPlanner().plan(cm, (0.5, 0.5), (1.5, 0.5)).status is PlanStatus.GOAL_OUTSIDE_MAP


# --------------------------------------------------- start / goal in obstacle
def test_start_on_occupied_cell_fails():
    b = GridBuilder(2.0, 2.0).rect(0.4, 0.4, 0.6, 0.6)
    r = AStarPlanner().plan(Costmap(b.build()), (0.5, 0.5), (1.5, 1.5))
    assert r.status is PlanStatus.START_OCCUPIED


def test_start_inside_inflation_escapes():
    b = GridBuilder(2.0, 2.0).rect(0.0, 0.0, 0.3, 2.0)       # wall along the left edge
    cm = Costmap(b.build())
    start = (0.43, 1.0)                                      # safe body, inside soft margin
    assert cm.is_point_blocked(*start)
    r = AStarPlanner().plan(cm, start, (1.5, 1.0))
    assert_path_is_safe(cm, r)
    assert r.start_adjusted and r.path[0] == start


def test_start_deep_in_inflation_beyond_escape_radius_fails():
    b = GridBuilder(2.0, 2.0).rect(0.0, 0.0, 0.3, 2.0)
    r = AStarPlanner(start_escape_radius=0.02).plan(Costmap(b.build()), (0.4, 1.0), (1.5, 1.0))
    assert r.status is PlanStatus.START_OCCUPIED


def test_goal_on_small_box_is_moved_to_nearest_free_cell():
    b = GridBuilder(3.0, 3.0).rect(1.4, 1.4, 1.6, 1.6)       # 0.2 m box
    cm = Costmap(b.build())
    r = AStarPlanner(goal_search_radius=0.5).plan(cm, (0.5, 1.5), (1.5, 1.5))
    assert_path_is_safe(cm, r)
    assert r.goal_adjusted
    gx, gy = r.goal
    assert not cm.is_point_blocked(gx, gy)
    assert gx < 1.5                                   # approached from the start side
    assert math.dist(r.goal, (1.5, 1.5)) <= 0.5


def test_goal_inside_large_obstacle_fails():
    b = GridBuilder(3.0, 3.0).rect(1.0, 1.0, 2.0, 2.0)
    r = AStarPlanner(goal_search_radius=0.3).plan(Costmap(b.build()), (0.3, 0.3), (1.5, 1.5))
    assert r.status is PlanStatus.GOAL_OCCUPIED


# ------------------------------------------------------------------- unknown
def test_goal_in_unexplored_space_fails():
    b = GridBuilder(3.0, 3.0).rect(1.5, 0.0, 3.0, 3.0, value=-1)
    r = AStarPlanner(goal_search_radius=0.3).plan(Costmap(b.build()), (0.5, 1.5), (2.5, 1.5))
    assert r.status is PlanStatus.GOAL_UNKNOWN


def test_frontier_goal_just_inside_unknown_is_pulled_back():
    b = GridBuilder(3.0, 3.0).rect(1.5, 0.0, 3.0, 3.0, value=-1)
    cm = Costmap(b.build())
    r = AStarPlanner(goal_search_radius=0.3).plan(cm, (0.5, 1.5), (1.6, 1.5))
    assert r.success and r.goal_adjusted and r.goal[0] < 1.5


def test_unknown_shortcut_avoided_unless_allowed():
    # Wall across the middle with two gaps: a short one through unknown cells and
    # a long one through free cells.
    b = GridBuilder(4.0, 3.0, border=True)
    b.rect(0.0, 1.45, 4.0, 1.55)                  # wall across the room
    b.rect(1.6, 1.45, 2.4, 1.55, value=-1)        # gap in the middle, unknown
    b.rect(3.2, 1.45, 3.95, 1.55, value=0)        # gap at the right, free
    grid = b.build()
    strict = AStarPlanner().plan(Costmap(grid), (2.0, 0.5), (2.0, 2.5))
    lenient = AStarPlanner().plan(Costmap(grid, allow_unknown=True), (2.0, 0.5), (2.0, 2.5))
    assert strict.success and lenient.success
    assert max(x for x, _ in strict.path) > 3.0   # went round through the free gap
    assert lenient.length < strict.length         # cut through unknown when allowed


# ----------------------------------------------------------- narrow passages
@pytest.mark.parametrize('gap,passable', [(0.45, True), (0.25, False)])
def test_narrow_passage(gap, passable):
    # Wall across a 3 m room with one gap of the given width.
    b = GridBuilder(3.0, 3.0, border=True)
    lo, hi = 1.5 - gap / 2, 1.5 + gap / 2
    b.rect(0.0, 1.45, lo, 1.55).rect(hi, 1.45, 3.0, 1.55)
    cm = Costmap(b.build(), robot_radius=0.105, safety_margin=0.07)
    r = AStarPlanner().plan(cm, (1.5, 0.5), (1.5, 2.5))
    if passable:
        assert_path_is_safe(cm, r)
    else:
        assert r.status is PlanStatus.NO_VALID_PATH


# --------------------------------------------------------- map geometry
def test_rotated_and_offset_map():
    b = GridBuilder(3.0, 3.0, border=True).rect(1.45, 0.0, 1.55, 2.0)
    grid = b.build(origin=Pose2D(-1.0, 2.0, math.pi / 2))
    cm = Costmap(grid)
    start = grid.grid_to_world(10, 10)
    goal = grid.grid_to_world(50, 10)
    r = AStarPlanner().plan(cm, start, goal)
    assert_path_is_safe(cm, r)
    assert r.path[0] == pytest.approx(start) and r.path[-1] == pytest.approx(goal)
    # Grid +x is world +y here, so the goal is "above" the start in the world.
    assert goal[1] > start[1]


def test_waypoints_are_turning_points_only():
    r = AStarPlanner().plan(Costmap(corridor_with_wall()), (1.0, 0.5), (3.0, 0.5))
    for a, b, c in zip(r.path, r.path[1:], r.path[2:]):
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        assert abs(cross) > 1e-9 or a == r.path[0]
