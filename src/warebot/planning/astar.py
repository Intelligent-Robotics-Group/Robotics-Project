import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

from warebot.planning.costmap import Costmap
from warebot.planning.occupancy_grid import CellState

SQRT2 = math.sqrt(2.0)
Cell = tuple[int, int]
Point = tuple[float, float]


class PlanStatus(Enum):
    SUCCESS = "SUCCESS"
    INVALID_GOAL = "INVALID_GOAL"
    START_OUTSIDE_MAP = "START_OUTSIDE_MAP"
    GOAL_OUTSIDE_MAP = "GOAL_OUTSIDE_MAP"
    START_OCCUPIED = "START_OCCUPIED"
    GOAL_OCCUPIED = "GOAL_OCCUPIED"
    GOAL_UNKNOWN = "GOAL_UNKNOWN"
    NO_VALID_PATH = "NO_VALID_PATH"


@dataclass
class PlanResult:
    status: PlanStatus
    path: list[Point] = field(default_factory=list)  # world waypoints, start first
    cells: list[Cell] = field(default_factory=list)  # every grid cell A* walked through
    cost: float = math.inf
    expansions: int = 0
    goal: Point | None = None  # the goal actually planned to (may be adjusted)
    goal_adjusted: bool = False
    start_adjusted: bool = False
    message: str = ""

    @property
    def success(self) -> bool:
        return self.status is PlanStatus.SUCCESS

    @property
    def length(self) -> float:
        """Geometric length of the waypoint path, in metres."""
        return sum(
            math.hypot(b[0] - a[0], b[1] - a[1])
            for a, b in zip(self.path, self.path[1:], strict=False)
        )


class AStarPlanner:
    def __init__(
        self,
        allow_diagonal: bool = True,
        goal_search_radius: float = 0.5,
        start_escape_radius: float = 0.3,
        max_expansions: int = 2_000_000,
        goal_tie_tolerance: float = 0.10,
    ):
        self.allow_diagonal = allow_diagonal
        self.goal_search_radius = goal_search_radius
        self.goal_tie_tolerance = goal_tie_tolerance
        self.start_escape_radius = start_escape_radius
        self.max_expansions = max_expansions
        straight = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0)]
        diagonal = [(1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2)]
        self._moves = straight + (diagonal if allow_diagonal else [])

    def plan(self, costmap: Costmap, start: Point, goal: Point) -> PlanResult:
        """Plan a collision-free path from world point ``start`` to ``goal``."""
        if not all(math.isfinite(v) for v in (*start, *goal)):
            return PlanResult(PlanStatus.INVALID_GOAL, message="start and goal must be finite")
        grid = costmap.grid
        start_cell = grid.world_to_grid(*start)
        goal_cell = grid.world_to_grid(*goal)

        if not grid.in_bounds(*start_cell):
            return PlanResult(
                PlanStatus.START_OUTSIDE_MAP, message=f"start {_fmt(start)} is outside the map"
            )
        if not grid.in_bounds(*goal_cell):
            return PlanResult(
                PlanStatus.GOAL_OUTSIDE_MAP, message=f"goal {_fmt(goal)} is outside the map"
            )

        start_adjusted = False
        if not costmap.footprint_is_safe(*start):
            return PlanResult(
                PlanStatus.START_OCCUPIED, message=f"start {_fmt(start)} has an unsafe footprint"
            )
        if costmap.is_blocked(*start_cell):
            escape = self._nearest_free(
                costmap,
                start_cell,
                self.start_escape_radius,
                through_occupied=False,
                safe_from=start,
            )
            if escape is None:
                return PlanResult(
                    PlanStatus.START_OCCUPIED,
                    message=(
                        f"start {_fmt(start)} is inside the inflated zone and no free "
                        f"cell is within {self.start_escape_radius:.2f} m"
                    ),
                )
            start_cell, start_adjusted = escape, True

        goal_adjusted = False
        if costmap.is_blocked(*goal_cell) or not costmap.footprint_is_safe(*goal):
            original_state = grid.cell_state(*goal_cell)
            moved = self._nearest_free(
                costmap,
                goal_cell,
                self.goal_search_radius,
                through_occupied=True,
                prefer_near=start_cell,
            )
            if moved is None:
                status = (
                    PlanStatus.GOAL_UNKNOWN
                    if original_state is CellState.UNKNOWN
                    else PlanStatus.GOAL_OCCUPIED
                )
                return PlanResult(
                    status,
                    message=(
                        f"goal {_fmt(goal)} is {original_state.name.lower()} or too close "
                        f"to an obstacle, and no free cell is within "
                        f"{self.goal_search_radius:.2f} m"
                    ),
                )
            goal_cell, goal_adjusted = moved, True

        cells, cost, expansions, limit_hit = self._search(costmap, start_cell, goal_cell)
        if cells is None:
            why = (
                "search limit reached"
                if limit_hit
                else "goal is not connected to the start through free space"
            )
            return PlanResult(
                PlanStatus.NO_VALID_PATH,
                expansions=expansions,
                message=f"no path from {_fmt(start)} to {_fmt(goal)}: {why}",
            )

        planned_goal = grid.grid_to_world(*goal_cell) if goal_adjusted else tuple(goal)
        path = self._to_waypoints(costmap, cells, start, planned_goal, start_adjusted)
        if any(not costmap.segment_is_safe(a, b) for a, b in zip(path, path[1:], strict=False)):
            # Exact endpoints can invalidate a pruned cell-centre route. Keep
            # centres as explicit entry/exit points before rejecting the route.
            path = [tuple(start)] + [grid.grid_to_world(*cell) for cell in cells] + [planned_goal]
            if any(not costmap.segment_is_safe(a, b) for a, b in zip(path, path[1:], strict=False)):
                return PlanResult(
                    PlanStatus.NO_VALID_PATH, message="no footprint-safe waypoint connection"
                )
        msg = ""
        if goal_adjusted:
            msg = (
                f"goal moved {math.dist(goal, planned_goal):.2f} m to the nearest free "
                f"cell {_fmt(planned_goal)}"
            )
        return PlanResult(
            PlanStatus.SUCCESS,
            path=path,
            cells=cells,
            cost=cost,
            expansions=expansions,
            goal=planned_goal,
            goal_adjusted=goal_adjusted,
            start_adjusted=start_adjusted,
            message=msg,
        )

    def _heuristic(self, dx: int, dy: int) -> float:
        dx, dy = abs(dx), abs(dy)
        if self.allow_diagonal:
            return (dx + dy) + (SQRT2 - 2.0) * min(dx, dy)
        return float(dx + dy)

    def _search(self, costmap: Costmap, start: Cell, goal: Cell):

        width, height = costmap.grid.width, costmap.grid.height
        res = costmap.resolution
        blocked = costmap.blocked_flat
        penalty = costmap.penalty_flat
        gc, gr = goal

        start_idx = start[1] * width + start[0]
        goal_idx = gr * width + gc
        g: dict[int, float] = {start_idx: 0.0}
        parent: dict[int, int] = {}
        closed = bytearray(width * height)
        h0 = self._heuristic(gc - start[0], gr - start[1]) * res
        # Entries are (f, h, tie-breaker, col, row). Comparing on h second makes the
        # search prefer cells nearer the goal when f ties, so it expands fewer cells.
        open_heap = [(h0, h0, 0, start[0], start[1])]
        counter = 1
        expansions = 0

        while open_heap:
            _, _, _, c, r = heapq.heappop(open_heap)
            idx = r * width + c
            if closed[idx]:
                continue  # stale duplicate: we already found a cheaper route here
            if idx == goal_idx:
                return self._reconstruct(parent, idx, width), g[idx], expansions, False
            closed[idx] = 1
            expansions += 1
            if expansions > self.max_expansions:
                return None, math.inf, expansions, True
            g_here = g[idx]

            for dc, dr, step in self._moves:
                nc, nr = c + dc, r + dr
                if not (0 <= nc < width and 0 <= nr < height):
                    continue
                nidx = nr * width + nc
                if blocked[nidx] or closed[nidx]:
                    continue
                if dc and dr and (blocked[r * width + nc] or blocked[nr * width + c]):
                    continue  # diagonal would cut the corner of a blocked cell
                g_new = g_here + step * res * (1.0 + penalty[nidx])
                if g_new < g.get(nidx, math.inf):
                    g[nidx] = g_new
                    parent[nidx] = idx
                    h = self._heuristic(gc - nc, gr - nr) * res
                    heapq.heappush(open_heap, (g_new + h, h, counter, nc, nr))
                    counter += 1
        return None, math.inf, expansions, False

    @staticmethod
    def _reconstruct(parent: dict[int, int], idx: int, width: int) -> list[Cell]:
        cells = [(idx % width, idx // width)]
        while idx in parent:
            idx = parent[idx]
            cells.append((idx % width, idx // width))
        cells.reverse()
        return cells

    def _nearest_free(
        self,
        costmap: Costmap,
        cell: Cell,
        radius: float,
        through_occupied: bool,
        prefer_near: Cell | None = None,
        safe_from=None,
    ) -> Cell | None:

        grid = costmap.grid
        max_cells = radius / grid.resolution
        c0, r0 = cell
        candidates = []
        seen = {cell}
        queue = deque([cell])
        while queue:
            c, r = queue.popleft()
            point = grid.grid_to_world(c, r)
            if (
                not costmap.is_blocked(c, r)
                and costmap.footprint_is_safe(*point)
                and (safe_from is None or costmap.segment_is_safe(safe_from, point))
            ):
                candidates.append((math.hypot(c - c0, r - r0), (c, r)))
            for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (c + dc, r + dr)
                if n in seen or not grid.in_bounds(*n):
                    continue
                if math.hypot(n[0] - c0, n[1] - r0) > max_cells:
                    continue
                if not through_occupied and (
                    grid.occupied[n[1], n[0]]
                    or (not costmap.allow_unknown and grid.unknown[n[1], n[0]])
                ):
                    continue
                seen.add(n)
                queue.append(n)
        if not candidates:
            return None
        if prefer_near is not None:
            targets = {candidate for _, candidate in candidates}
            reachable = set()
            seen_free = {prefer_near}
            frontier = deque([prefer_near])
            while frontier and targets - reachable:
                c, r = frontier.popleft()
                if (c, r) in targets:
                    reachable.add((c, r))
                for dc, dr, _ in self._moves:
                    nc, nr = c + dc, r + dr
                    if (nc, nr) in seen_free or costmap.is_blocked(nc, nr):
                        continue
                    if (
                        dc
                        and dr
                        and (costmap.is_blocked(c + dc, r) or costmap.is_blocked(c, r + dr))
                    ):
                        continue
                    seen_free.add((nc, nr))
                    frontier.append((nc, nr))
            candidates = [(d, cell) for d, cell in candidates if cell in reachable]
            if not candidates:
                return None
        best_d = min(d for d, _ in candidates)
        if prefer_near is None:
            return min(candidates)[1]
        tie = self.goal_tie_tolerance / grid.resolution
        near_enough = [c for d, c in candidates if d <= best_d + tie]
        pc, pr = prefer_near
        return min(near_enough, key=lambda c: (math.hypot(c[0] - pc, c[1] - pr), c))

    @staticmethod
    def _to_waypoints(
        costmap: Costmap, cells: list[Cell], start: Point, goal: Point, start_adjusted: bool = False
    ) -> list[Point]:

        grid = costmap.grid
        if len(cells) == 1:
            if start_adjusted:
                return [tuple(start), grid.grid_to_world(*cells[0]), tuple(goal)]
            return [tuple(start), tuple(goal)]
        keep = [cells[0]]
        for prev, here, nxt in zip(cells, cells[1:], cells[2:], strict=False):
            if (here[0] - prev[0], here[1] - prev[1]) != (nxt[0] - here[0], nxt[1] - here[1]):
                keep.append(here)
        keep.append(cells[-1])
        points = [grid.grid_to_world(c, r) for c, r in keep]
        points[-1] = tuple(goal)
        if start_adjusted:
            points.insert(0, tuple(start))
        else:
            points[0] = tuple(start)
        return points


def _fmt(p) -> str:
    return f"({p[0]:.2f}, {p[1]:.2f})"
