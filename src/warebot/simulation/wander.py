import heapq
import math

import numpy as np

from warebot.geometry import distance
from warebot.grid import GridSpec
from warebot.simulation.layout import Layout
from warebot.types import Point

CELL = 0.2
STRAIGHT = 10
DIAGONAL = 14
NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

Cell = tuple[int, int]


class Wanderer:
    def __init__(
        self,
        rng: np.random.Generator,
        layout: Layout,
        clearance: float,
        speed: float,
        reach: float,
        patience: float = 3.0,
    ) -> None:
        self._rng = rng
        self._detours = rng.spawn(1)[0]
        self._speed = speed
        self._reach = reach
        self._patience = patience
        self._cells = _largest_region(_free_cells(layout, clearance))
        self._places = sorted(self._cells)
        self._cell = self._pick(rng)
        self._goal = self._cell
        self._position = self._cells[self._cell]
        self._route: list[Cell] = []
        self._waited = 0.0

    @property
    def position(self) -> Point:
        return self._position

    @property
    def destination(self) -> Point:
        return self._cells[self._goal]

    def step(self, dt: float, robot: Point) -> None:
        if not self._route:
            if self._cell == self._goal:
                self._goal = self._pick(self._rng)
            self._route = self._route_to(self._goal)
        if not self._route:
            return
        if self._blocked(self._cells[self._route[0]], robot):
            self._waited += dt
            if self._waited < self._patience:
                return
            self._route = [self._cell, *self._route_to(self._pick(self._detours))]
        self._waited = 0.0
        target = self._cells[self._route[0]]
        left = distance(self._position, target)
        travel = self._speed * dt
        if left <= travel:
            self._position = target
            self._cell = self._route.pop(0)
        else:
            self._position = Point(
                self._position.x + (target.x - self._position.x) * travel / left,
                self._position.y + (target.y - self._position.y) * travel / left,
            )

    def _blocked(self, target: Point, robot: Point) -> bool:
        if distance(self._position, robot) >= self._reach:
            return False
        here = self._position
        ahead = (target.x - here.x) * (robot.x - here.x) + (target.y - here.y) * (robot.y - here.y)
        return ahead > 0

    def _pick(self, rng: np.random.Generator) -> Cell:
        return self._places[rng.integers(len(self._places))]

    def _route_to(self, goal: Cell) -> list[Cell]:
        costs = {self._cell: 0}
        parents: dict[Cell, Cell] = {}
        queue = [(0, self._cell)]
        while queue:
            cost, cell = heapq.heappop(queue)
            for step, length in _steps(self._cells, cell):
                if cost + length < costs.get(step, math.inf):
                    costs[step] = cost + length
                    parents[step] = cell
                    heapq.heappush(queue, (cost + length, step))
        route = []
        while goal != self._cell:
            route.append(goal)
            goal = parents[goal]
        return route[::-1]


def _free_cells(layout: Layout, clearance: float) -> dict[Cell, Point]:
    bounds = layout.bounds
    spec = GridSpec(
        CELL,
        round((bounds.x_max - bounds.x_min) / CELL),
        round((bounds.y_max - bounds.y_min) / CELL),
        Point(bounds.x_min, bounds.y_min),
    )
    cells = {}
    for row in range(spec.height):
        for col in range(spec.width):
            centre = spec.cell_to_world(row, col)
            if layout.free(centre, clearance):
                cells[row, col] = centre
    return cells


def _steps(cells: dict[Cell, Point], cell: Cell) -> list[tuple[Cell, int]]:
    row, col = cell
    return [
        ((row + up, col + across), DIAGONAL if up and across else STRAIGHT)
        for up, across in NEIGHBOURS
        if (row + up, col + across) in cells
        and (row + up, col) in cells
        and (row, col + across) in cells
    ]


def _largest_region(cells: dict[Cell, Point]) -> dict[Cell, Point]:
    if not cells:
        raise ValueError("no free space in the layout")
    regions: list[set[Cell]] = []
    for start in cells:
        if any(start in region for region in regions):
            continue
        region = {start}
        pending = [start]
        while pending:
            for step, _ in _steps(cells, pending.pop()):
                if step not in region:
                    region.add(step)
                    pending.append(step)
        regions.append(region)
    largest = max(regions, key=len)
    return {cell: centre for cell, centre in cells.items() if cell in largest}
