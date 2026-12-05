import csv
import math
from collections.abc import Iterable
from pathlib import Path

from warebot.geometry import distance
from warebot.simulation.collisions import Collisions
from warebot.types import Point

EVENT_COLUMNS = ["time_s", "distance_m", "event"]
RUN_COLUMNS = [
    "strategy",
    "localization",
    "seed",
    "state",
    "cargo",
    "found",
    "delivered",
    "time_s",
    "distance_m",
    "collisions_static",
    "collisions_moving",
    "position_rmse_m",
]


class RunLog:
    def __init__(self) -> None:
        self.events: list[tuple[float, float, str]] = []
        self.time = 0.0
        self.distance = 0.0
        self._position: Point | None = None
        self._found: set[int] = set()
        self._carrying = False
        self._delivered = 0
        self._collisions = Collisions()
        self._squared_error = 0.0
        self._steps = 0

    def update(
        self,
        time: float,
        position: Point,
        estimate: Point,
        seen: Iterable[int],
        carrying: bool,
        delivered: int,
        collisions: Collisions,
    ) -> None:
        if self._position is not None:
            self.distance += distance(self._position, position)
        self._position = position
        self.time = time
        self._squared_error += distance(position, estimate) ** 2
        self._steps += 1
        new = set(seen) - self._found
        self._found |= new
        self._add("found", len(new))
        if carrying and not self._carrying:
            self._add("picked_up", 1)
        self._add("delivered", delivered - self._delivered)
        self._add("collision_static", collisions.static - self._collisions.static)
        self._add("collision_moving", collisions.moving - self._collisions.moving)
        self._carrying = carrying
        self._delivered = delivered
        self._collisions = collisions

    def save(
        self, directory: Path, strategy: str, localization: str, seed: int, state: str, cargo: int
    ) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        events = [
            [f"{time:z.3f}", f"{travelled:z.3f}", name] for time, travelled, name in self.events
        ]
        _write(directory / "events.csv", EVENT_COLUMNS, events)
        rmse = math.sqrt(self._squared_error / self._steps)
        run = [
            strategy,
            localization,
            seed,
            state,
            cargo,
            len(self._found),
            self._delivered,
            f"{self.time:z.3f}",
            f"{self.distance:z.3f}",
            self._collisions.static,
            self._collisions.moving,
            f"{rmse:z.3f}",
        ]
        _write(directory / "run.csv", RUN_COLUMNS, [run])

    def _add(self, name: str, count: int) -> None:
        for _ in range(count):
            self.events.append((self.time, self.distance, name))


def _write(path: Path, columns: list[str], rows: list[list]) -> None:
    partial = path.with_name(path.name + ".part")
    with partial.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)
    partial.replace(path)
