import csv

import pytest

from warebot.simulation.collisions import Collisions
from warebot.simulation.runlog import EVENT_COLUMNS, RUN_COLUMNS, RunLog
from warebot.types import Point

CLEAR = Collisions()
HERE = Point(2.0, 1.0)


def step(log: RunLog, time: float, position: Point = HERE, **changes) -> None:
    values = {
        "estimate": position,
        "seen": [],
        "carrying": False,
        "delivered": 0,
        "collisions": CLEAR,
    }
    log.update(time, position, **(values | changes))


def names(log: RunLog) -> list[str]:
    return [name for _, _, name in log.events]


def read(path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.reader(file))


def test_distance():
    log = RunLog()
    step(log, 0.0, Point(2.0, 1.0))
    step(log, 1.0, Point(5.0, 5.0))
    step(log, 2.0, Point(5.0, 6.0))

    assert log.distance == pytest.approx(6.0)
    assert log.time == 2.0
    assert log.events == []


def test_found_once():
    log = RunLog()
    step(log, 0.0, Point(0.0, 0.0), seen=[2])
    step(log, 1.0, Point(1.0, 0.0), seen=[2, 4])
    step(log, 2.0, Point(2.0, 0.0), seen=[4])

    assert log.events == [(0.0, 0.0, "found"), (1.0, 1.0, "found")]


def test_two_found_together():
    log = RunLog()
    step(log, 0.0, seen=[1, 3])

    assert names(log) == ["found", "found"]


def test_two_deliveries():
    log = RunLog()
    step(log, 0.0)
    step(log, 1.0, carrying=True)
    step(log, 2.0, carrying=True)
    step(log, 3.0, delivered=1)
    step(log, 4.0, delivered=1)
    step(log, 5.0, carrying=True, delivered=1)
    step(log, 6.0, delivered=2)
    step(log, 7.0, delivered=2)

    assert [(time, name) for time, _, name in log.events] == [
        (1.0, "picked_up"),
        (3.0, "delivered"),
        (5.0, "picked_up"),
        (6.0, "delivered"),
    ]


def test_collisions():
    log = RunLog()
    step(log, 0.0, collisions=Collisions(1, 0))
    step(log, 1.0, collisions=Collisions(1, 2))
    step(log, 2.0, collisions=Collisions(1, 2))

    assert names(log) == ["collision_static", "collision_moving", "collision_moving"]


def test_save(tmp_path):
    log = RunLog()
    step(log, 0.0, Point(0.0, 0.0), estimate=Point(0.0, 0.3))
    step(log, 1.5, Point(0.0, 2.0), estimate=Point(0.4, 2.0), seen=[3], carrying=True)
    step(log, 4.0, Point(0.0, 0.0), delivered=1, collisions=Collisions(0, 1))

    folder = tmp_path / "trials" / "run"
    log.save(folder, "lidar_frontier", "slam", 7, "done", 5)
    log.save(folder, "lidar_frontier", "slam", 7, "done", 5)

    assert read(folder / "events.csv") == [
        EVENT_COLUMNS,
        ["1.500", "2.000", "found"],
        ["1.500", "2.000", "picked_up"],
        ["4.000", "4.000", "delivered"],
        ["4.000", "4.000", "collision_moving"],
    ]
    assert read(folder / "run.csv") == [
        RUN_COLUMNS,
        ["lidar_frontier", "slam", "7", "done", "5", "1", "1", "4.000", "4.000", "0", "1", "0.289"],
    ]
    assert sorted(path.name for path in folder.iterdir()) == ["events.csv", "run.csv"]
    assert (folder / "run.csv").read_bytes().count(b"\r\n") == 2
