import math

import numpy as np
import pytest

from warebot.geometry import distance
from warebot.simulation.layout import Layout, Rect
from warebot.simulation.wander import Wanderer
from warebot.types import Point

FAR = Point(100.0, 100.0)
STEP = 0.1
CLEARANCE = 0.4
REACH = 0.4
BOUNDS = Rect.centered(0.0, 0.0, 6.0, 4.0)


@pytest.fixture
def layout() -> Layout:
    return Layout(BOUNDS, (Rect.centered(0.05, 0.05, 2.0, 0.4),))


def wanderer(layout: Layout, seed: int = 0, patience: float = 3.0) -> Wanderer:
    rng = np.random.default_rng(seed)
    return Wanderer(rng, layout, CLEARANCE, speed=0.2, reach=REACH, patience=patience)


def advance(mover: Wanderer, robot: Point = FAR, steps: int = 1) -> Point:
    for _ in range(steps):
        mover.step(STEP, robot)
    return mover.position


def ahead_of(mover: Wanderer, angle: float = 0.0, length: float = 0.2) -> Point:
    before = advance(mover)
    here = advance(mover)
    heading = math.atan2(here.y - before.y, here.x - before.x) + angle
    return Point(here.x + length * math.cos(heading), here.y + length * math.sin(heading))


def itinerary(mover: Wanderer, stops: int) -> list[Point]:
    seen = [mover.destination]
    while len(seen) < stops:
        advance(mover)
        if mover.destination != seen[-1]:
            seen.append(mover.destination)
    return seen


def test_stays_in_free_space(layout):
    mover = wanderer(layout)

    assert all(layout.free(advance(mover), CLEARANCE - 1e-9) for _ in range(5000))


def test_speed(layout):
    mover = wanderer(layout)

    assert distance(advance(mover), advance(mover)) == pytest.approx(0.02)


def test_follows_seed(layout):
    def route(seed: int) -> list[Point]:
        mover = wanderer(layout, seed)
        return [advance(mover) for _ in range(500)]

    assert route(1) == route(1)
    assert route(1) != route(2)


def test_reaches_destination(layout):
    mover = wanderer(layout)
    advance(mover)
    goal = mover.destination
    while mover.destination == goal:
        last = mover.position
        advance(mover)

    assert last == goal


def test_takes_shortest_routes():
    mover = wanderer(Layout(BOUNDS))
    for _ in range(30):
        start = mover.position
        length = distance(start, advance(mover))
        goal = mover.destination
        short, long = sorted([abs(goal.x - start.x), abs(goal.y - start.y)])
        while mover.position != goal:
            before = mover.position
            length += distance(before, advance(mover))

        assert length == pytest.approx(long + (math.sqrt(2) - 1) * short)


def test_keeps_moving(layout):
    mover = wanderer(layout)
    travelled = 0.0
    for _ in range(1000):
        before = mover.position
        travelled += distance(before, advance(mover))

    assert travelled > 0.9 * 1000 * 0.02


def test_goes_around_obstacles(layout):
    mover = wanderer(layout)
    heights = [advance(mover).y for _ in range(5000)]

    assert min(heights) < -1.0
    assert max(heights) > 1.0


@pytest.mark.parametrize("seed", range(10))
def test_starts_in_largest_region(seed):
    walled = Layout(BOUNDS, (Rect(1.9, -2.0, 2.1, 2.0),))
    mover = Wanderer(np.random.default_rng(seed), walled, 0.2, speed=0.2, reach=REACH)

    assert mover.position.x < 1.9
    assert mover.destination.x < 1.9


def test_stays_put_without_room():
    cell = Layout(Rect(0.0, 0.0, 0.2, 0.2))
    mover = Wanderer(np.random.default_rng(0), cell, clearance=0.0, speed=0.2, reach=REACH)

    assert advance(mover, steps=10) == pytest.approx(Point(0.1, 0.1))


def test_no_free_space():
    with pytest.raises(ValueError):
        wanderer(Layout(BOUNDS, (BOUNDS,)))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("angle", [0.0, 1.0, -1.0])
def test_waits_for_robot_ahead(layout, seed, angle):
    mover = wanderer(layout, seed)
    robot = ahead_of(mover, angle)
    here = mover.position

    assert all(advance(mover, robot) == here for _ in range(29))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("angle", [math.pi, 2.0, -2.0])
def test_ignores_robot_behind(layout, seed, angle):
    mover = wanderer(layout, seed)
    robot = ahead_of(mover, angle)
    here = mover.position

    assert advance(mover, robot) != here


def test_ignores_robot_out_of_reach(layout):
    mover = wanderer(layout)
    robot = ahead_of(mover, length=REACH + 0.05)
    here = mover.position

    assert advance(mover, robot) != here


def test_waiting_restarts(layout):
    mover = wanderer(layout)
    advance(mover, ahead_of(mover), steps=20)
    robot = ahead_of(mover)
    here = mover.position

    assert all(advance(mover, robot) == here for _ in range(20))


@pytest.mark.parametrize("seed", range(10))
def test_turns_away_after_patience(layout, seed):
    mover = wanderer(layout, seed, patience=1.0)
    robot = ahead_of(mover)
    near = distance(mover.position, robot)

    assert distance(advance(mover, robot, steps=20), robot) > near


def test_detours_stay_in_free_space(layout):
    mover = wanderer(layout, patience=1.0)
    for _ in range(50):
        robot = ahead_of(mover)

        assert all(layout.free(advance(mover, robot), CLEARANCE - 1e-9) for _ in range(40))


def test_robot_does_not_change_itinerary(layout):
    held = wanderer(layout)
    advance(held, ahead_of(held), steps=50)

    assert itinerary(held, 6) == itinerary(wanderer(layout), 7)[1:]
