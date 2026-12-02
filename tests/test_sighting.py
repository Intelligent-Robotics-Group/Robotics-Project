import math

from warebot.simulation.sighting import seen
from warebot.types import Detection, Point, Pose2D

POSE = Pose2D(1.0, 1.0, math.pi / 2)
CARGO = {0: Point(1.0, 3.0), 1: Point(-1.0, 1.0), 2: Point(1.0, 4.5)}


def red(bearing: float, distance: float) -> Detection:
    return Detection("red", bearing, distance)


def test_box_ahead():
    assert seen(POSE, [red(0.0, 1.9)], CARGO) == {0}


def test_box_to_the_left():
    assert seen(POSE, [red(math.pi / 2, 2.0)], CARGO) == {1}


def test_wrong_bearing():
    assert seen(POSE, [red(0.3, 2.0)], CARGO) == set()


def test_range_error():
    assert seen(POSE, [red(0.0, 1.2)], CARGO) == {0}
    assert seen(POSE, [red(0.0, 0.9)], CARGO) == set()


def test_nearest_range_wins():
    assert seen(POSE, [red(0.0, 3.2)], CARGO) == {2}
    assert seen(POSE, [red(0.0, 2.6)], CARGO) == {0}


def test_several_detections():
    assert seen(POSE, [red(0.0, 2.0), red(math.pi / 2, 2.1)], CARGO) == {0, 1}


def test_nothing_to_match():
    assert seen(POSE, [], CARGO) == set()
    assert seen(POSE, [red(0.0, 2.0)], {}) == set()
