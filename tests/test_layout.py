import itertools

import numpy as np
import pytest

from warebot.geometry import distance
from warebot.simulation.layout import Layout, Rect, scatter
from warebot.types import Point


@pytest.fixture
def layout() -> Layout:
    return Layout(Rect.centered(0.0, 0.0, 6.0, 4.0), (Rect.centered(0.0, 0.0, 2.0, 0.4),))


def test_rect_centered():
    assert Rect.centered(1.0, 2.0, 4.0, 2.0) == Rect(-1.0, 1.0, 3.0, 3.0)


def test_rect_grown():
    assert Rect(-1.0, 1.0, 3.0, 3.0).grown(0.5) == Rect(-1.5, 0.5, 3.5, 3.5)


def test_plus(layout):
    pad = Rect.centered(-2.0, 1.0, 0.6, 0.6)

    assert layout.plus(pad).blocked == (*layout.blocked, pad)
    assert not layout.plus(pad).free(Point(-2.0, 1.0), 0.0)
    assert layout.free(Point(-2.0, 1.0), 0.0)


def test_free(layout):
    assert layout.free(Point(-2.0, 1.0), 0.5)
    assert not layout.free(Point(-2.8, 1.0), 0.5)
    assert not layout.free(Point(0.0, 0.5), 0.5)
    assert not layout.free(Point(4.0, 0.0), 0.0)


def test_sample_is_free(layout):
    rng = np.random.default_rng(0)

    assert all(layout.free(layout.sample(rng, 0.5), 0.5) for _ in range(200))


def test_sample_without_space(layout):
    with pytest.raises(ValueError):
        layout.sample(np.random.default_rng(0), 2.5)


def test_scatter(layout):
    points = scatter(np.random.default_rng(0), layout, 5, 0.5, 1.0)

    assert len(points) == 5
    assert all(layout.free(point, 0.5) for point in points)
    assert all(distance(a, b) >= 1.0 for a, b in itertools.combinations(points, 2))


def test_scatter_follows_seed(layout):
    first = scatter(np.random.default_rng(3), layout, 5, 0.5, 1.0)

    assert scatter(np.random.default_rng(3), layout, 5, 0.5, 1.0) == first
    assert scatter(np.random.default_rng(4), layout, 5, 0.5, 1.0) != first


def test_scatter_without_room(layout):
    with pytest.raises(ValueError):
        scatter(np.random.default_rng(0), layout, 5, 0.5, 4.0)
