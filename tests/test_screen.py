import math

import pytest

from warebot.simulation.screen import apparent_half_width, screen_pose
from warebot.types import Point

CAMERA = Point(1.0, 2.0)
REACH = 2.0
GAP = 0.2
WIDTH = 0.6
HALF = 0.1


def edge_at_box(along: float, visible: float, side: int) -> float:
    box = Point(CAMERA.x + REACH * math.cos(along), CAMERA.y + REACH * math.sin(along))
    pose = screen_pose(CAMERA, box, HALF, visible, side, GAP, WIDTH)
    left = Point(-math.sin(along), math.cos(along))
    offset = (pose.x - CAMERA.x) * left.x + (pose.y - CAMERA.y) * left.y
    depth = (pose.x - CAMERA.x) * math.cos(along) + (pose.y - CAMERA.y) * math.sin(along)
    return (offset - side * WIDTH / 2) * REACH / depth


@pytest.mark.parametrize("along", [0.0, 0.7, -2.5])
@pytest.mark.parametrize(
    ("visible", "edge"), [(1.0, HALF), (0.75, HALF / 2), (0.5, 0.0), (0.25, -HALF / 2)]
)
def test_visible_share(along, visible, edge):
    assert edge_at_box(along, visible, 1) == pytest.approx(edge)
    assert edge_at_box(along, visible, -1) == pytest.approx(-edge)


def test_faces_camera():
    pose = screen_pose(CAMERA, Point(CAMERA.x, CAMERA.y + REACH), HALF, 0.5, 1, GAP, WIDTH)

    assert pose.theta == pytest.approx(math.pi / 2)
    assert pose.y == pytest.approx(CAMERA.y + REACH - GAP)
    assert pose.x == pytest.approx(CAMERA.x - WIDTH / 2)


@pytest.mark.parametrize(
    ("yaw", "half"), [(0.0, 0.1), (math.pi / 2, 0.1), (math.pi / 4, 0.1 * math.sqrt(2))]
)
def test_apparent_half_width(yaw, half):
    assert apparent_half_width(0.2, yaw, 0.0) == pytest.approx(half)
    assert apparent_half_width(0.2, yaw + 0.3, 0.3) == pytest.approx(half)
