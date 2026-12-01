import math

import numpy as np
import pytest

from warebot.lidar import ray_angles

RAYS = 360


def test_ray_angles():
    angles = np.degrees(ray_angles(2 * math.pi, RAYS))

    assert angles[[0, 1, 179, 180, 359]] == pytest.approx([179.5, 178.5, 0.5, -0.5, -179.5])
