import math

import cv2
import numpy as np
import pytest

from warebot.integration import home_pad_relative_position


def test_pad_is_unprojected_from_pixels_without_simulator_coordinates():
    image = np.full((240, 320, 3), 180, np.uint8)
    focal = 320 / (2 * math.tan(1.085 / 2))
    # Project a floor square from a level camera; do not provide a simulator pose.
    corners = []
    for forward, left in ((0.7, -0.3), (0.7, 0.3), (1.3, 0.3), (1.3, -0.3)):
        depth = forward - 0.05
        corners.append((round(160 - focal * left / depth), round(120 + focal * 0.12 / depth)))
    cv2.fillPoly(image, [np.array(corners, np.int32)], (30, 180, 50))
    relative = home_pad_relative_position(image, 1.085)
    assert relative is not None
    assert relative[0] == pytest.approx(1.0, abs=0.04)
    assert relative[1] == pytest.approx(0.0, abs=0.02)


def test_green_box_above_horizon_is_not_a_floor_landmark():
    image = np.full((240, 320, 3), 180, np.uint8)
    image[80:160, 100:180] = (30, 180, 50)
    assert home_pad_relative_position(image, 1.085) is None
