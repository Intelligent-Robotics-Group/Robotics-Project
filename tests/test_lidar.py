import math

import numpy as np
import pytest

from warebot.lidar import mend_seams, ray_angles, seam_rays

RAYS = 360
SEAM = 44


def scan(before: float = 2.0, seam: float = 2.0, after: float = 2.0) -> np.ndarray:
    measured = np.full(RAYS, 2.0)
    measured[SEAM - 1 : SEAM + 2] = before, seam, after
    return measured


def test_ray_angles():
    angles = np.degrees(ray_angles(2 * math.pi, RAYS))

    assert angles[[0, 1, 179, 180, 359]] == pytest.approx([179.5, 178.5, 0.5, -0.5, -179.5])


def test_seam_rays():
    assert seam_rays(RAYS).tolist() == [44, 134, 224, 314]


def test_spike_takes_nearer_neighbour():
    assert mend_seams(scan(before=0.8, seam=2.7, after=2.1))[SEAM] == 0.8


def test_lost_return_takes_nearer_neighbour():
    assert mend_seams(scan(before=2.8, seam=np.inf, after=1.3))[SEAM] == 1.3


def test_every_seam_is_mended():
    measured = np.full(RAYS, 2.0)
    measured[seam_rays(RAYS)] = 2.7

    assert mend_seams(measured) == pytest.approx(np.full(RAYS, 2.0))


@pytest.mark.parametrize(
    "readings",
    [
        {"seam": 2.3},
        {"before": 0.8, "seam": 2.1, "after": 2.1},
        {"before": np.inf, "seam": np.inf, "after": 1.3},
        {"before": 1.0, "seam": 0.5, "after": 1.0},
    ],
)
def test_other_readings_are_kept(readings):
    measured = scan(**readings)

    assert np.array_equal(mend_seams(measured), measured)


def test_spike_away_from_a_seam_is_kept():
    measured = np.full(RAYS, 2.0)
    measured[100] = np.inf

    assert np.array_equal(mend_seams(measured), measured)


def test_input_is_not_changed():
    measured = scan(seam=np.inf)

    mend_seams(measured)

    assert np.isinf(measured[SEAM])
