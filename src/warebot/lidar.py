import numpy as np
from numpy.typing import NDArray

IMAGES = 4
SPIKE = 1.2


def ray_angles(field_of_view: float, rays: int) -> NDArray[np.float64]:
    return field_of_view / 2 - (np.arange(rays) + 0.5) * field_of_view / rays


def seam_rays(rays: int) -> NDArray[np.intp]:
    width = rays // IMAGES
    return np.arange(width // 2 - 1, rays, width)


def mend_seams(measured: NDArray[np.float64]) -> NDArray[np.float64]:
    seams = seam_rays(len(measured))
    before = measured[seams - 1]
    after = measured[seams + 1]
    spike = measured[seams] > SPIKE * np.maximum(before, after)
    mended = measured.copy()
    mended[seams[spike]] = np.minimum(before, after)[spike]
    return mended
