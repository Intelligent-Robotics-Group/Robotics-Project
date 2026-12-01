import numpy as np
from numpy.typing import NDArray


def ray_angles(field_of_view: float, rays: int) -> NDArray[np.float64]:
    return field_of_view / 2 - (np.arange(rays) + 0.5) * field_of_view / rays
