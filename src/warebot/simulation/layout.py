from dataclasses import dataclass
from typing import Self

import numpy as np

from warebot.geometry import distance
from warebot.types import Point

ATTEMPTS = 1000


@dataclass(frozen=True, slots=True)
class Rect:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @classmethod
    def centered(cls, x: float, y: float, width: float, depth: float) -> Self:
        return cls(x - width / 2, y - depth / 2, x + width / 2, y + depth / 2)

    def grown(self, margin: float) -> "Rect":
        return Rect(
            self.x_min - margin, self.y_min - margin, self.x_max + margin, self.y_max + margin
        )

    def contains(self, point: Point) -> bool:
        return self.x_min <= point.x <= self.x_max and self.y_min <= point.y <= self.y_max


@dataclass(frozen=True, slots=True)
class Layout:
    bounds: Rect
    blocked: tuple[Rect, ...] = ()

    def plus(self, *rects: Rect) -> "Layout":
        return Layout(self.bounds, (*self.blocked, *rects))

    def free(self, point: Point, clearance: float) -> bool:
        if not self.bounds.grown(-clearance).contains(point):
            return False
        return not any(rect.grown(clearance).contains(point) for rect in self.blocked)

    def sample(self, rng: np.random.Generator, clearance: float) -> Point:
        for _ in range(ATTEMPTS):
            point = Point(
                rng.uniform(self.bounds.x_min, self.bounds.x_max),
                rng.uniform(self.bounds.y_min, self.bounds.y_max),
            )
            if self.free(point, clearance):
                return point
        raise ValueError("no free space in the layout")


def scatter(
    rng: np.random.Generator, layout: Layout, count: int, clearance: float, separation: float
) -> list[Point]:
    points: list[Point] = []
    for _ in range(ATTEMPTS):
        if len(points) == count:
            break
        point = layout.sample(rng, clearance)
        if all(distance(point, other) >= separation for other in points):
            points.append(point)
    if len(points) < count:
        raise ValueError(f"no room for {count} points {separation} m apart")
    return points
