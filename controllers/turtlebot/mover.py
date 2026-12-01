import math
from collections.abc import Sequence

import numpy as np
from controller import Node

from warebot.simulation.layout import Layout
from warebot.simulation.wander import Wanderer
from warebot.types import Point

SPEED = 0.15
MARGIN = 0.25
KEEP_OFF = 0.2
TOUCH = 0.02


class Mover:
    def __init__(self, node: Node, layout: Layout, rng: np.random.Generator) -> None:
        self._node = node
        self._height = node.getPosition()[2]
        shape = node.getField("boundingObject").getSFNode()
        self._radius = shape.getField("geometry").getSFNode().getField("radius").getSFFloat()
        self._wanderer = Wanderer(
            rng, layout, self._radius + MARGIN, SPEED, self._radius + KEEP_OFF
        )
        self._place()

    def update(self, dt: float, robot: Point) -> None:
        self._wanderer.step(dt, robot)
        self._place()

    def touches(self, point: Sequence[float]) -> bool:
        position = self._wanderer.position
        return math.dist(point[:2], (position.x, position.y)) < self._radius + TOUCH

    def _place(self) -> None:
        position = self._wanderer.position
        self._node.getField("translation").setSFVec3f([position.x, position.y, self._height])
