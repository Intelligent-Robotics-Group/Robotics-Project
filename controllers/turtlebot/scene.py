import math

import numpy as np
from controller import Node, Supervisor

from warebot.config import Config
from warebot.geometry import wrap_angle
from warebot.simulation.layout import Layout, Rect, scatter
from warebot.types import Pose2D

CARRY_HEIGHT = 0.35
BAY_SPACING = 0.3
CARGO_CLEARANCE = 0.5
CARGO_SEPARATION = 1.0


class Scene:
    def __init__(self, robot: Supervisor, config: Config, randomize: bool = False) -> None:
        self._config = config.mission
        self._robot = robot.getSelf()
        self._start = self._world_pose()
        self._dropoff = robot.getFromDef("DROPOFF").getPosition()
        self._bay = robot.getFromDef("DELIVERY_BAY").getPosition()
        self._waiting = _nodes(robot, "CARGO")
        self._carried: Node | None = None
        self._rest_height = 0.0
        self._delivered = 0
        if randomize:
            self._randomize(robot, config.seed)

    @property
    def carrying(self) -> bool:
        return self._carried is not None

    @property
    def delivered(self) -> int:
        return self._delivered

    @property
    def waiting(self) -> int:
        return len(self._waiting)

    def robot_pose(self) -> Pose2D:
        x, y, theta = self._world_pose()
        start_x, start_y, start_theta = self._start
        dx = x - start_x
        dy = y - start_y
        cos = math.cos(start_theta)
        sin = math.sin(start_theta)
        return Pose2D(
            cos * dx + sin * dy,
            cos * dy - sin * dx,
            wrap_angle(theta - start_theta),
        )

    def pick_up(self) -> bool:
        if self.carrying or not self._waiting:
            return False
        nearest = min(self._waiting, key=self._distance_to)
        if self._distance_to(nearest) > self._config.pickup_distance:
            return False
        self._waiting.remove(nearest)
        self._carried = nearest
        self._rest_height = nearest.getPosition()[2]
        self.update()
        return True

    def drop_off(self) -> bool:
        if self._carried is None:
            return False
        x, y, _ = self._robot.getPosition()
        if math.dist((x, y), self._dropoff[:2]) > self._config.dropoff_radius:
            return False
        bay_x, bay_y, _ = self._bay
        _move(self._carried, bay_x + BAY_SPACING * self._delivered, bay_y, self._rest_height)
        self._carried = None
        self._delivered += 1
        return True

    def update(self) -> None:
        if self._carried is not None:
            x, y, _ = self._robot.getPosition()
            _move(self._carried, x, y, CARRY_HEIGHT)

    def _randomize(self, robot: Supervisor, seed: int) -> None:
        rng = np.random.default_rng(seed)
        layout = _layout(robot)
        pad = _pad(robot)
        spots = scatter(
            rng, layout.plus(pad), len(self._waiting), CARGO_CLEARANCE, CARGO_SEPARATION
        )
        for node, spot in zip(self._waiting, spots, strict=True):
            _move(node, spot.x, spot.y, node.getPosition()[2])
            node.getField("rotation").setSFRotation([0.0, 0.0, 1.0, rng.uniform(0.0, math.pi / 2)])

    def _world_pose(self) -> tuple[float, float, float]:
        x, y, _ = self._robot.getPosition()
        rotation = self._robot.getOrientation()
        return x, y, math.atan2(rotation[3], rotation[0])

    def _distance_to(self, cargo: Node) -> float:
        return math.dist(cargo.getPosition()[:2], self._robot.getPosition()[:2])


def _nodes(robot: Supervisor, name: str) -> list[Node]:
    nodes = []
    while (node := robot.getFromDef(f"{name}_{len(nodes)}")) is not None:
        nodes.append(node)
    return nodes


def _layout(robot: Supervisor) -> Layout:
    arena = robot.getFromDef("ARENA")
    x, y, _ = arena.getPosition()
    width, depth = arena.getField("floorSize").getSFVec2f()
    obstacles = (
        _rect(node, node.getField("boundingObject").getSFNode())
        for node in _nodes(robot, "OBSTACLE")
    )
    return Layout(Rect.centered(x, y, width, depth), tuple(obstacles))


def _pad(robot: Supervisor) -> Rect:
    pad = robot.getFromDef("DROPOFF")
    return _rect(pad, pad.getField("children").getMFNode(0))


def _rect(node: Node, shape: Node) -> Rect:
    x, y, _ = node.getPosition()
    width, depth, _ = shape.getField("geometry").getSFNode().getField("size").getSFVec3f()
    return Rect.centered(x, y, width, depth)


def _move(node: Node, x: float, y: float, z: float) -> None:
    node.getField("translation").setSFVec3f([x, y, z])
