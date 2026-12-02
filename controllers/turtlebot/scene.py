import math

import numpy as np
from controller import Node, Supervisor

from mover import Mover
from warebot.config import Config
from warebot.geometry import wrap_angle
from warebot.simulation.collisions import CollisionCounter, Collisions
from warebot.simulation.layout import Layout, Rect, scatter
from warebot.types import Point, Pose2D

CARRY_HEIGHT = 0.35
BAY_SPACING = 0.3
CARGO_CLEARANCE = 0.5
CARGO_SEPARATION = 1.0
CARGO_SIDE = 0.3
PAD_MARGIN = 1.0
FLOOR_HEIGHT = 0.01


class Scene:
    def __init__(self, robot: Supervisor, config: Config, randomize: bool = False) -> None:
        self._config = config.mission
        self._supervisor = robot
        self._step = robot.getBasicTimeStep() / 1000
        self._robot = robot.getSelf()
        self._robot.enableContactPointsTracking(int(robot.getBasicTimeStep()), True)
        self._start = self._world_pose()
        self._dropoff = robot.getFromDef("DROPOFF").getPosition()
        self._bay = robot.getFromDef("DELIVERY_BAY").getPosition()
        self._cargo = _nodes(robot, "CARGO")
        self._waiting = list(self._cargo)
        self._carried: Node | None = None
        self._rest_height = 0.0
        self._delivered = 0
        self._mover: Mover | None = None
        self._static = CollisionCounter()
        self._moving = CollisionCounter()
        if randomize:
            self._randomize(robot, config.seed)

    @property
    def carrying(self) -> bool:
        return self._carried is not None

    @property
    def cargo(self) -> int:
        return len(self._cargo)

    @property
    def carried(self) -> int | None:
        return None if self._carried is None else self._cargo.index(self._carried)

    @property
    def delivered(self) -> int:
        return self._delivered

    @property
    def waiting(self) -> int:
        return len(self._waiting)

    @property
    def collisions(self) -> Collisions:
        return Collisions(self._static.count, self._moving.count)

    def robot_pose(self) -> Pose2D:
        x, y, theta = self._world_pose()
        position = self._local(x, y)
        return Pose2D(position.x, position.y, wrap_angle(theta - self._start[2]))

    def waiting_cargo(self) -> dict[int, Point]:
        return {
            index: self._local(*node.getPosition()[:2])
            for index, node in enumerate(self._cargo)
            if node in self._waiting
        }

    def pick_up(self) -> bool:
        if self.carrying or not self._waiting:
            return False
        nearest = min(self._waiting, key=self._distance_to)
        if self._distance_to(nearest) > self._config.pickup_distance:
            return False
        self._waiting.remove(nearest)
        self._carried = nearest
        self._rest_height = nearest.getPosition()[2]
        self._carry()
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
        self._carry()
        self._count_collisions()
        if self._mover is not None:
            x, y, _ = self._robot.getPosition()
            self._mover.update(self._step, Point(x, y))

    def _count_collisions(self) -> None:
        time = self._supervisor.getTime()
        contacts = self._robot.getContactPoints(True)
        points = [contact.point for contact in contacts if contact.point[2] > FLOOR_HEIGHT]
        moving = [
            point for point in points if self._mover is not None and self._mover.touches(point)
        ]
        self._moving.update(time, bool(moving))
        self._static.update(time, len(points) > len(moving))

    def _carry(self) -> None:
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
        mover = robot.getFromDef("MOVER")
        if mover is not None:
            cargo = (Rect.centered(spot.x, spot.y, CARGO_SIDE, CARGO_SIDE) for spot in spots)
            self._mover = Mover(mover, layout.plus(pad.grown(PAD_MARGIN), *cargo), rng)

    def _local(self, x: float, y: float) -> Point:
        start_x, start_y, start_theta = self._start
        dx = x - start_x
        dy = y - start_y
        cos = math.cos(start_theta)
        sin = math.sin(start_theta)
        return Point(cos * dx + sin * dy, cos * dy - sin * dx)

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
