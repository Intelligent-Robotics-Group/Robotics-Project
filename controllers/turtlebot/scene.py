import math

from controller import Node, Supervisor

from warebot.config import MissionConfig
from warebot.geometry import wrap_angle
from warebot.types import Pose2D

CARRY_HEIGHT = 0.35
BAY_SPACING = 0.3


class Scene:
    def __init__(self, robot: Supervisor, config: MissionConfig) -> None:
        self._config = config
        self._robot = robot.getSelf()
        self._start = self._world_pose()
        self._dropoff = robot.getFromDef("DROPOFF").getPosition()
        self._bay = robot.getFromDef("DELIVERY_BAY").getPosition()
        self._waiting = _cargo_nodes(robot)
        self._carried: Node | None = None
        self._rest_height = 0.0
        self._delivered = 0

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

    def _world_pose(self) -> tuple[float, float, float]:
        x, y, _ = self._robot.getPosition()
        rotation = self._robot.getOrientation()
        return x, y, math.atan2(rotation[3], rotation[0])

    def _distance_to(self, cargo: Node) -> float:
        return math.dist(cargo.getPosition()[:2], self._robot.getPosition()[:2])


def _cargo_nodes(robot: Supervisor) -> list[Node]:
    nodes = []
    while (node := robot.getFromDef(f"CARGO_{len(nodes)}")) is not None:
        nodes.append(node)
    return nodes


def _move(node: Node, x: float, y: float, z: float) -> None:
    node.getField("translation").setSFVec3f([x, y, z])
