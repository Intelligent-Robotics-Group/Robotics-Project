import csv
import itertools
import math
from pathlib import Path

import numpy as np
from controller import Supervisor

from devices import Devices
from warebot.config import Config, load_config
from warebot.geometry import wrap_angle
from warebot.perception.detection import ColorCargoDetector
from warebot.simulation.screen import apparent_half_width, screen_pose
from warebot.types import Detection, Observation, Point, Pose2D

RESULTS = Path(__file__).resolve().parents[2] / "results" / "detection.csv"
COLORS = {
    "red": [0.9, 0.05, 0.05],
    "green": [0.05, 0.7, 0.1],
    "blue": [0.05, 0.15, 0.9],
    "yellow": [0.9, 0.8, 0.05],
}
VISIBLE = [1.0, 0.75, 0.5, 0.25]
DISTANCES = np.arange(0.4, 3.61, 0.2)
BEARINGS = np.arange(-0.6, 0.61, 0.1)
SCREENED_BEARINGS = np.arange(-0.3, 0.31, 0.1)
TRIALS = 10
DISTANCE_JITTER = 0.05
BEARING_JITTER = 0.03
BEARING_SLACK = 0.05
SETTLE_STEPS = 2
CAMERA_OFFSET = 0.05
BOX_SIDE = 0.2
SCREEN_GAP = 0.2
SCREEN_WIDTH = 0.6
COLUMNS = [
    "color",
    "visible_fraction",
    "nominal_distance_m",
    "nominal_bearing_rad",
    "trial",
    "box_distance_m",
    "box_bearing_rad",
    "box_yaw_rad",
    "detected",
    "detected_distance_m",
    "detected_bearing_rad",
    "other_detections",
]


class Stage:
    def __init__(self, robot: Supervisor) -> None:
        self._cargo = robot.getFromDef("CARGO_0")
        self._screen = robot.getFromDef("SCREEN")
        self._cargo_height = self._cargo.getPosition()[2]
        self._parked = self._screen.getPosition()
        shape = self._cargo.getField("children").getMFNode(0)
        self._paint = shape.getField("appearance").getSFNode().getField("baseColor")

    def paint(self, color: list[float]) -> None:
        self._paint.setSFColor(color)

    def place_cargo(self, point: Point, yaw: float) -> None:
        self._cargo.getField("translation").setSFVec3f([point.x, point.y, self._cargo_height])
        self._cargo.getField("rotation").setSFRotation([0.0, 0.0, 1.0, yaw])

    def place_screen(self, pose: Pose2D | None) -> None:
        if pose is None:
            self._screen.getField("translation").setSFVec3f(self._parked)
            return
        self._screen.getField("translation").setSFVec3f([pose.x, pose.y, self._parked[2]])
        self._screen.getField("rotation").setSFRotation([0.0, 0.0, 1.0, pose.theta])


def run() -> None:
    robot = Supervisor()
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    partial = RESULTS.with_name(RESULTS.name + ".part")
    with partial.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, COLUMNS)
        writer.writeheader()
        finished = _sweep(robot, load_config(), writer)
    if not finished:
        partial.unlink()
        return
    partial.replace(RESULTS)
    print(f"saved {RESULTS}")
    robot.simulationQuit(0)


def _sweep(robot: Supervisor, config: Config, writer: csv.DictWriter) -> bool:
    timestep = int(robot.getBasicTimeStep())
    devices = Devices(robot, config)
    detector = ColorCargoDetector.from_camera(config.camera)
    stage = Stage(robot)
    pose = _pose(robot)
    camera = pose.project(0.0, CAMERA_OFFSET)
    rng = np.random.default_rng(config.seed)
    for (color, paint), visible in itertools.product(COLORS.items(), VISIBLE):
        stage.paint(paint)
        bearings = BEARINGS if visible == 1.0 else SCREENED_BEARINGS
        for distance, bearing in itertools.product(DISTANCES, bearings):
            for trial in range(1, TRIALS + 1):
                box_distance = distance + rng.uniform(-DISTANCE_JITTER, DISTANCE_JITTER)
                box_bearing = bearing + rng.uniform(-BEARING_JITTER, BEARING_JITTER)
                yaw = rng.uniform(0.0, math.pi / 2)
                side = int(rng.choice([-1, 1]))
                box = pose.project(box_bearing, box_distance)
                stage.place_cargo(box, yaw)
                stage.place_screen(_screen(camera, box, yaw, visible, side))
                observation = _fresh(robot, devices, timestep)
                if observation is None:
                    return False
                found = detector.detect(observation.image, observation.scan)
                match = _match(found, color, box_bearing, box_distance)
                row = {
                    "color": color,
                    "visible_fraction": f"{visible:.2f}",
                    "nominal_distance_m": f"{distance:z.1f}",
                    "nominal_bearing_rad": f"{bearing:z.1f}",
                    "trial": trial,
                    "box_distance_m": f"{box_distance:z.3f}",
                    "box_bearing_rad": f"{box_bearing:z.3f}",
                    "box_yaw_rad": f"{yaw:z.3f}",
                    "detected": int(match is not None),
                    "other_detections": sum(detection is not match for detection in found),
                }
                if match is not None:
                    row["detected_distance_m"] = f"{match.distance:z.3f}"
                    row["detected_bearing_rad"] = f"{match.bearing:z.3f}"
                writer.writerow(row)
    return True


def _pose(robot: Supervisor) -> Pose2D:
    node = robot.getSelf()
    x, y, _ = node.getPosition()
    rotation = node.getOrientation()
    return Pose2D(x, y, math.atan2(rotation[3], rotation[0]))


def _screen(camera: Point, box: Point, yaw: float, visible: float, side: int) -> Pose2D | None:
    if visible == 1.0:
        return None
    along = math.atan2(box.y - camera.y, box.x - camera.x)
    half_width = apparent_half_width(BOX_SIDE, yaw, along)
    return screen_pose(camera, box, half_width, visible, side, SCREEN_GAP, SCREEN_WIDTH)


def _fresh(robot: Supervisor, devices: Devices, timestep: int) -> Observation | None:
    steps = 0
    while robot.step(timestep) != -1:
        observation = devices.observe()
        steps += 1
        if observation.image is not None and steps > SETTLE_STEPS:
            return observation
    return None


def _match(found: list[Detection], color: str, bearing: float, distance: float) -> Detection | None:
    def offset(detection: Detection) -> float:
        return abs(wrap_angle(detection.bearing - bearing))

    same = [detection for detection in found if detection.color == color]
    nearest = min(same, key=offset, default=None)
    reach = BEARING_SLACK + math.atan2(BOX_SIDE / math.sqrt(2), distance)
    if nearest is None or offset(nearest) >= reach:
        return None
    return nearest
