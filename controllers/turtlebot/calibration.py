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
from warebot.types import Detection, Observation, Pose2D

RESULTS = Path(__file__).resolve().parents[2] / "results" / "detection.csv"
DISTANCES = np.arange(0.4, 3.61, 0.2)
BEARINGS = np.arange(-0.6, 0.61, 0.1)
TRIALS = 10
DISTANCE_JITTER = 0.05
BEARING_JITTER = 0.03
BEARING_TOLERANCE = 0.1
SETTLE_STEPS = 2
COLUMNS = [
    "nominal_distance_m",
    "nominal_bearing_rad",
    "trial",
    "box_distance_m",
    "box_bearing_rad",
    "box_yaw_rad",
    "detected",
    "detected_distance_m",
    "detected_bearing_rad",
]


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
    cargo = robot.getFromDef("CARGO_0")
    height = cargo.getPosition()[2]
    pose = _pose(robot)
    rng = np.random.default_rng(config.seed)
    for distance, bearing in itertools.product(DISTANCES, BEARINGS):
        for trial in range(1, TRIALS + 1):
            box_distance = distance + rng.uniform(-DISTANCE_JITTER, DISTANCE_JITTER)
            box_bearing = bearing + rng.uniform(-BEARING_JITTER, BEARING_JITTER)
            yaw = rng.uniform(0.0, math.pi / 2)
            point = pose.project(box_bearing, box_distance)
            cargo.getField("translation").setSFVec3f([point.x, point.y, height])
            cargo.getField("rotation").setSFRotation([0.0, 0.0, 1.0, yaw])
            observation = _fresh(robot, devices, timestep)
            if observation is None:
                return False
            match = _match(detector, observation, box_bearing)
            row = {
                "nominal_distance_m": f"{distance:z.1f}",
                "nominal_bearing_rad": f"{bearing:z.1f}",
                "trial": trial,
                "box_distance_m": f"{box_distance:z.3f}",
                "box_bearing_rad": f"{box_bearing:z.3f}",
                "box_yaw_rad": f"{yaw:z.3f}",
                "detected": int(match is not None),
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


def _fresh(robot: Supervisor, devices: Devices, timestep: int) -> Observation | None:
    steps = 0
    while robot.step(timestep) != -1:
        observation = devices.observe()
        steps += 1
        if observation.image is not None and steps > SETTLE_STEPS:
            return observation
    return None


def _match(
    detector: ColorCargoDetector, observation: Observation, bearing: float
) -> Detection | None:
    def offset(detection: Detection) -> float:
        return abs(wrap_angle(detection.bearing - bearing))

    red = [d for d in detector.detect(observation.image, observation.scan) if d.color == "red"]
    nearest = min(red, key=offset, default=None)
    if nearest is None or offset(nearest) >= BEARING_TOLERANCE:
        return None
    return nearest
