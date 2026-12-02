import os
import sys
from dataclasses import replace

from controller import Supervisor

from devices import Devices
from scene import Scene
from warebot.config import Config, load_config
from warebot.exploration.lidar_frontier import LidarFrontierSelector
from warebot.grid import CoverageGrid, GridSpec, OccupancyGrid
from warebot.mapping.lidar_mapper import LidarMapper
from warebot.mission.task_planner import TaskPlanner, TaskPlannerConfig
from warebot.perception.detection import ColorCargoDetector
from warebot.pipeline import STOP, Pipeline
from warebot.planning.navigation import AStarPathPlanner, PurePursuitFollower
from warebot.types import MissionState, Observation, Pose2D

FINISHED = (MissionState.DONE, MissionState.EXPLORE_EXHAUSTED)
TIME_LIMIT = 1200.0
PICKUP_MARGIN = 0.15


class TruePose:
    def __init__(self, scene: Scene) -> None:
        self._scene = scene

    def update(self, observation: Observation, grid: OccupancyGrid) -> Pose2D:
        return self._scene.robot_pose()


class NoCoverage:
    def __init__(self, spec: GridSpec) -> None:
        self._coverage = CoverageGrid(spec)

    def update(self, pose: Pose2D, grid: OccupancyGrid) -> CoverageGrid:
        return self._coverage


def run() -> None:
    robot = Supervisor()
    config = _config()
    timestep = int(robot.getBasicTimeStep())
    devices = Devices(robot, config)
    scene = Scene(robot, config, randomize="random" in sys.argv[1:])
    mission = TaskPlanner(
        LidarFrontierSelector(config.exploration),
        scene,
        config=TaskPlannerConfig(
            pickup_distance=config.mission.pickup_distance - PICKUP_MARGIN,
            dropoff_radius=config.mission.dropoff_radius,
            max_deliveries=scene.waiting,
        ),
    )
    mapper = LidarMapper(config.map)
    pipeline = Pipeline(
        config,
        TruePose(scene),
        mapper,
        NoCoverage(mapper.grid.spec),
        ColorCargoDetector.from_camera(config.camera),
        mission,
        AStarPathPlanner(config.planning),
        PurePursuitFollower(config.planning),
    )
    print(f"autonomous run, seed {config.seed}")
    state = None
    delivered = 0
    while robot.step(timestep) != -1:
        observation = devices.observe()
        scene.update()
        snapshot = pipeline.step(observation)
        devices.drive(snapshot.command)
        if snapshot.state is not state or scene.delivered != delivered:
            state = snapshot.state
            delivered = scene.delivered
            print(f"{observation.time:7.1f} s  {state.value}, delivered {delivered}")
        if state in FINISHED or observation.time >= TIME_LIMIT:
            break
    devices.drive(STOP)
    collisions = scene.collisions
    print(
        f"finished: {state.value}, delivered {scene.delivered}, "
        f"collisions {collisions.static} static and {collisions.moving} moving"
    )
    robot.step(timestep)
    robot.simulationQuit(0)


def _config() -> Config:
    config = load_config()
    seed = os.environ.get("WAREBOT_SEED")
    return config if seed is None else replace(config, seed=int(seed))
