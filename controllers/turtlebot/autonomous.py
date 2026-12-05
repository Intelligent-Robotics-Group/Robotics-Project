import os
import sys
from dataclasses import replace
from pathlib import Path

from controller import Supervisor

from devices import Devices
from scene import Scene
from warebot.config import Config, ExplorationStrategy, LocalizationBackend, load_config
from warebot.exploration.camera_coverage import CameraCoverageTracker
from warebot.exploration.camera_goal_selector import CameraAwareGoalSelector
from warebot.exploration.lidar_frontier import LidarFrontierSelector
from warebot.grid import OccupancyGrid
from warebot.interfaces import GoalSelector, Localizer
from warebot.localization.odometry import OdometryLocalizer
from warebot.localization.slam import SlamLocalizer
from warebot.mapping.lidar_mapper import LidarMapper
from warebot.mission.task_planner import TaskPlanner, TaskPlannerConfig
from warebot.perception.detection import ColorCargoDetector
from warebot.pipeline import STOP, Pipeline
from warebot.planning.navigation import AStarPathPlanner, PurePursuitFollower
from warebot.simulation.runlog import RunLog
from warebot.simulation.sighting import seen
from warebot.types import Detection, MissionState, Observation, Pose2D

FINISHED = (MissionState.DONE, MissionState.EXPLORE_EXHAUSTED)
TIME_LIMIT = 1200.0
PICKUP_MARGIN = 0.15


class TruePose:
    def __init__(self, scene: Scene) -> None:
        self._scene = scene

    def update(self, observation: Observation, grid: OccupancyGrid) -> Pose2D:
        return self._scene.robot_pose()


def run() -> None:
    robot = Supervisor()
    output = os.environ.get("WAREBOT_OUTPUT")
    try:
        ended = _mission(robot, None if output is None else Path(output))
    except Exception:
        if output is not None:
            robot.simulationQuit(1)
        raise
    if ended and output is not None:
        robot.simulationQuit(0)


def _mission(robot: Supervisor, output: Path | None) -> bool:
    config = _config()
    strategy = config.exploration.strategy
    timestep = int(robot.getBasicTimeStep())
    devices = Devices(robot, config)
    scene = Scene(robot, config, randomize="random" in sys.argv[1:])
    mission = TaskPlanner(
        _selector(config),
        scene,
        config=TaskPlannerConfig(
            pickup_distance=config.mission.pickup_distance - PICKUP_MARGIN,
            dropoff_radius=config.mission.dropoff_radius,
            max_deliveries=scene.cargo,
        ),
    )
    mapper = LidarMapper(config.map)
    pipeline = Pipeline(
        config,
        _localizer(config, scene),
        mapper,
        CameraCoverageTracker(mapper.grid.spec, config.camera, timestep / 1000),
        ColorCargoDetector.from_camera(config.camera),
        mission,
        AStarPathPlanner(config.planning),
        PurePursuitFollower(config.planning),
    )
    log = RunLog()
    print(f"autonomous run, {strategy}, {config.localization.backend}, seed {config.seed}")
    state = MissionState.EXPLORE
    delivered = 0
    ended = False
    while not ended and robot.step(timestep) != -1:
        observation = devices.observe()
        scene.update()
        snapshot = pipeline.step(observation)
        devices.drive(snapshot.command)
        pose = scene.robot_pose()
        log.update(
            observation.time,
            pose.position,
            snapshot.pose.position,
            _seen(scene, pose, snapshot.detections),
            scene.carrying,
            scene.delivered,
            scene.collisions,
        )
        if snapshot.state is not state or scene.delivered != delivered:
            state = snapshot.state
            delivered = scene.delivered
            print(f"{observation.time:7.1f} s  {state.value}, delivered {delivered}")
        ended = state in FINISHED or observation.time >= TIME_LIMIT
    if not ended:
        return False
    devices.drive(STOP)
    if output is not None:
        backend = config.localization.backend
        log.save(output, strategy, backend, config.seed, state.value, scene.cargo)
    collisions = scene.collisions
    print(
        f"finished: {state.value}, delivered {scene.delivered}, "
        f"collisions {collisions.static} static and {collisions.moving} moving"
    )
    robot.step(timestep)
    return True


def _config() -> Config:
    config = load_config()
    seed = os.environ.get("WAREBOT_SEED")
    if seed is not None:
        config = replace(config, seed=int(seed))
    strategy = os.environ.get("WAREBOT_STRATEGY")
    if strategy is not None:
        exploration = replace(config.exploration, strategy=ExplorationStrategy(strategy))
        config = replace(config, exploration=exploration)
    backend = os.environ.get("WAREBOT_LOCALIZATION")
    if backend is not None:
        localization = replace(config.localization, backend=LocalizationBackend(backend))
        config = replace(config, localization=localization)
    return config


def _localizer(config: Config, scene: Scene) -> Localizer:
    backend = config.localization.backend
    if backend is LocalizationBackend.SLAM:
        return SlamLocalizer(config.localization, config.map)
    if backend is LocalizationBackend.ODOMETRY:
        return OdometryLocalizer(config.localization)
    if backend is LocalizationBackend.GROUND_TRUTH:
        return TruePose(scene)
    raise ValueError(f"no localizer for {backend} yet")


def _selector(config: Config) -> GoalSelector:
    if config.exploration.strategy is ExplorationStrategy.LIDAR_FRONTIER:
        return LidarFrontierSelector(config.exploration)
    if config.exploration.strategy is ExplorationStrategy.CAMERA_AWARE:
        return CameraAwareGoalSelector(config.exploration)
    raise ValueError(f"no goal selector for {config.exploration.strategy}")


def _seen(scene: Scene, pose: Pose2D, detections: list[Detection]) -> set[int]:
    cargo = seen(pose, detections, scene.waiting_cargo()) if detections else set()
    if scene.carried is not None:
        cargo.add(scene.carried)
    return cargo
