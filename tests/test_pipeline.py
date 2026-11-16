from dataclasses import dataclass

import numpy as np
import pytest

from warebot.config import load_config
from warebot.grid import CoverageGrid, OccupancyGrid
from warebot.pipeline import STOP, Pipeline
from warebot.types import (
    Detection,
    LaserScan,
    MissionState,
    Observation,
    Point,
    Pose2D,
    Twist,
    Waypoint,
    WheelEncoders,
)

CONFIG = load_config()
POSE = Pose2D(0.5, -0.25, 0.1)
GOAL = Waypoint(2.0, 1.0)
PATH = [Point(1.0, 0.0), Point(2.0, 1.0)]
FORWARD = Twist(0.2, 0.0)
CARGO = Detection("red", 0.1, 1.5)


class FakeLocalizer:
    def __init__(self, log: list[str]) -> None:
        self.log = log

    def update(self, observation, grid):
        self.log.append("localize")
        return POSE


class FakeMapper:
    def __init__(self, log: list[str], grid: OccupancyGrid) -> None:
        self.log = log
        self.grid = grid

    def update(self, pose, scan):
        self.log.append("map")
        return self.grid


class FakeCoverageTracker:
    def __init__(self, log: list[str], coverage: CoverageGrid) -> None:
        self.log = log
        self.coverage = coverage

    def update(self, pose, grid):
        self.log.append("cover")
        return self.coverage


class FakeDetector:
    def __init__(self, log: list[str]) -> None:
        self.log = log

    def detect(self, image, scan):
        self.log.append("detect")
        return [CARGO]


class FakeMission:
    def __init__(self, log: list[str]) -> None:
        self.log = log
        self.state = MissionState.EXPLORE
        self.goal: Waypoint | None = GOAL
        self.inputs: tuple | None = None
        self.unreachable_goals: list[Waypoint] = []

    def step(self, pose, grid, coverage, detections):
        self.log.append("mission")
        self.inputs = (pose, grid, coverage, detections)
        return self.goal

    def unreachable(self, goal):
        self.unreachable_goals.append(goal)


class FakePlanner:
    def __init__(self) -> None:
        self.path: list[Point] | None = PATH
        self.calls = 0

    def plan(self, start, goal, grid):
        self.calls += 1
        return self.path


class FakeFollower:
    def __init__(self, log: list[str]) -> None:
        self.log = log

    def follow(self, pose, path, scan):
        self.log.append("follow")
        return FORWARD


@dataclass
class Rig:
    log: list[str]
    grid: OccupancyGrid
    coverage: CoverageGrid
    mission: FakeMission
    planner: FakePlanner
    pipeline: Pipeline


@pytest.fixture
def rig() -> Rig:
    log: list[str] = []
    grid = OccupancyGrid.from_config(CONFIG.map)
    coverage = CoverageGrid(grid.spec)
    mission = FakeMission(log)
    planner = FakePlanner()
    pipeline = Pipeline(
        CONFIG,
        localizer=FakeLocalizer(log),
        mapper=FakeMapper(log, grid),
        coverage_tracker=FakeCoverageTracker(log, coverage),
        detector=FakeDetector(log),
        mission=mission,
        planner=planner,
        follower=FakeFollower(log),
    )
    return Rig(log, grid, coverage, mission, planner, pipeline)


def observation(time: float = 0.0, with_image: bool = True) -> Observation:
    scan = LaserScan(
        ranges=np.full(360, 3.5, dtype=np.float32),
        angles=np.linspace(-np.pi, np.pi, 360, endpoint=False, dtype=np.float32),
        range_min=0.12,
        range_max=3.5,
    )
    image = np.zeros((240, 320, 3), dtype=np.uint8) if with_image else None
    return Observation(time, WheelEncoders(0.0, 0.0), scan, image)


def test_step_runs_modules_in_order_and_returns_the_command(rig):
    snapshot = rig.pipeline.step(observation())

    assert rig.log == ["localize", "map", "cover", "detect", "mission", "follow"]
    assert rig.mission.inputs == (POSE, rig.grid, rig.coverage, [CARGO])
    assert snapshot.pose == POSE
    assert snapshot.goal == GOAL
    assert snapshot.path == PATH
    assert snapshot.command == FORWARD


def test_detector_is_skipped_without_a_camera_frame(rig):
    snapshot = rig.pipeline.step(observation(with_image=False))

    assert "detect" not in rig.log
    assert snapshot.detections == []


def test_robot_stops_when_the_mission_has_no_goal(rig):
    rig.mission.goal = None

    snapshot = rig.pipeline.step(observation())

    assert snapshot.command == STOP
    assert rig.planner.calls == 0


def test_path_is_reused_until_the_replan_interval_passes(rig):
    interval = CONFIG.planning.replan_interval

    rig.pipeline.step(observation(0.0))
    rig.pipeline.step(observation(interval / 2))
    assert rig.planner.calls == 1

    rig.pipeline.step(observation(interval))
    assert rig.planner.calls == 2


def test_new_goal_is_planned_immediately(rig):
    rig.pipeline.step(observation(0.0))
    rig.mission.goal = Waypoint(-1.0, -1.0)

    rig.pipeline.step(observation(0.1))

    assert rig.planner.calls == 2


def test_unreachable_goal_is_reported_once_and_stops_the_robot(rig):
    rig.planner.path = None

    first = rig.pipeline.step(observation(0.0))
    second = rig.pipeline.step(observation(0.1))

    assert first.command == STOP
    assert second.command == STOP
    assert rig.mission.unreachable_goals == [GOAL]
    assert rig.planner.calls == 1
