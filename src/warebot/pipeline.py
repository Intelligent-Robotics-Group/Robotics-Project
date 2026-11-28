import math
from dataclasses import dataclass

from warebot.config import Config
from warebot.grid import CoverageGrid, OccupancyGrid
from warebot.interfaces import (
    CargoDetector,
    CoverageTracker,
    Localizer,
    Mapper,
    Mission,
    PathFollower,
    Planner,
)
from warebot.types import (
    Detection,
    MissionState,
    Observation,
    Point,
    Pose2D,
    Twist,
    Waypoint,
)

STOP = Twist(0.0, 0.0)


@dataclass(frozen=True, slots=True)
class Snapshot:
    time: float
    pose: Pose2D
    state: MissionState
    goal: Waypoint | None
    path: list[Point] | None
    detections: list[Detection]
    command: Twist


class Pipeline:
    def __init__(
        self,
        config: Config,
        localizer: Localizer,
        mapper: Mapper,
        coverage_tracker: CoverageTracker,
        detector: CargoDetector,
        mission: Mission,
        planner: Planner,
        follower: PathFollower,
    ) -> None:
        self._replan_interval = config.planning.replan_interval
        self._localizer = localizer
        self._mapper = mapper
        self._coverage_tracker = coverage_tracker
        self._detector = detector
        self._mission = mission
        self._planner = planner
        self._follower = follower
        self.grid = OccupancyGrid.from_config(config.map)
        self.coverage = CoverageGrid(self.grid.spec)
        self._goal: Waypoint | None = None
        self._path: list[Point] | None = None
        self._planned_at = -math.inf

    def step(self, observation: Observation) -> Snapshot:
        pose = self._localizer.update(observation, self.grid)
        self.grid = self._mapper.update(pose, observation.scan)
        self.coverage = self._coverage_tracker.update(pose, self.grid)
        detections = self._detect(observation)
        goal = self._mission.step(pose, self.grid, self.coverage, detections)
        command = self._navigate(observation, pose, goal)
        return Snapshot(
            time=observation.time,
            pose=pose,
            state=self._mission.state,
            goal=goal,
            path=self._path,
            detections=detections,
            command=command,
        )

    def _detect(self, observation: Observation) -> list[Detection]:
        if observation.image is None:
            return []
        return self._detector.detect(observation.image, observation.scan)

    def _navigate(self, observation: Observation, pose: Pose2D, goal: Waypoint | None) -> Twist:
        if goal is None:
            self._goal = None
            self._path = None
            return STOP
        if goal != self._goal or observation.time - self._planned_at >= self._replan_interval:
            self._goal = goal
            self._path = self._planner.plan(pose, goal, self.grid)
            self._planned_at = observation.time
            if self._path is None:
                self._mission.unreachable(goal)
        if self._path is None:
            return STOP
        return self._follower.follow(pose, self._path, observation.scan)
