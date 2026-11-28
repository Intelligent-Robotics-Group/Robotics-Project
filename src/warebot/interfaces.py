from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from warebot.grid import CoverageGrid, OccupancyGrid
from warebot.types import (
    Detection,
    LaserScan,
    MissionState,
    Observation,
    Point,
    Pose2D,
    Twist,
    Waypoint,
)


class Localizer(Protocol):
    def update(self, observation: Observation, grid: OccupancyGrid) -> Pose2D: ...


class Mapper(Protocol):
    def update(self, pose: Pose2D, scan: LaserScan) -> OccupancyGrid: ...


class CoverageTracker(Protocol):
    def update(self, pose: Pose2D, grid: OccupancyGrid) -> CoverageGrid: ...


class GoalSelector(Protocol):
    @property
    def exhausted(self) -> bool: ...

    def select(
        self, pose: Pose2D, grid: OccupancyGrid, coverage: CoverageGrid
    ) -> Waypoint | None: ...


class Planner(Protocol):
    def plan(self, start: Pose2D, goal: Waypoint, grid: OccupancyGrid) -> list[Point] | None: ...


class PathFollower(Protocol):
    def follow(self, pose: Pose2D, path: list[Point], scan: LaserScan) -> Twist: ...


class CargoDetector(Protocol):
    def detect(self, image: NDArray[np.uint8], scan: LaserScan) -> list[Detection]: ...


class CargoHandler(Protocol):
    @property
    def carrying(self) -> bool: ...

    def pick_up(self) -> bool: ...

    def drop_off(self) -> bool: ...


class Mission(Protocol):
    @property
    def state(self) -> MissionState: ...

    def step(
        self,
        pose: Pose2D,
        grid: OccupancyGrid,
        coverage: CoverageGrid,
        detections: list[Detection],
    ) -> Waypoint | None: ...

    def unreachable(self, goal: Waypoint) -> None: ...
