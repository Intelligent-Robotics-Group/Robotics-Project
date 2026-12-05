"""Multi-cargo task planner.

``Dispatcher`` carries one box and stops. ``TaskPlanner`` keeps going: after a
delivery it returns to exploration and looks for the next box, until either the
requested number of deliveries is reached or exploration reports that the map is
exhausted.

The class implements :class:`warebot.interfaces.Mission`, so it can be dropped
into :class:`warebot.pipeline.Pipeline` in place of the dispatcher.

"Which cargo next" is decided by the closest box seen so far, with a short
blacklist: a box that cannot be reached or cannot be picked up after
``max_attempts`` tries is skipped, which stops the robot from driving at the
same corner forever.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from warebot.grid import CoverageGrid, OccupancyGrid
from warebot.interfaces import CargoHandler, GoalSelector
from warebot.types import Detection, MissionState, Pose2D, Waypoint

ORIGIN = Waypoint(0.0, 0.0)


@dataclass(slots=True)
class TaskPlannerConfig:
    """Tunable settings for :class:`TaskPlanner`."""

    pickup_distance: float = 0.3
    dropoff_radius: float = 0.3
    #: Deliveries before the mission is done. ``None`` means "keep going until
    #: exploration is exhausted".
    max_deliveries: int | None = None
    #: Failed approaches before a cargo position is ignored.
    max_attempts: int = 2
    #: Radius used to recognise the same cargo position again, in metres.
    blacklist_radius: float = 0.25


@dataclass
class TaskPlanner:
    """Deliver one cargo after another, then stop."""

    goal_selector: GoalSelector
    cargo_handler: CargoHandler
    dropoff_goal: Waypoint = ORIGIN
    config: TaskPlannerConfig = field(default_factory=TaskPlannerConfig)

    _state: MissionState = MissionState.EXPLORE
    _cargo_goal: Waypoint | None = None
    _delivered: int = 0
    _attempts: dict[tuple[int, int], int] = field(default_factory=dict)
    _blacklist: list[tuple[float, float]] = field(default_factory=list)
    _sighted: list[Waypoint] = field(default_factory=list)

    # ------------------------------------------------------------------ api --
    @property
    def state(self) -> MissionState:
        return self._state

    @property
    def delivered(self) -> int:
        return self._delivered

    def step(
        self,
        pose: Pose2D,
        grid: OccupancyGrid,
        coverage: CoverageGrid,
        detections: list[Detection],
    ) -> Waypoint | None:
        if self._state in (MissionState.DONE, MissionState.EXPLORE_EXHAUSTED):
            return None

        self._remember(pose, detections)

        if self._state is MissionState.APPROACH:
            goal = self._cargo_goal
            if goal is not None and self._is_blacklisted(goal.x, goal.y):
                # The target was given up on earlier in this mission.
                self._cargo_goal = None
                self._state = MissionState.EXPLORE
            else:
                return self._approach(pose)

        if self._state is MissionState.DELIVER:
            return self._deliver(pose)

        return self._explore(pose, grid, coverage)

    def unreachable(self, goal: Waypoint) -> None:
        """Called by the pipeline when the planner cannot reach ``goal``."""
        if self._state is MissionState.APPROACH:
            self._count_attempt(goal)
            if self._is_blacklisted(goal.x, goal.y):
                self._cargo_goal = None
                self._state = MissionState.EXPLORE

    # ------------------------------------------------------------- internals --
    def _explore(
        self,
        pose: Pose2D,
        grid: OccupancyGrid,
        coverage: CoverageGrid,
    ) -> Waypoint | None:
        target = self._next_cargo(pose)
        if target is not None:
            self._cargo_goal = target
            self._state = MissionState.APPROACH
            return target

        goal = self.goal_selector.select(pose, grid, coverage)
        if goal is None and self.goal_selector.exhausted:
            self._state = MissionState.EXPLORE_EXHAUSTED
        return goal

    def _remember(self, pose: Pose2D, detections: list[Detection]) -> None:
        for detection in detections:
            point = pose.project(detection.bearing, detection.distance)
            sighting = Waypoint(point.x, point.y, pose.theta + detection.bearing)
            self._forget(sighting, self.config.blacklist_radius)
            self._sighted.append(sighting)

    def _forget(self, goal: Waypoint, radius: float) -> None:
        self._sighted = [
            sighting
            for sighting in self._sighted
            if math.hypot(sighting.x - goal.x, sighting.y - goal.y) > radius
        ]

    def _next_cargo(self, pose: Pose2D) -> Waypoint | None:
        candidates = [
            sighting
            for sighting in self._sighted
            if not self._is_blacklisted(sighting.x, sighting.y)
        ]
        return min(
            candidates,
            key=lambda sighting: math.hypot(sighting.x - pose.x, sighting.y - pose.y),
            default=None,
        )

    def _approach(self, pose: Pose2D) -> Waypoint | None:
        goal = self._cargo_goal
        if goal is None:
            self._state = MissionState.EXPLORE
            return None

        distance = math.hypot(goal.x - pose.x, goal.y - pose.y)
        if distance > self.config.pickup_distance:
            return goal

        if self.cargo_handler.pick_up():
            self._forget(goal, self.config.pickup_distance)
            self._state = MissionState.DELIVER
            return self.dropoff_goal

        self._count_attempt(goal)
        return goal

    def _deliver(self, pose: Pose2D) -> Waypoint | None:
        distance = math.hypot(self.dropoff_goal.x - pose.x, self.dropoff_goal.y - pose.y)
        if distance > self.config.dropoff_radius:
            return self.dropoff_goal

        if not self.cargo_handler.drop_off():
            return self.dropoff_goal

        self._delivered += 1
        self._cargo_goal = None
        if self.config.max_deliveries is not None and self._delivered >= self.config.max_deliveries:
            self._state = MissionState.DONE
            return None

        self._state = MissionState.EXPLORE
        return None

    def _count_attempt(self, goal: Waypoint) -> None:
        cell = self.config.blacklist_radius
        key = (round(goal.x / cell), round(goal.y / cell))
        self._attempts[key] = self._attempts.get(key, 0) + 1
        if self._attempts[key] >= self.config.max_attempts:
            self._blacklist_goal(goal)

    def _blacklist_goal(self, goal: Waypoint) -> None:
        self._blacklist.append((goal.x, goal.y))

    def _is_blacklisted(self, x: float, y: float) -> bool:
        return any(
            math.hypot(x - bx, y - by) <= self.config.blacklist_radius
            for bx, by in self._blacklist
        )
