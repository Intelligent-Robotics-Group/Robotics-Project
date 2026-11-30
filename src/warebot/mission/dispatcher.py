from __future__ import annotations

import math

from warebot.grid import CoverageGrid, OccupancyGrid
from warebot.interfaces import CargoHandler, GoalSelector
from warebot.types import Detection, MissionState, Pose2D, Waypoint

ORIGIN = Waypoint(0.0, 0.0)


class Dispatcher:
    def __init__(
        self,
        goal_selector: GoalSelector,
        cargo_handler: CargoHandler,
        dropoff_goal: Waypoint = ORIGIN,
        pickup_distance: float = 0.3,
        dropoff_radius: float = 0.3,
    ):
        self._goal_selector = goal_selector
        self._cargo_handler = cargo_handler
        self._dropoff_goal = dropoff_goal
        self._pickup_distance = pickup_distance
        self._dropoff_radius = dropoff_radius
        self._state = MissionState.EXPLORE
        self._cargo_goal: Waypoint | None = None
        self._exploration_goal: Waypoint | None = None

    @property
    def state(self) -> MissionState:
        return self._state

    def unreachable(self, goal: Waypoint) -> None:
        """Handle navigation failure for the current waypoint."""
        expected = {
            MissionState.EXPLORE: self._exploration_goal,
            MissionState.APPROACH: self._cargo_goal,
            MissionState.DELIVER: self._dropoff_goal,
        }.get(self._state)
        if expected is None or not expected.matches_position(goal):
            return

        if self._state is MissionState.EXPLORE:
            self._exploration_goal = None
            callback = getattr(self._goal_selector, "unreachable", None)
            if callback is not None:
                callback(expected)
        elif self._state is MissionState.APPROACH:
            self._cargo_goal = None
            self._state = MissionState.EXPLORE
        elif self._state is MissionState.DELIVER:
            self._state = MissionState.FAILED

    def step(
        self,
        pose: Pose2D,
        grid: OccupancyGrid,
        coverage: CoverageGrid,
        detections: list[Detection],
    ) -> Waypoint | None:
        if self._state in (
            MissionState.DONE,
            MissionState.EXPLORE_EXHAUSTED,
            MissionState.FAILED,
        ):
            return None

        if self._state is MissionState.EXPLORE:
            if not detections:
                goal = self._goal_selector.select(pose, grid, coverage)
                self._exploration_goal = goal
                if goal is None and self._goal_selector.exhausted:
                    self._state = MissionState.EXPLORE_EXHAUSTED
                return goal

            self._exploration_goal = None
            detection = min(detections, key=lambda item: item.distance)
            target = pose.project(detection.bearing, detection.distance)
            self._cargo_goal = Waypoint(
                target.x,
                target.y,
                pose.theta + detection.bearing,
            )
            self._state = MissionState.APPROACH

        if self._state is MissionState.APPROACH:
            if self._cargo_goal is None:
                return None

            distance = math.hypot(
                self._cargo_goal.x - pose.x,
                self._cargo_goal.y - pose.y,
            )
            if distance > self._pickup_distance:
                return self._cargo_goal

            self._state = MissionState.PICKUP
            if self._cargo_handler.pick_up():
                self._state = MissionState.DELIVER
                return self._dropoff_goal

            self._state = MissionState.APPROACH
            return self._cargo_goal

        if self._state is MissionState.DELIVER:
            distance = math.hypot(
                self._dropoff_goal.x - pose.x,
                self._dropoff_goal.y - pose.y,
            )
            if distance > self._dropoff_radius:
                return self._dropoff_goal

            self._state = MissionState.DROP
            if self._cargo_handler.drop_off():
                self._state = MissionState.DONE
                return None

            self._state = MissionState.DELIVER
            return self._dropoff_goal

        return None
