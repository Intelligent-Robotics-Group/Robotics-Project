"""Multi-cargo task planner.

``Dispatcher`` carries one box and stops. ``TaskPlanner`` keeps going: after a
delivery it returns to exploration and looks for the next box, until either the
requested number of deliveries is reached or exploration reports that the map is
exhausted.

The class implements :class:`warebot.interfaces.Mission`, so it can be dropped
into :class:`warebot.pipeline.Pipeline` in place of the dispatcher.

"Which cargo next" is decided by the closest detection, with a short blacklist:
a box that cannot be reached or cannot be picked up after ``max_attempts``
tries is skipped, which stops the robot from driving at the same corner
forever.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral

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
    target_match_radius: float = 0.22
    target_ambiguity_margin: float = 0.07
    max_target_misses: int = 6
    max_dropoff_attempts: int = 3
    max_delivery_navigation_failures: int = 8

    def __post_init__(self) -> None:
        for name in (
            "pickup_distance",
            "dropoff_radius",
            "blacklist_radius",
            "target_match_radius",
            "target_ambiguity_margin",
        ):
            distance = getattr(self, name)
            if not math.isfinite(distance) or distance <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in (
            "max_attempts",
            "max_dropoff_attempts",
            "max_target_misses",
            "max_delivery_navigation_failures",
            "max_deliveries",
        ):
            limit = getattr(self, name)
            if name == "max_deliveries" and limit is None:
                continue
            if isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 1:
                raise ValueError(f"{name} must be a positive integer")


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
    _blacklist: list[tuple[float, float]] = field(default_factory=list)
    target_color: str | None = None
    _target_misses: int = 0
    _pickup_attempts: int = 0
    _dropoff_attempts: int = 0
    _delivery_navigation_failures: int = 0
    _exploration_goal: Waypoint | None = None
    _events: list[dict[str, str]] = field(default_factory=list)
    failure: str | None = None

    # ------------------------------------------------------------------ api --
    @property
    def state(self) -> MissionState:
        return self._state

    @property
    def delivered(self) -> int:
        return self._delivered

    @property
    def blacklisted_count(self) -> int:
        return len(self._blacklist)

    def drain_events(self) -> list[dict[str, str]]:
        events, self._events = self._events, []
        return events

    def step(
        self,
        pose: Pose2D,
        grid: OccupancyGrid,
        coverage: CoverageGrid,
        detections: list[Detection],
    ) -> Waypoint | None:
        """Advance the mission using detections from the current camera observation."""
        if self._state in (MissionState.DONE, MissionState.EXPLORE_EXHAUSTED, MissionState.FAILED):
            return None

        if self._state is MissionState.APPROACH:
            goal = self._cargo_goal
            if goal is not None and self._is_blacklisted(goal.x, goal.y):
                # The target was given up on earlier in this mission.
                self._clear_target()
                self._transition(MissionState.EXPLORE, "cargo_blacklisted")
            else:
                matched = self.match_target(pose, detections)
                if matched is None:
                    self._target_misses += 1
                    if self._target_misses >= self.config.max_target_misses:
                        self._clear_target()
                        self._transition(MissionState.EXPLORE, "visual_target_lost")
                        return None
                else:
                    self._target_misses = 0
                    self._refine_target(pose, matched)
                return self._approach(pose, visible=matched is not None)

        if self._state is MissionState.DELIVER:
            return self._deliver(pose)

        return self._explore(pose, grid, coverage, detections)

    def unreachable(self, goal: Waypoint) -> None:
        """Called by the pipeline when the planner cannot reach ``goal``."""
        expected = {
            MissionState.EXPLORE: self._exploration_goal,
            MissionState.APPROACH: self._cargo_goal,
            MissionState.DELIVER: self.dropoff_goal,
        }.get(self._state)
        if expected is None or not expected.matches_position(goal):
            return

        if self._state is MissionState.APPROACH:
            self._blacklist_goal(expected)
            self._clear_target()
            self._transition(MissionState.EXPLORE, "cargo_unreachable")
        elif self._state is MissionState.EXPLORE:
            self._exploration_goal = None
            callback = getattr(self.goal_selector, "unreachable", None)
            if callback is not None:
                callback(expected)
        elif self._state is MissionState.DELIVER:
            self._delivery_navigation_failures += 1
            if self._delivery_navigation_failures >= self.config.max_delivery_navigation_failures:
                self._fail("dropoff_unreachable")
            else:
                self._events.append(
                    {"from": "deliver", "to": "deliver", "reason": "dropoff_navigation_retry"}
                )

    def match_target(self, pose: Pose2D, detections: list[Detection]) -> Detection | None:
        """Return the unambiguous visual observation of the existing cargo target."""
        goal = self._cargo_goal
        if goal is None:
            return None

        candidates: list[tuple[float, Detection]] = []
        for detection in detections:
            if detection.color != self.target_color or not self._valid_detection(detection):
                continue
            point = pose.project(detection.bearing, detection.distance)
            offset = math.hypot(point.x - goal.x, point.y - goal.y)
            if offset <= self.config.target_match_radius:
                candidates.append((offset, detection))

        candidates.sort(key=lambda item: item[0])
        if not candidates:
            return None
        if len(candidates) > 1:
            margin = candidates[1][0] - candidates[0][0]
            if margin < self.config.target_ambiguity_margin:
                return None
        return candidates[0][1]

    # ------------------------------------------------------------- internals --
    def _explore(
        self,
        pose: Pose2D,
        grid: OccupancyGrid,
        coverage: CoverageGrid,
        detections: list[Detection],
    ) -> Waypoint | None:
        target = self._next_cargo(pose, detections)
        if target is not None:
            self._exploration_goal = None
            self._cargo_goal, self.target_color = target
            self._transition(MissionState.APPROACH, "cargo_detected")
            return self._cargo_goal

        goal = self.goal_selector.select(pose, grid, coverage)
        self._exploration_goal = goal
        if goal is None and self.goal_selector.exhausted:
            self._transition(MissionState.EXPLORE_EXHAUSTED, "no_reachable_frontier")
        return goal

    def _next_cargo(
        self, pose: Pose2D, detections: list[Detection]
    ) -> tuple[Waypoint, str] | None:
        candidates: list[tuple[float, Waypoint, str]] = []
        for detection in detections:
            if not self._valid_detection(detection):
                continue
            point = pose.project(detection.bearing, detection.distance)
            if self._is_blacklisted(point.x, point.y):
                continue
            heading = pose.theta + detection.bearing
            goal = Waypoint(point.x, point.y, heading)
            candidates.append((detection.distance, goal, detection.color))

        nearest = min(candidates, key=lambda item: item[0], default=None)
        if nearest is None:
            return None
        _, goal, color = nearest
        return goal, color

    @staticmethod
    def _valid_detection(detection: Detection) -> bool:
        return (
            math.isfinite(detection.bearing)
            and math.isfinite(detection.distance)
            and detection.distance > 0
        )

    def _refine_target(self, pose: Pose2D, detection: Detection) -> None:
        goal = self._cargo_goal
        if goal is None:
            return
        point = pose.project(detection.bearing, detection.distance)
        offset = math.hypot(point.x - goal.x, point.y - goal.y)
        # Ignore small shifts at a distance to avoid replanning for detection jitter.
        if offset >= 0.06 or detection.distance < 0.4:
            self._cargo_goal = Waypoint(point.x, point.y, pose.theta + detection.bearing)

    def _approach(self, pose: Pose2D, *, visible: bool) -> Waypoint | None:
        goal = self._cargo_goal
        if goal is None:
            self._clear_target()
            self._transition(MissionState.EXPLORE, "missing_cargo_goal")
            return None

        distance = math.hypot(goal.x - pose.x, goal.y - pose.y)
        if distance > self.config.pickup_distance:
            return goal
        if not visible:
            return None

        self._transition(MissionState.PICKUP, "within_pickup_distance")
        picked_up = self.cargo_handler.pick_up()
        if bool(picked_up) != bool(self.cargo_handler.carrying):
            return self._fail("pickup_state_mismatch")
        if picked_up:
            self._dropoff_attempts = 0
            self._delivery_navigation_failures = 0
            self._transition(MissionState.DELIVER, "pickup_succeeded")
            return self.dropoff_goal

        self._pickup_attempts += 1
        if self._pickup_attempts >= self.config.max_attempts:
            self._blacklist_goal(goal)
        self._transition(MissionState.APPROACH, "pickup_failed")
        return goal

    def _deliver(self, pose: Pose2D) -> Waypoint | None:
        distance = math.hypot(self.dropoff_goal.x - pose.x, self.dropoff_goal.y - pose.y)
        radius = self.config.dropoff_radius
        retry_floor = min(0.05, radius)
        retry_radius = max(retry_floor, radius * (0.5**self._dropoff_attempts))
        if distance > retry_radius:
            return self.dropoff_goal

        self._transition(MissionState.DROP, "within_dropoff_radius")
        dropped_off = self.cargo_handler.drop_off()
        if bool(dropped_off) == bool(self.cargo_handler.carrying):
            return self._fail("dropoff_state_mismatch")
        if not dropped_off:
            self._dropoff_attempts += 1
            if self._dropoff_attempts >= self.config.max_dropoff_attempts:
                return self._fail("dropoff_retry_limit")
            self._transition(MissionState.DELIVER, "dropoff_failed")
            return self.dropoff_goal

        self._delivered += 1
        self._clear_target()
        if self.config.max_deliveries is not None and self._delivered >= self.config.max_deliveries:
            self._transition(MissionState.DONE, "delivery_target_reached")
        else:
            self._transition(MissionState.EXPLORE, "next_cargo")
        return None

    def _transition(self, state: MissionState, reason: str) -> None:
        if state is not self._state:
            self._events.append({"from": self._state.value, "to": state.value, "reason": reason})
            self._state = state

    def _fail(self, reason: str) -> None:
        self.failure = reason
        self._transition(MissionState.FAILED, reason)

    def _clear_target(self) -> None:
        self._cargo_goal = None
        self.target_color = None
        self._target_misses = 0
        self._pickup_attempts = 0

    def _blacklist_goal(self, goal: Waypoint) -> None:
        self._blacklist.append((goal.x, goal.y))

    def _is_blacklisted(self, x: float, y: float) -> bool:
        return any(
            math.hypot(x - bx, y - by) <= self.config.blacklist_radius
            for bx, by in self._blacklist
        )
