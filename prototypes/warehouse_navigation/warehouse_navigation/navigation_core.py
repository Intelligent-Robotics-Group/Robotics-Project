import math
import json
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

from warehouse_navigation.astar import AStarPlanner, PlanResult
from warehouse_navigation.controller import ControllerParams, PurePursuitController
from warehouse_navigation.costmap import Costmap
from warehouse_navigation.status_codes import PLAN_STATUS_TO_CODE, NavErrorCode
from warehouse_navigation.transforms import Pose2D, wrap_angle

Point = Tuple[float, float]


class NavState(str, Enum):
    IDLE = 'IDLE'
    PLANNING = 'PLANNING'
    FOLLOWING = 'FOLLOWING'
    ALIGNING = 'ALIGNING'
    SUCCEEDED = 'SUCCEEDED'
    FAILED = 'FAILED'
    CANCELLED = 'CANCELLED'


ACTIVE_STATES = (NavState.PLANNING, NavState.FOLLOWING, NavState.ALIGNING)


@dataclass
class NavParams:
    xy_goal_tolerance: float = 0.10       
    yaw_goal_tolerance: float = 0.15      
    align_final_heading: bool = True      
    min_angular_speed: float = 0.25       
    pose_timeout: float = 2.0             
    map_wait_timeout: float = 10.0        
    goal_timeout: float = 0.0             
    progress_timeout: float = 15.0        
    progress_min_distance: float = 0.10   
    max_path_deviation: float = 0.35    
    replan_period: float = 0.0            
    max_replans: int = 30                
    max_linear_accel: float = 0.5        
    collision_horizon: float = 0.5       
    max_angular_accel: float = 3.0        


@dataclass
class NavOutput:
    linear: float
    angular: float
    state: NavState
    error_code: NavErrorCode
    message: str
    distance_remaining: float
    new_path: Optional[List[Point]] = None   
    state_changed: bool = False


class NavigationCore:
    def __init__(self,
                 params: Optional[NavParams] = None,
                 planner: Optional[AStarPlanner] = None,
                 controller_params: Optional[ControllerParams] = None):
        self.params = params or NavParams()
        self.planner = planner or AStarPlanner()
        self.controller_params = controller_params or ControllerParams()
        self._state = NavState.IDLE
        self._error = NavErrorCode.NONE
        self._message = 'idle'
        self._goal: Optional[Point] = None
        self._goal_yaw: Optional[float] = None
        self._planned_goal: Optional[Point] = None
        self._path: List[Point] = []
        self._controller = PurePursuitController(self.controller_params)
        self._plan_costmap: Optional[Costmap] = None
        self._checked_costmap: Optional[Costmap] = None
        self.last_plan: Optional[PlanResult] = None
        self.replans = 0
        self._v = 0.0
        self._w = 0.0
        self._last_time: Optional[float] = None
        self._goal_time = 0.0
        self._last_pose_time = 0.0
        self._last_plan_time = 0.0
        self._progress_time = 0.0
        self._best_progress = math.inf
        self._distance_remaining = math.nan


    @property
    def state(self) -> NavState:
        return self._state

    @property
    def active(self) -> bool:
        return self._state in ACTIVE_STATES

    @property
    def error_code(self) -> NavErrorCode:
        return self._error

    @property
    def message(self) -> str:
        return self._message

    @property
    def goal(self) -> Optional[Point]:
        return self._goal

    @property
    def goal_yaw(self) -> Optional[float]:
        return self._goal_yaw

    @property
    def planned_goal(self) -> Optional[Point]:
        return self._planned_goal

    @property
    def path(self) -> List[Point]:
        return list(self._path)

    # --------------------------------------------------------------- commands
    def set_goal(self, x: float, y: float, yaw: Optional[float], now: float) -> bool:
 
        self._v = self._w = 0.0
        self._last_time = now
        self._path, self._planned_goal, self.last_plan = [], None, None
        self._controller = PurePursuitController(self.controller_params)
        self._plan_costmap = self._checked_costmap = None
        self.replans = 0
        self._goal_time = self._last_pose_time = self._progress_time = now
        self._best_progress = math.inf
        self._distance_remaining = math.nan
        values = (x, y) if yaw is None else (x, y, yaw)
        if not all(math.isfinite(v) for v in values):
            self._goal = None
            self._finish(NavState.FAILED, NavErrorCode.INVALID_GOAL,
                         f'goal has non-finite values: {values}')
            return False
        self._goal, self._goal_yaw = (float(x), float(y)), yaw
        self._set_state(NavState.PLANNING, NavErrorCode.NONE, 'planning')
        return True

    def cancel(self, reason: str = 'cancelled') -> bool:
        """Stop the current goal. Returns False if nothing was active."""
        if not self.active:
            return False
        self._finish(NavState.CANCELLED, NavErrorCode.NONE, reason)
        return True


    def step(self, now: float, pose: Optional[Pose2D],
             costmap: Optional[Costmap]) -> NavOutput:

        dt = 0.0 if self._last_time is None else max(0.0, now - self._last_time)
        self._last_time = now
        before = self._state
        v = w = 0.0
        new_path = None
        if self.active:
            v, w, new_path = self._step_active(now, pose, costmap)
        if not self.active:
            v = w = 0.0
        p = self.params
        self._v = _rate_limit(self._v, v, p.max_linear_accel * dt)
        self._w = _rate_limit(self._w, w, p.max_angular_accel * dt)
        # Validate AFTER acceleration limiting, which can change curvature.
        if (self.active and pose is not None and costmap is not None
                and (self._v != 0.0 or self._w != 0.0)
                and not costmap.motion_is_safe(pose, self._v, self._w,
                                               max(p.collision_horizon, dt))):
            self._v = self._w = 0.0
            self._finish(NavState.FAILED, NavErrorCode.PATH_BLOCKED,
                         'predicted footprint collision; stopped before unsafe motion')
        return NavOutput(self._v, self._w, self._state, self._error, self._message,
                         self._distance_remaining, new_path, self._state != before)

    def _step_active(self, now, pose, costmap):
        p = self.params
        if pose is None or not all(math.isfinite(v) for v in pose):
            stale = now - self._last_pose_time
            if stale > p.pose_timeout:
                self._finish(NavState.FAILED, NavErrorCode.POSE_UNAVAILABLE,
                             f'no robot pose for {stale:.1f} s (check /odom and TF)')
            else:
                self._message = 'waiting for robot pose'
            return 0.0, 0.0, None
        self._last_pose_time = now
        if costmap is not None and not costmap.footprint_is_safe(pose.x, pose.y):
            self._finish(NavState.FAILED, NavErrorCode.START_OCCUPIED,
                         'robot footprint intersects an obstacle, unknown space or map edge')
            return 0.0, 0.0, None
        if costmap is None and self._state is not NavState.PLANNING:
            self._finish(NavState.FAILED, NavErrorCode.NO_MAP, 'map unavailable; stopped')
            return 0.0, 0.0, None

        if p.goal_timeout > 0.0 and now - self._goal_time > p.goal_timeout:
            self._finish(NavState.FAILED, NavErrorCode.GOAL_TIMEOUT,
                         f'goal not reached within {p.goal_timeout:.0f} s')
            return 0.0, 0.0, None

        if self._state is NavState.PLANNING:
            if costmap is None:
                if now - self._goal_time > p.map_wait_timeout:
                    self._finish(NavState.FAILED, NavErrorCode.NO_MAP,
                                 f'no occupancy grid received within {p.map_wait_timeout:.0f} s')
                else:
                    self._message = 'waiting for map'
                return 0.0, 0.0, None
            if self._path:   
                self.replans += 1
            routine = self._message == 'routine replan'
            if not self._plan(pose, costmap, now, reset_progress=not routine):
                return 0.0, 0.0, None
            self._set_state(NavState.FOLLOWING, NavErrorCode.NONE, 'following path')
            return 0.0, 0.0, list(self._path)

        if self._state is NavState.FOLLOWING:
            return self._follow(now, pose, costmap)
        return self._align(now, pose)


    def _plan(self, pose: Pose2D, costmap: Costmap, now: float, reset_progress: bool) -> bool:
        result = self.planner.plan(costmap, (pose.x, pose.y), self._goal)
        self.last_plan = result
        if not result.success:
            self._finish(NavState.FAILED, PLAN_STATUS_TO_CODE[result.status], result.message)
            return False
        self._path = result.path
        self._planned_goal = result.goal
        self._controller.set_path(result.path)
        self._plan_costmap = self._checked_costmap = costmap
        self._last_plan_time = now
        self._best_progress = self._controller.path_length
        self._distance_remaining = self._controller.path_length
        if reset_progress:
            self._progress_time = now
        return True

    def _follow(self, now: float, pose: Pose2D, costmap: Optional[Costmap]):
        p = self.params
        gx, gy = self._planned_goal
        if math.hypot(gx - pose.x, gy - pose.y) <= p.xy_goal_tolerance:
            self._distance_remaining = 0.0
            if p.align_final_heading and self._goal_yaw is not None:
                self._set_state(NavState.ALIGNING, NavErrorCode.NONE, 'aligning to goal heading')
                self._progress_time, self._best_progress = now, math.inf
                return self._align(now, pose)
            self._finish(NavState.SUCCEEDED, NavErrorCode.NONE, 'goal reached')
            return 0.0, 0.0, None

        ctrl = self._controller.compute(pose)
        reason = None
        if costmap is not None and costmap is not self._checked_costmap:
            self._checked_costmap = costmap
            if self._newly_blocked_ahead(costmap):
                reason = 'path ahead blocked by a map update'
        if reason is None and ctrl.cross_track_error > p.max_path_deviation:
            reason = f'{ctrl.cross_track_error:.2f} m off the path'
        routine = p.replan_period > 0.0 and now - self._last_plan_time >= p.replan_period

        if reason:
            if self.replans >= p.max_replans:
                self._finish(NavState.FAILED, NavErrorCode.PATH_BLOCKED,
                             f'gave up after {p.max_replans} replans (last: {reason})')
            else:
                # Stop now; the PLANNING branch replans on the next tick.
                self._set_state(NavState.PLANNING, NavErrorCode.NONE, f'replanning: {reason}')
            return 0.0, 0.0, None

        new_path = None
        if routine:
            # Publish a zero tick before synchronous planning on the next tick.
            self._set_state(NavState.PLANNING, NavErrorCode.NONE, 'routine replan')
            return 0.0, 0.0, None

        self._distance_remaining = ctrl.remaining
        if ctrl.remaining < self._best_progress - p.progress_min_distance:
            self._best_progress, self._progress_time = ctrl.remaining, now
        elif now - self._progress_time > p.progress_timeout:
            self._finish(NavState.FAILED, NavErrorCode.NO_PROGRESS,
                         f'no progress for {p.progress_timeout:.0f} s '
                         f'({ctrl.remaining:.2f} m still to go)')
            return 0.0, 0.0, None
        return ctrl.linear, ctrl.angular, new_path

    def _align(self, now: float, pose: Pose2D):
        p = self.params
        if math.dist((pose.x, pose.y), self._planned_goal) > p.xy_goal_tolerance:
            if self.replans >= p.max_replans:
                self._finish(NavState.FAILED, NavErrorCode.PATH_BLOCKED,
                             'position repeatedly lost during final alignment')
            else:
                self._set_state(NavState.PLANNING, NavErrorCode.NONE,
                                'position lost during final alignment; replanning')
            return 0.0, 0.0, None
        err = wrap_angle(self._goal_yaw - pose.yaw)
        if abs(err) <= p.yaw_goal_tolerance:
            self._finish(NavState.SUCCEEDED, NavErrorCode.NONE, 'goal reached')
            return 0.0, 0.0, None
        if abs(err) < self._best_progress - 0.05:
            self._best_progress, self._progress_time = abs(err), now
        elif now - self._progress_time > p.progress_timeout:
            self._finish(NavState.FAILED, NavErrorCode.NO_PROGRESS,
                         f'could not turn to the goal heading ({err:.2f} rad off)')
            return 0.0, 0.0, None
        cp = self.controller_params
        w = max(-cp.max_angular_speed, min(cp.max_angular_speed, cp.angular_gain * err))
        if abs(w) < p.min_angular_speed:
            w = math.copysign(p.min_angular_speed, err)
        return 0.0, w, None

    def _newly_blocked_ahead(self, costmap: Costmap) -> bool:
    
        step = 0.5 * costmap.resolution
        s = self._controller.progress
        end = self._controller.path_length
        while True:
            x, y = self._controller.point_at(min(s, end))
            if costmap.is_point_blocked(x, y) and not self._plan_costmap.is_point_blocked(x, y):
                return True
            if s >= end:
                return False
            s += step


    def _set_state(self, state: NavState, code: NavErrorCode, message: str) -> None:
        self._state, self._error, self._message = state, code, message

    def _finish(self, state: NavState, code: NavErrorCode, message: str) -> None:
        if state is NavState.SUCCEEDED and self.last_plan and self.last_plan.goal_adjusted:
            message += '; reached adjusted approach target, not proof of pickup; ' + self.last_plan.message
        if state is NavState.SUCCEEDED:
            message = json.dumps(dict(message=message, requested_goal=self._goal,
                                      accepted_goal=self._planned_goal,
                                      goal_adjusted=bool(self.last_plan and self.last_plan.goal_adjusted)))
        self._set_state(state, code, message)
        if state is NavState.SUCCEEDED:
            self._distance_remaining = 0.0


def _rate_limit(current: float, target: float, max_delta: float) -> float:
    if target == 0.0:
        return 0.0
    if current * target < 0.0:
        current = 0.0  # reversing direction: drop through zero first
    if abs(target) <= abs(current):
        return target
    return current + max(-max_delta, min(max_delta, target - current))
