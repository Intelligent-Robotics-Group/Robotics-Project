import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

from warehouse_navigation.transforms import Pose2D, wrap_angle

Point = Tuple[float, float]


@dataclass
class ControllerParams:
    max_linear_speed: float = 0.18     # TurtleBot3 Burger hardware limit is 0.22
    min_linear_speed: float = 0.03     # floor so the robot does not stall near the goal
    max_angular_speed: float = 1.5     # Burger hardware limit is 2.84
    lookahead_distance: float = 0.30   
    rotate_in_place_angle: float = 0.75  
    angular_gain: float = 2.0          
    slowdown_distance: float = 0.40  


@dataclass
class ControlOutput:
    linear: float
    angular: float
    lookahead: Point
    heading_error: float      
    cross_track_error: float  
    remaining: float          
    rotating_in_place: bool


class PurePursuitController:


    def __init__(self, params: Optional[ControllerParams] = None):
        self.params = params or ControllerParams()
        self._path: List[Point] = []
        self._cum: List[float] = []
        self._seg = 0  
        self._s = 0.0 


    def set_path(self, path: List[Point]) -> None:
        if len(path) < 2:
            raise ValueError('path needs at least two waypoints')
        self._path = [tuple(p) for p in path]
        self._cum = [0.0]
        for a, b in zip(self._path, self._path[1:]):
            self._cum.append(self._cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        self._seg = 0
        self._s = 0.0

    @property
    def path(self) -> List[Point]:
        return self._path

    @property
    def path_length(self) -> float:
        return self._cum[-1] if self._cum else 0.0

    @property
    def progress(self) -> float:

        return self._s


    def _project(self, x: float, y: float) -> Tuple[float, float]:

        p = self._path
        window_end = self._cum[self._seg] + 3.0 * self.params.lookahead_distance + 1.0
        best_s, best_d, best_seg = self._cum[self._seg], math.inf, self._seg
        for i in range(self._seg, len(p) - 1):
            if self._cum[i] > window_end:
                break
            (ax, ay), (bx, by) = p[i], p[i + 1]
            seg_len = self._cum[i + 1] - self._cum[i]
            if seg_len < 1e-9:
                t = 0.0
            else:
                t = ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / (seg_len * seg_len)
                t = min(1.0, max(0.0, t))
            px, py = ax + t * (bx - ax), ay + t * (by - ay)
            d = math.hypot(x - px, y - py)
            if d < best_d:
                best_d, best_s, best_seg = d, self._cum[i] + t * seg_len, i
        self._seg = best_seg
        return best_s, best_d

    def point_at(self, s: float) -> Point:

        p, cum = self._path, self._cum
        if s <= 0.0:
            return p[0]
        if s >= cum[-1]:
            return p[-1]
        i = self._seg
        while i < len(p) - 2 and cum[i + 1] < s:
            i += 1
        seg_len = cum[i + 1] - cum[i]
        t = 0.0 if seg_len < 1e-9 else (s - cum[i]) / seg_len
        (ax, ay), (bx, by) = p[i], p[i + 1]
        return ax + t * (bx - ax), ay + t * (by - ay)

    def compute(self, pose: Pose2D) -> ControlOutput:
        if not self._path:
            raise RuntimeError('compute() called before set_path()')
        prm = self.params
        s, cross_track = self._project(pose.x, pose.y)
        self._s = s
        remaining = max(0.0, self.path_length - s)
        lx, ly = self.point_at(s + prm.lookahead_distance)
        ld = math.hypot(lx - pose.x, ly - pose.y)
        alpha = wrap_angle(math.atan2(ly - pose.y, lx - pose.x) - pose.yaw) if ld > 1e-6 else 0.0

        if abs(alpha) > prm.rotate_in_place_angle:
            w = _clamp(prm.angular_gain * alpha, prm.max_angular_speed)
            return ControlOutput(0.0, w, (lx, ly), alpha, cross_track, remaining, True)


        v = prm.max_linear_speed
        if prm.slowdown_distance > 0.0:
            v = min(v, prm.max_linear_speed * remaining / prm.slowdown_distance)
        v = max(v, prm.min_linear_speed)

        kappa = 2.0 * math.sin(alpha) / max(ld, 1e-3)
        w = v * kappa
        if abs(w) > prm.max_angular_speed:
            scale = prm.max_angular_speed / abs(w)
            v, w = v * scale, w * scale
        return ControlOutput(v, w, (lx, ly), alpha, cross_track, remaining, False)


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))
