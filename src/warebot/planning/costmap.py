import math

import numpy as np

from warebot.planning.occupancy_grid import OccupancyGridMap

_EPS = 1e-9
_CELL_HALF_DIAGONAL = math.sqrt(0.5)
_SAMPLING_SLACK = 0.1


def _shifted(mask: np.ndarray, d_row: int, d_col: int) -> np.ndarray:

    out = np.zeros_like(mask)
    h, w = mask.shape
    if abs(d_row) >= h or abs(d_col) >= w:
        return out
    dst_r = slice(max(0, -d_row), h - max(0, d_row))
    src_r = slice(max(0, d_row), h - max(0, -d_row))
    dst_c = slice(max(0, -d_col), w - max(0, d_col))
    src_c = slice(max(0, d_col), w - max(0, -d_col))
    out[dst_r, dst_c] = mask[src_r, src_c]
    return out


def obstacle_distance(occupied: np.ndarray, resolution: float, max_distance: float) -> np.ndarray:

    dist = np.full(occupied.shape, np.inf)
    dist[occupied] = 0.0
    if not occupied.any():
        return dist
    r = int(math.ceil(max_distance / resolution))
    offsets = []
    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            d = math.hypot(dr, dc) * resolution
            if 0.0 < d <= max_distance + _EPS:
                offsets.append((d, dr, dc))
    for d, dr, dc in offsets:
        near = _shifted(occupied, dr, dc)
        update = near & (dist > d)
        dist[update] = d
    return dist


class Costmap:
    def __init__(
        self,
        grid: OccupancyGridMap,
        robot_radius: float = 0.105,
        safety_margin: float = 0.07,
        cost_radius: float = 0.45,
        cost_weight: float = 3.0,
        allow_unknown: bool = False,
        unknown_penalty: float = 2.0,
    ):
        if robot_radius < 0.0 or safety_margin < 0.0:
            raise ValueError("robot_radius and safety_margin must be non-negative")
        if not all(
            math.isfinite(v) and v >= 0
            for v in (robot_radius, safety_margin, cost_radius, cost_weight, unknown_penalty)
        ):
            raise ValueError("costmap distances and costs must be finite and non-negative")
        self.robot_radius = robot_radius
        self.grid = grid
        self.inflation_radius = robot_radius + safety_margin
        self.cost_radius = max(cost_radius, self.inflation_radius)
        self.allow_unknown = allow_unknown

        self.distance = obstacle_distance(grid.occupied, grid.resolution, self.cost_radius)
        self.inflated = self.distance <= self.inflation_radius + _EPS
        blocked = self.inflated.copy()
        if not allow_unknown:
            reach = robot_radius + grid.resolution * (_CELL_HALF_DIAGONAL + _SAMPLING_SLACK)
            blocked |= obstacle_distance(grid.unknown, grid.resolution, reach) <= reach + _EPS
        self.blocked = blocked

        penalty = np.zeros(grid.values.shape)
        band = ~self.inflated & (self.distance < self.cost_radius - _EPS)
        span = self.cost_radius - self.inflation_radius
        if span > 0.0 and cost_weight > 0.0:
            penalty[band] = cost_weight * (self.cost_radius - self.distance[band]) / span
        if allow_unknown:
            penalty[grid.unknown & ~self.inflated] += unknown_penalty
        self.penalty = penalty

        self.blocked_flat: list[bool] = self.blocked.ravel().tolist()
        self.penalty_flat: list[float] = self.penalty.ravel().tolist()

    @property
    def resolution(self) -> float:
        return self.grid.resolution

    def is_blocked(self, col: int, row: int) -> bool:

        if not self.grid.in_bounds(col, row):
            return True
        return bool(self.blocked[row, col])

    def is_point_blocked(self, x: float, y: float) -> bool:
        return self.is_blocked(*self.grid.world_to_grid(x, y))

    def first_blocked_on_segment(
        self, x0: float, y0: float, x1: float, y1: float
    ) -> tuple[bool, float]:

        length = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(math.ceil(length / (0.5 * self.resolution))))
        for i in range(steps + 1):
            t = i / steps
            if self.is_point_blocked(x0 + t * (x1 - x0), y0 + t * (y1 - y0)):
                return True, t * length
        return False, length

    def footprint_is_safe(self, x: float, y: float, padding: float = 0.0) -> bool:

        if not all(math.isfinite(v) for v in (x, y, padding)) or padding < 0:
            return False
        g = self.grid
        dx, dy = x - g.origin.x, y - g.origin.y
        c, s = math.cos(g.origin.yaw), math.sin(g.origin.yaw)
        gx, gy = c * dx + s * dy, -s * dx + c * dy
        radius = self.robot_radius + padding
        res = g.resolution
        if (
            gx - radius < 0
            or gy - radius < 0
            or gx + radius >= g.width * res
            or gy + radius >= g.height * res
        ):
            return False
        c0, c1 = (
            max(0, math.floor((gx - radius) / res)),
            min(g.width - 1, math.floor((gx + radius) / res)),
        )
        r0, r1 = (
            max(0, math.floor((gy - radius) / res)),
            min(g.height - 1, math.floor((gy + radius) / res)),
        )
        mask = g.occupied[r0 : r1 + 1, c0 : c1 + 1].copy()
        if not self.allow_unknown:
            mask |= g.unknown[r0 : r1 + 1, c0 : c1 + 1]
        rr, cc = np.nonzero(mask)
        if not len(rr):
            return True
        left, bottom = (cc + c0) * res, (rr + r0) * res
        dx = np.maximum(np.maximum(left - gx, gx - (left + res)), 0.0)
        dy = np.maximum(np.maximum(bottom - gy, gy - (bottom + res)), 0.0)
        return not bool(np.any(dx * dx + dy * dy <= radius * radius + 1e-12))

    def segment_is_safe(self, start, end) -> bool:

        length = math.dist(start, end)
        steps = max(1, math.ceil(length / (self.resolution * 0.2)))
        padding = length / steps / 2.0
        return all(
            self.footprint_is_safe(
                start[0] + (end[0] - start[0]) * i / steps,
                start[1] + (end[1] - start[1]) * i / steps,
                padding,
            )
            for i in range(steps + 1)
        )

    def motion_is_safe(self, pose, linear, angular, horizon=0.5) -> bool:

        if not all(math.isfinite(v) for v in (*pose, linear, angular, horizon)) or horizon <= 0:
            return False
        steps = max(
            1,
            math.ceil(abs(linear) * horizon / (self.resolution * 0.2)),
            math.ceil(horizon / 0.025),
        )
        padding = abs(linear) * horizon / steps / 2
        for i in range(steps + 1):
            t = horizon * i / steps
            if abs(angular) < 1e-9:
                x = pose.x + linear * t * math.cos(pose.yaw)
                y = pose.y + linear * t * math.sin(pose.yaw)
            else:
                x = pose.x + linear / angular * (
                    math.sin(pose.yaw + angular * t) - math.sin(pose.yaw)
                )
                y = pose.y - linear / angular * (
                    math.cos(pose.yaw + angular * t) - math.cos(pose.yaw)
                )
            if not self.footprint_is_safe(x, y, padding):
                return False
        return True

    def to_occupancy_values(self) -> np.ndarray:

        out = np.zeros(self.grid.values.shape, dtype=np.int8)
        max_pen = float(self.penalty.max()) if self.penalty.size else 0.0
        if max_pen > 0.0:
            soft = np.clip(np.rint(1 + 97 * self.penalty / max_pen), 1, 98)
            out[self.penalty > 0.0] = soft[self.penalty > 0.0].astype(np.int8)
        out[self.grid.unknown] = -1
        out[self.inflated] = 99
        out[self.grid.occupied] = 100
        return out
