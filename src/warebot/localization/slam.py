import dataclasses
import math
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from warebot.config import LocalizationConfig, MapConfig
from warebot.geometry import wrap_angle
from warebot.grid import OccupancyGrid
from warebot.localization.odometry import ORIGIN, WheelOdometry, compose
from warebot.mapping.lidar_mapper import LidarMapper
from warebot.types import LaserScan, Observation, Pose2D

SCAN_MAP_SUBDIVISION = 2
FIELD_WIDTH = 0.03
ITERATIONS = 12
MAX_STEP = np.array([0.05, 0.05, 0.05])
CONVERGED = 1e-4
PRIOR = np.diag([2.0, 2.0, 1.0])
MATCH_DISTANCE = 0.05
MIN_MATCHED = 0.3
MIN_POINTS = 30
NEAR_IGNORE = 0.6
MIN_OCCUPIED = 20
WINDOW_MARGIN = 0.4
INSERT_DISTANCE = 0.1
INSERT_TURN = 0.05
INSERT_INTERVAL = 1.0


@dataclass(frozen=True, slots=True)
class Match:
    pose: Pose2D
    matched: float
    accepted: bool


class _Field:
    def __init__(self, grid: OccupancyGrid, points: NDArray[np.float64]) -> None:
        spec = grid.spec
        low = spec.world_to_cell(*(points.min(axis=0) - WINDOW_MARGIN))
        high = spec.world_to_cell(*(points.max(axis=0) + WINDOW_MARGIN))
        row0, col0 = max(low[0], 0), max(low[1], 0)
        row1 = max(row0, min(high[0] + 1, spec.height))
        col1 = max(col0, min(high[1] + 1, spec.width))
        occupied = grid.occupied[row0:row1, col0:col1]
        first = spec.cell_to_world(row0, col0)
        self.first_centre = np.array([first.x, first.y])
        self.resolution = spec.resolution
        self.occupied = int(occupied.sum())
        if self.occupied:
            free = (~occupied).astype(np.uint8)
            cells = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            self.distance = cells.astype(np.float64) * spec.resolution
        else:
            self.distance = np.full(occupied.shape, np.inf)
        self.likelihood = np.exp(-0.5 * (self.distance / FIELD_WIDTH) ** 2)

    def sample(
        self, values: NDArray[np.float64], points: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:

        index = (points - self.first_centre) / self.resolution
        height, width = values.shape
        inside = (
            (index[:, 0] >= 0)
            & (index[:, 1] >= 0)
            & (index[:, 0] < width - 1)
            & (index[:, 1] < height - 1)
        )
        sampled = np.zeros(len(points))
        gradient = np.zeros((len(points), 2))
        if not inside.any():
            return sampled, gradient, inside
        u, v = index[inside, 0], index[inside, 1]
        col, row = np.floor(u).astype(np.intp), np.floor(v).astype(np.intp)
        du, dv = u - col, v - row
        f00 = values[row, col]
        f01 = values[row, col + 1]
        f10 = values[row + 1, col]
        f11 = values[row + 1, col + 1]
        sampled[inside] = (1 - dv) * ((1 - du) * f00 + du * f01) + dv * (
            (1 - du) * f10 + du * f11
        )
        gradient[inside, 0] = ((1 - dv) * (f01 - f00) + dv * (f11 - f10)) / self.resolution
        gradient[inside, 1] = ((1 - du) * (f10 - f00) + du * (f11 - f01)) / self.resolution
        return sampled, gradient, inside


class ScanMatcher:
    def match(self, predicted: Pose2D, scan: LaserScan, grid: OccupancyGrid) -> Match:
        rejected = Match(predicted, 0.0, False)
        local = _hits(scan)
        local = local[np.hypot(local[:, 0], local[:, 1]) >= NEAR_IGNORE]
        if len(local) < MIN_POINTS:
            return rejected
        field = _Field(grid, _transform(predicted, local))
        if field.occupied < MIN_OCCUPIED:
            return rejected

        prior = np.array([predicted.x, predicted.y, predicted.theta])
        estimate = _optimise(field, local, prior)
        if not np.isfinite(estimate).all():
            return rejected
        corrected = Pose2D(float(estimate[0]), float(estimate[1]), wrap_angle(estimate[2]))
        matched = _matched(field, local, corrected)
        worse = _score(field, local, corrected) < _score(field, local, predicted)
        if matched < MIN_MATCHED or worse:
            return Match(predicted, matched, False)
        return Match(corrected, matched, True)


class SlamLocalizer:

    def __init__(
        self, config: LocalizationConfig, map_config: MapConfig, start: Pose2D = ORIGIN
    ) -> None:
        self._odometry = WheelOdometry(config.wheel_radius, config.axle_length)
        fine = dataclasses.replace(
            map_config, resolution=map_config.resolution / SCAN_MAP_SUBDIVISION
        )
        self.scan_map = LidarMapper(fine)
        self._matcher = ScanMatcher()
        self.pose = start
        self.last_match: Match | None = None
        self._inserted: Pose2D | None = None
        self._inserted_at = -math.inf

    def update(self, observation: Observation, grid: OccupancyGrid) -> Pose2D:
        predicted = compose(self.pose, self._odometry.update(observation.wheels))
        self.last_match = self._matcher.match(predicted, observation.scan, self.scan_map.grid)
        self.pose = self.last_match.pose
        if self._due_for_insert(observation.time):
            self.scan_map.update(self.pose, observation.scan)
            self._inserted = self.pose
            self._inserted_at = observation.time
        return self.pose

    def _due_for_insert(self, time: float) -> bool:
        last = self._inserted
        if last is None or time - self._inserted_at >= INSERT_INTERVAL:
            return True
        moved = math.hypot(self.pose.x - last.x, self.pose.y - last.y)
        turned = abs(wrap_angle(self.pose.theta - last.theta))
        return moved >= INSERT_DISTANCE or turned >= INSERT_TURN


def _hits(scan: LaserScan) -> NDArray[np.float64]:
    ranges = np.asarray(scan.ranges, dtype=np.float64)
    angles = np.asarray(scan.angles, dtype=np.float64)
    hit = np.isfinite(ranges) & np.isfinite(angles)
    hit &= (ranges >= scan.range_min) & (ranges <= scan.range_max)
    return np.column_stack((ranges[hit] * np.cos(angles[hit]), ranges[hit] * np.sin(angles[hit])))


def _transform(pose: Pose2D, local: NDArray[np.float64]) -> NDArray[np.float64]:
    cos, sin = math.cos(pose.theta), math.sin(pose.theta)
    return np.column_stack(
        (
            pose.x + cos * local[:, 0] - sin * local[:, 1],
            pose.y + sin * local[:, 0] + cos * local[:, 1],
        )
    )


def _optimise(
    field: _Field, local: NDArray[np.float64], prior: NDArray[np.float64]
) -> NDArray[np.float64]:
    estimate = prior.copy()
    count = len(local)
    for _ in range(ITERATIONS):
        pose = Pose2D(*estimate)
        values, gradient, _ = field.sample(field.likelihood, _transform(pose, local))
        cos, sin = math.cos(pose.theta), math.sin(pose.theta)
        turn_x = -sin * local[:, 0] - cos * local[:, 1]
        turn_y = cos * local[:, 0] - sin * local[:, 1]
        jacobian = np.column_stack(
            (gradient[:, 0], gradient[:, 1], gradient[:, 0] * turn_x + gradient[:, 1] * turn_y)
        )
        hessian = jacobian.T @ jacobian / count + PRIOR
        offset = estimate - prior
        offset[2] = wrap_angle(offset[2])
        step = np.linalg.solve(hessian, jacobian.T @ (1 - values) / count - PRIOR @ offset)
        step = np.clip(step, -MAX_STEP, MAX_STEP)
        estimate += step
        if np.abs(step).max() < CONVERGED:
            break
    return estimate


def _score(field: _Field, local: NDArray[np.float64], pose: Pose2D) -> float:
    values, _, _ = field.sample(field.likelihood, _transform(pose, local))
    return float(values.mean())


def _matched(field: _Field, local: NDArray[np.float64], pose: Pose2D) -> float:
    distance, _, inside = field.sample(field.distance, _transform(pose, local))
    return float((inside & (distance <= MATCH_DISTANCE)).mean())
