"""Minimal sensor-based integration adapters. These are baselines, not full SLAM."""

import math

import cv2
import numpy as np

from warebot.geometry import wrap_angle
from warebot.grid import CoverageGrid, OccupancyGrid
from warebot.types import Pose2D


class WheelOdometry:
    """Integrate measured wheel angles; never read simulator ground truth."""

    def __init__(self, config):
        self._config = config
        self._previous = None
        self.pose = Pose2D(0.0, 0.0, 0.0)

    def update(self, observation, grid):
        wheels = observation.wheels
        if not all(math.isfinite(v) for v in (wheels.left, wheels.right)):
            return self.pose
        if self._previous is not None:
            left = (wheels.left - self._previous.left) * self._config.wheel_radius
            right = (wheels.right - self._previous.right) * self._config.wheel_radius
            distance = (left + right) / 2
            angle = (right - left) / self._config.axle_length
            mid = self.pose.theta + angle / 2
            self.pose = Pose2D(
                self.pose.x + distance * math.cos(mid),
                self.pose.y + distance * math.sin(mid),
                wrap_angle(self.pose.theta + angle),
            )
        self._previous = wheels
        return self.pose


class ScanCorrectedOdometry(WheelOdometry):
    """Local scan-to-grid correction of wheel odometry; no loop closure or full SLAM."""

    def __init__(self, config, camera=None):
        super().__init__(config)
        self.horizontal_fov = camera.horizontal_fov if camera is not None else 1.085

    def update(self, observation, grid):
        pose = super().update(observation, grid)
        occupied = grid.occupied
        if np.count_nonzero(occupied) < 30:
            return pose
        scan = observation.scan
        valid = np.isfinite(scan.ranges) & np.isfinite(scan.angles)
        valid &= (scan.ranges > 0.5) & (scan.ranges < scan.range_max - 0.1)
        ranges, angles = scan.ranges[valid][::4], scan.angles[valid][::4]
        if len(ranges) < 15:
            return pose
        distance = cv2.distanceTransform((~occupied).astype(np.uint8), cv2.DIST_L2, 3)
        distance *= grid.spec.resolution

        def score(candidate):
            heading = angles + candidate.theta
            points = np.column_stack(
                (candidate.x + ranges * np.cos(heading), candidate.y + ranges * np.sin(heading))
            )
            cells = grid.spec.world_to_cells(points)
            inside = (
                (cells[:, 0] >= 0)
                & (cells[:, 0] < grid.spec.height)
                & (cells[:, 1] >= 0)
                & (cells[:, 1] < grid.spec.width)
            )
            values = np.full(len(cells), 0.3)
            values[inside] = np.minimum(distance[cells[inside, 0], cells[inside, 1]], 0.3)
            prior = 0.3 * math.hypot(candidate.x - pose.x, candidate.y - pose.y)
            prior += 0.1 * abs(candidate.theta - pose.theta)
            return float(np.mean(np.sort(values)[: max(1, round(0.85 * len(values)))])) + prior

        best, best_score = pose, score(pose)
        for dx in (-0.02, 0.0, 0.02):
            for dy in (-0.02, 0.0, 0.02):
                for da in (-0.015, 0.0, 0.015):
                    candidate = Pose2D(pose.x + dx, pose.y + dy, wrap_angle(pose.theta + da))
                    value = score(candidate)
                    if value < best_score - 0.001:
                        best, best_score = candidate, value
        self.pose = best
        if observation.image is not None:
            pad = home_pad_relative_position(observation.image, self.horizontal_fov)
            if pad is not None:
                forward, left = pad
                c, s = math.cos(best.theta), math.sin(best.theta)
                anchored = Pose2D(-c * forward + s * left, -s * forward - c * left, best.theta)
                if math.hypot(anchored.x - best.x, anchored.y - best.y) < 0.8:
                    self.pose = anchored
        return self.pose


def home_pad_relative_position(image, horizontal_fov):
    """Unproject a fully visible green floor pad, using the known 0.12 m camera height.

    The configured home pad is the map origin. This is a known visual landmark,
    not a simulator pose measurement. Clipped pads and green boxes are rejected.
    """
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array((35, 100, 40)), np.array((85, 255, 255)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    focal = width / (2 * math.tan(horizontal_fov / 2))
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, box_width, box_height = cv2.boundingRect(contour)
        if cv2.contourArea(contour) < 100 or y <= height / 2 + 2:
            continue
        if x <= 1 or x + box_width >= width - 1 or y + box_height >= height - 1:
            continue
        polygon = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        if len(polygon) != 4:
            continue
        pixels = polygon[:, 0, :].astype(float)
        depth = focal * 0.12 / (pixels[:, 1] - height / 2)
        forward = depth + 0.05
        left = (width / 2 - pixels[:, 0]) * depth / focal
        if 0.3 < forward.mean() < 2.0:
            return float(forward.mean()), float(left.mean())
    return None


class ScanMapper:
    """Log-odds ray mapping from LiDAR in the odometry frame, without loop closure."""

    def __init__(self, config):
        self.grid = OccupancyGrid.from_config(config)

    def update(self, pose, scan):
        grid = self.grid
        row, col = grid.spec.world_to_cell(pose.x, pose.y)
        free = np.zeros(grid.spec.shape, np.uint8)
        hit = np.zeros_like(free)
        for angle, measured in zip(scan.angles, scan.ranges, strict=True):
            if not math.isfinite(angle) or math.isnan(measured) or measured <= 0:
                continue
            finite = math.isfinite(measured) and scan.range_min <= measured < scan.range_max
            distance = min(float(measured), scan.range_max)
            heading = pose.theta + angle
            end_row, end_col = grid.spec.world_to_cell(
                pose.x + distance * math.cos(heading), pose.y + distance * math.sin(heading)
            )
            cv2.line(free, (col, row), (end_col, end_row), 1, 1)
            if finite and grid.spec.contains(end_row, end_col):
                hit[end_row, end_col] = 1
        # The current footprint is known free; do not let ray quantisation trap the start.
        cv2.circle(free, (col, row), 2, 1, -1)
        grid.log_odds[(free != 0) & (hit == 0)] -= 0.7
        grid.log_odds[hit != 0] += 0.9
        np.clip(grid.log_odds, -4, 4, out=grid.log_odds)
        return grid


class CameraFootprint:
    """Binary camera coverage of mapped free cells, with grid obstacle occlusion."""

    def __init__(self, spec, horizontal_fov, max_range=3.0):
        self.coverage = CoverageGrid(spec)
        self.fov = horizontal_fov
        self.max_range = max_range

    def update(self, pose, grid):
        spec = grid.spec
        # Trace rays to avoid counting space behind shelves as observed.
        for angle in np.linspace(-self.fov / 2, self.fov / 2, 81):
            heading = pose.theta + angle
            for distance in np.arange(0.1, self.max_range, spec.resolution):
                row, col = spec.world_to_cell(
                    pose.x + distance * math.cos(heading), pose.y + distance * math.sin(heading)
                )
                if not spec.contains(row, col) or grid.log_odds[row, col] > 0.62:
                    break
                if grid.log_odds[row, col] < -0.62:
                    self.coverage.detection_probability[row, col] = 1.0
        return self.coverage
