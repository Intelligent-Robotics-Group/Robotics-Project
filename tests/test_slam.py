import dataclasses
import math

import numpy as np
import pytest

from warebot.config import load_config
from warebot.geometry import wrap_angle
from warebot.grid import OccupancyGrid
from warebot.lidar import ray_angles
from warebot.localization import slam as slam_module
from warebot.localization.odometry import OdometryLocalizer, compose
from warebot.localization.slam import ScanMatcher, SlamLocalizer
from warebot.mapping.lidar_mapper import LidarMapper
from warebot.types import LaserScan, Observation, Pose2D, WheelEncoders

CONFIG = load_config()
ROBOT = CONFIG.robot
SMALL_MAP = dataclasses.replace(CONFIG.map, size=8.0)
FINE_MAP = dataclasses.replace(SMALL_MAP, resolution=SMALL_MAP.resolution / 2)
RANGE_MIN = 0.12
RANGE_MAX = 3.5
ANGLES = ray_angles(2 * math.pi, 360)


def rectangle(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, ...]]:
    return [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]


# Walls run through the centres of the scan map's 2.5 cm cells, so its hit
# cells are centred on the walls and the map adds no offset of its own.
CENTRE = 0.0125

# A 4.5 m x 3.5 m room with three shelves, small enough for an 8 m map.
WAREHOUSE = CENTRE + np.array(
    rectangle(-1.0, -1.0, 3.5, 2.5)
    + rectangle(1.0, 0.6, 2.0, 1.0)
    + rectangle(2.6, 1.6, 3.0, 2.1)
    + rectangle(-0.6, 1.8, -0.2, 2.2)
)
CORRIDOR = CENTRE + np.array([(-3.9, -0.6, 3.9, -0.6), (-3.9, 0.6, 3.9, 0.6)])
VIEWPOINTS = [Pose2D(0.0, 0.0, 0.0), Pose2D(2.4, 0.0, 1.0), Pose2D(2.4, 1.4, 3.0)]


def cast(pose: Pose2D, walls: np.ndarray) -> LaserScan:
    """Distance along each lidar ray to the nearest wall segment."""
    headings = pose.theta + ANGLES
    dx, dy = np.cos(headings)[:, None], np.sin(headings)[:, None]
    ex, ey = walls[:, 2] - walls[:, 0], walls[:, 3] - walls[:, 1]
    wx, wy = walls[:, 0] - pose.x, walls[:, 1] - pose.y
    denominator = dx * ey - dy * ex
    with np.errstate(divide="ignore", invalid="ignore"):
        along_ray = (wx * ey - wy * ex) / denominator
        along_wall = (wx * dy - wy * dx) / denominator
    valid = (np.abs(denominator) > 1e-12) & (along_ray > 0) & (along_wall >= 0) & (along_wall <= 1)
    ranges = np.where(valid, along_ray, np.inf).min(axis=1)
    ranges[ranges > RANGE_MAX] = np.inf
    return LaserScan(ranges.astype(np.float32), ANGLES.astype(np.float32), RANGE_MIN, RANGE_MAX)


def mapped(walls: np.ndarray, viewpoints: list[Pose2D] = VIEWPOINTS) -> OccupancyGrid:
    """A scan map of ``walls`` seen from ``viewpoints``."""
    mapper = LidarMapper(FINE_MAP)
    for pose in viewpoints:
        mapper.update(pose, cast(pose, walls))
    return mapper.grid


def errors(estimate: Pose2D, truth: Pose2D) -> tuple[float, float]:
    position = math.hypot(estimate.x - truth.x, estimate.y - truth.y)
    return position, abs(wrap_angle(estimate.theta - truth.theta))


@pytest.mark.parametrize(
    "offset",
    [(0.08, -0.06, 0.05), (-0.1, 0.0, -0.04), (0.0, 0.12, 0.0), (0.0, 0.0, 0.08)],
)
def test_match_recovers_the_pose_from_a_wrong_prediction(offset):
    truth = Pose2D(0.4, 0.2, 0.4)
    predicted = Pose2D(truth.x + offset[0], truth.y + offset[1], truth.theta + offset[2])

    match = ScanMatcher().match(predicted, cast(truth, WAREHOUSE), mapped(WAREHOUSE))

    position, heading = errors(match.pose, truth)
    assert match.accepted
    assert position < 0.02
    assert heading < 0.01


def test_match_keeps_a_correct_prediction():
    truth = Pose2D(2.3, 0.1, -2.0)

    match = ScanMatcher().match(truth, cast(truth, WAREHOUSE), mapped(WAREHOUSE))

    position, heading = errors(match.pose, truth)
    assert match.matched > 0.9
    assert position < 0.01
    assert heading < 0.005


def test_nothing_recorded_keeps_the_prediction():
    predicted = Pose2D(0.4, 0.2, 0.4)

    empty = OccupancyGrid.from_config(FINE_MAP)

    match = ScanMatcher().match(predicted, cast(predicted, WAREHOUSE), empty)

    assert not match.accepted
    assert match.pose == predicted


def test_scan_without_hits_keeps_the_prediction():
    predicted = Pose2D(0.4, 0.2, 0.4)
    nothing = LaserScan(
        np.full(len(ANGLES), np.inf, dtype=np.float32), ANGLES.astype(np.float32), 0.12, 3.5
    )

    match = ScanMatcher().match(predicted, nothing, mapped(WAREHOUSE))

    assert not match.accepted
    assert match.pose == predicted


def test_scan_of_an_unmapped_place_keeps_the_prediction():
    truth = Pose2D(0.4, 0.2, 0.4)
    one_shelf = mapped(np.array(rectangle(1.0, 0.6, 2.0, 1.0)) + CENTRE)
    predicted = Pose2D(0.45, 0.25, 0.42)

    match = ScanMatcher().match(predicted, cast(truth, WAREHOUSE), one_shelf)

    assert not match.accepted
    assert match.matched < 0.3
    assert match.pose == predicted


def test_corridor_fixes_the_cross_position_but_not_the_position_along_it():
    truth = Pose2D(0.0, 0.1, 0.0)
    predicted = Pose2D(0.06, 0.16, 0.03)
    along = [Pose2D(x, 0.0, 0.0) for x in np.arange(-1.0, 1.01, 0.1)]

    match = ScanMatcher().match(predicted, cast(truth, CORRIDOR), mapped(CORRIDOR, along))

    assert match.accepted
    assert match.pose.y == pytest.approx(truth.y, abs=0.01)
    assert match.pose.theta == pytest.approx(truth.theta, abs=0.005)
    assert match.pose.x == pytest.approx(predicted.x, abs=0.01)


def test_an_obstacle_that_moved_away_is_no_longer_matched():
    # The scan map clears the cells the lidar now sees through, so the place an
    # obstacle stood stops pulling the match once it has gone.
    origin = Pose2D(0.0, 0.0, 0.0)
    obstacle = np.vstack((WAREHOUSE, np.array(rectangle(0.9, -0.9, 1.5, -0.1)) + CENTRE))
    with_obstacle = cast(origin, obstacle)
    on_obstacle = with_obstacle.ranges < cast(origin, WAREHOUSE).ranges - 0.05
    obstacle_only = LaserScan(
        np.where(on_obstacle, with_obstacle.ranges, np.inf).astype(np.float32),
        with_obstacle.angles,
        RANGE_MIN,
        RANGE_MAX,
    )
    assert on_obstacle.sum() >= 30
    assert with_obstacle.ranges[on_obstacle].min() > slam_module.NEAR_IGNORE
    mapper = LidarMapper(FINE_MAP)
    mapper.update(origin, with_obstacle)
    assert ScanMatcher().match(origin, obstacle_only, mapper.grid).matched > 0.9

    nearby = [Pose2D(0.0, 0.0, 0.0), Pose2D(-0.1, 0.1, 0.05), Pose2D(-0.1, -0.1, -0.05)]
    for _ in range(3):
        for pose in nearby:
            mapper.update(pose, cast(pose, WAREHOUSE))

    assert ScanMatcher().match(origin, obstacle_only, mapper.grid).matched < 0.3


def test_hits_close_to_the_robot_are_not_matched():
    # Only a nearby object is in view, so nothing is left to match.
    origin = Pose2D(0.0, 0.0, 0.0)
    near = np.array(rectangle(0.3, -0.2, 0.5, 0.2)) + CENTRE
    scan = cast(origin, near)
    assert np.isfinite(scan.ranges).sum() >= 30

    match = ScanMatcher().match(origin, scan, mapped(near, [origin]))

    assert not match.accepted
    assert match.matched == 0.0


class Robot:
    """A differential-drive robot with perfect wheels, driven around waypoints."""

    def __init__(self) -> None:
        self.pose = Pose2D(0.0, 0.0, 0.0)
        self.left = 0.0
        self.right = 0.0

    def drive(self, goal: tuple[float, float], step: float) -> bool:
        dx, dy = goal[0] - self.pose.x, goal[1] - self.pose.y
        if math.hypot(dx, dy) < 0.05:
            return True
        error = wrap_angle(math.atan2(dy, dx) - self.pose.theta)
        linear = 0.0 if abs(error) > 0.3 else 0.2
        angular = max(-2.0, min(2.0, 3.0 * error))
        offset = angular * ROBOT.axle_length / 2
        left = (linear - offset) / ROBOT.wheel_radius * step
        right = (linear + offset) / ROBOT.wheel_radius * step
        self.left += left
        self.right += right
        travelled = (left + right) / 2 * ROBOT.wheel_radius
        turned = (right - left) * ROBOT.wheel_radius / ROBOT.axle_length
        chord = travelled if abs(turned) < 1e-9 else 2 * travelled / turned * math.sin(turned / 2)
        motion = Pose2D(chord * math.cos(turned / 2), chord * math.sin(turned / 2), turned)
        self.pose = compose(self.pose, motion)
        return False


def test_slam_corrects_odometry_drift_while_it_maps():
    # The localisers believe the wheels are 2 % larger and the axle 5 % longer
    # than they are, so dead reckoning drifts in both distance and heading.
    wrong = dataclasses.replace(
        CONFIG.localization,
        wheel_radius=ROBOT.wheel_radius * 1.02,
        axle_length=ROBOT.axle_length * 1.05,
    )
    slam = SlamLocalizer(wrong, SMALL_MAP)
    odometry = OdometryLocalizer(wrong)
    mapper = LidarMapper(SMALL_MAP)
    grid = mapper.grid
    robot = Robot()
    waypoints = [(2.6, 0.0), (2.6, 1.4), (0.3, 1.4), (0.0, 0.0), (2.6, 0.0)]
    slam_errors, odometry_errors = [], []

    for goal in waypoints:
        for _ in range(2000):
            if robot.drive(goal, step=0.064):
                break
            scan = cast(robot.pose, WAREHOUSE)
            observation = Observation(0.0, WheelEncoders(robot.left, robot.right), scan)
            pose = slam.update(observation, grid)
            grid = mapper.update(pose, scan)
            slam_errors.append(errors(pose, robot.pose))
            odometry_errors.append(errors(odometry.update(observation, grid), robot.pose))

    assert max(position for position, _ in slam_errors) < 0.03
    assert max(heading for _, heading in slam_errors) < 0.01
    assert max(position for position, _ in odometry_errors) > 0.2


@pytest.mark.parametrize("interval, cleared", [(1.0, True), (math.inf, False)])
def test_an_obstacle_that_leaves_while_the_robot_waits_is_cleared(monkeypatch, interval, cleared):
    monkeypatch.setattr(slam_module, "INSERT_INTERVAL", interval)
    slam = SlamLocalizer(CONFIG.localization, SMALL_MAP)
    origin = Pose2D(0.0, 0.0, 0.0)
    obstacle = np.vstack((WAREHOUSE, np.array(rectangle(0.5, -0.4, 0.9, 0.0)) + CENTRE))
    spec = slam.scan_map.grid.spec
    low = spec.world_to_cell(0.45, -0.45)
    high = spec.world_to_cell(0.95, 0.05)

    def obstacle_cells() -> int:
        return int(slam.scan_map.grid.occupied[low[0] : high[0] + 1, low[1] : high[1] + 1].sum())

    steps = 0
    for walls, count in ((obstacle, 10), (WAREHOUSE, 100)):
        for _ in range(count):
            scan = cast(origin, walls)
            slam.update(Observation(steps * 0.032, WheelEncoders(0.0, 0.0), scan), None)
            steps += 1
        if walls is obstacle:
            assert obstacle_cells() > 0

    assert (obstacle_cells() == 0) is cleared
