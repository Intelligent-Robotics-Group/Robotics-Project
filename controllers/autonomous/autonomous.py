"""Sensor-driven local integration harness with ground truth isolated to evaluation."""

import argparse
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "controllers/turtlebot")]

from controller import Supervisor  # noqa: E402

from devices import Devices  # noqa: E402
from scene import Scene  # noqa: E402
from warebot.config import load_config  # noqa: E402
from warebot.experiments import obstacle_position  # noqa: E402
from warebot.exploration.camera_coverage import CameraCoverageSelector  # noqa: E402
from warebot.exploration.lidar_frontier import LidarFrontierSelector  # noqa: E402
from warebot.integration import CameraFootprint, ScanCorrectedOdometry, ScanMapper  # noqa: E402
from warebot.metrics import RunMetrics  # noqa: E402
from warebot.mission.task_planner import TaskPlanner, TaskPlannerConfig  # noqa: E402
from warebot.perception.demo import DetectionDemo  # noqa: E402
from warebot.perception.detection import ColorCargoDetector  # noqa: E402
from warebot.pipeline import STOP, Pipeline  # noqa: E402
from warebot.planning.navigation import AStarPathPlanner, PurePursuitFollower  # noqa: E402
from warebot.types import MissionState, Twist  # noqa: E402

TERMINAL_STATES = (MissionState.DONE, MissionState.EXPLORE_EXHAUSTED, MissionState.FAILED)


class CargoAdapter:
    def __init__(self, scene, fault):
        self.scene, self.fault = scene, fault

    @property
    def carrying(self):
        return self.scene.carrying

    def pick_up(self):
        return False if self.fault == "pickup-failure" else self.scene.pick_up()

    def drop_off(self):
        return False if self.fault == "dropoff-failure" else self.scene.drop_off()


def evaluation_mask(spec, metadata):
    """Known fixture geometry is used ONLY as the coverage metric denominator."""
    rows, cols = np.indices(spec.shape)
    x = spec.origin.x + (cols + 0.5) * spec.resolution - 2.4
    y = spec.origin.y + (rows + 0.5) * spec.resolution - 1.4
    free = (abs(x) < 2.85) & (abs(y) < 1.85)
    for cx, cy, width, height in metadata["obstacles_world"]:
        free &= ~((abs(x - cx) < width / 2 + 0.105) & (abs(y - cy) < height / 2 + 0.105))
    return free


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads(args.config.read_text(encoding="utf-8"))
    robot = Supervisor()
    config = load_config()
    # Coarser integration grid; keep the team's default configuration untouched.
    config = replace(
        config,
        map=replace(config.map, size=14.0, resolution=0.05),
        planning=replace(config.planning, goal_tolerance=0.03),
    )
    timestep = int(robot.getBasicTimeStep())
    devices = Devices(robot, config)
    scene = Scene(robot, config.mission)
    body = robot.getSelf()
    body.enableContactPointsTracking(timestep, True)
    target = max(1, len(metadata["cargo_positions_world"]))
    detector = ColorCargoDetector.from_camera(config.camera)
    mapper = ScanMapper(config.map)
    coverage = CameraFootprint(mapper.grid.spec, config.camera.horizontal_fov)
    selector = (
        CameraCoverageSelector(config.exploration, config.planning)
        if metadata["strategy"] == "camera_priority"
        else LidarFrontierSelector(config.exploration)
    )
    moving_config = metadata.get("moving_obstacle")
    moving_node = robot.getFromDef("MOVING_OBSTACLE") if moving_config else None
    mission = TaskPlanner(
        selector,
        CargoAdapter(scene, metadata["scenario"]),
        config=TaskPlannerConfig(
            pickup_distance=0.25,
            dropoff_radius=0.25,
            max_deliveries=target,
        ),
    )
    pipeline = Pipeline(
        config,
        ScanCorrectedOdometry(config.robot, config.camera),
        mapper,
        coverage,
        detector,
        mission,
        AStarPathPlanner(config.planning),
        PurePursuitFollower(config.planning),
    )
    metrics = RunMetrics(args.output, target)
    demo = DetectionDemo(detector, args.output / "detection")
    reference_free = evaluation_mask(mapper.grid.spec, metadata)
    metadata["effective_config"] = asdict(config)
    metadata["integration_localization"] = (
        "wheel odometry + local scan-to-grid + known green home pad"
    )
    metadata["mission_config"] = asdict(mission.config)
    metadata["coverage_definition"] = (
        "2D mapped-free camera FOV proxy / known fixture navigable floor"
    )
    reason = "simulation_closed"
    last_progress, progress_pose = 0.0, None
    with (
        (args.output / "events.jsonl").open("w", encoding="utf-8") as events,
        (args.output / "obstacle_motion.jsonl").open("w", encoding="utf-8") as motion_log,
    ):
        while robot.step(timestep) != -1:
            if moving_node is not None:
                position = obstacle_position(robot.getTime(), moving_config)
                moving_node.getField("translation").setSFVec3f(list(position))
            scene.update()
            observation = devices.observe()
            # Only fresh camera frames count toward the mission's target-loss limit.
            if observation.image is None:
                continue
            if moving_node is not None:
                motion_log.write(
                    json.dumps({"time_s": observation.time, "position_world": list(position)})
                    + "\n"
                )
            snapshot = pipeline.step(observation)
            # A short initial sensor sweep is interrupted immediately when cargo is found.
            if observation.time < 7.5 and mission.state is MissionState.EXPLORE:
                snapshot = replace(snapshot, command=Twist(0.0, 0.85))
            if getattr(selector, "sweeping", False) and mission.state is MissionState.EXPLORE:
                snapshot = replace(snapshot, command=Twist(0.0, 0.85))
            if mission.state is MissionState.APPROACH:
                # Close-range visual servoing closes the gap left by inflated A* goals.
                target_detection = mission.match_target(snapshot.pose, snapshot.detections)
                if target_detection is not None and target_detection.distance < 0.65:
                    bearing = target_detection.bearing
                    forward = (
                        0.08 if abs(bearing) < 0.45 and target_detection.distance > 0.20 else 0.0
                    )
                    cone = abs(observation.scan.angles) < 0.25
                    if np.any(observation.scan.ranges[cone] < 0.17):
                        forward = 0.0
                    snapshot = replace(
                        snapshot, command=Twist(forward, max(-0.8, min(0.8, 2 * bearing)))
                    )
            # Shared sensor-only emergency stop, including moving obstacles.
            front = np.abs(observation.scan.angles) < 0.35
            if snapshot.command.linear > 0 and np.any(observation.scan.ranges[front] < 0.22):
                snapshot = replace(snapshot, command=Twist(0.0, snapshot.command.angular))
            pose = snapshot.pose
            if (
                progress_pose is None
                or math.hypot(pose.x - progress_pose.x, pose.y - progress_pose.y) > 0.03
                or abs(pose.theta - progress_pose.theta) > 0.12
            ):
                last_progress, progress_pose = observation.time, pose
            elif snapshot.goal is not None and observation.time - last_progress > 8.0:
                mission.unreachable(snapshot.goal)
                last_progress = observation.time

            terminal = mission.state in TERMINAL_STATES
            if snapshot.state is not mission.state or terminal:
                snapshot = replace(
                    snapshot, state=mission.state, command=STOP if terminal else snapshot.command
                )
            devices.drive(snapshot.command)
            demo.update(observation.time, observation.image, observation.scan)
            for event in mission.drain_events():
                record = {"time_s": observation.time, **event}
                events.write(json.dumps(record) + "\n")
                events.flush()
                print(record, flush=True)
            fraction = float(
                np.count_nonzero(pipeline.coverage.inspected(0.9) & reference_free)
                / max(1, np.count_nonzero(reference_free))
            )
            contact = any(point.point[2] > 0.03 for point in body.getContactPoints(True))
            # The navigation pipeline has no reference to scene.robot_pose or fixture geometry.
            metrics.update(snapshot, scene.robot_pose(), scene.delivered, contact, fraction)
            if terminal:
                reason = mission.state.value
                break
            if (
                metadata["scenario"] == "pickup-failure"
                and mission.blacklisted_count
                and mission.state is MissionState.EXPLORE
            ):
                reason = "pickup_fault_recovered_to_exploration"
                break
            if observation.time >= metadata["max_time_s"]:
                reason = "time_limit"
                break
    devices.drive(STOP)
    demo.close()
    result = metrics.finish(reason=reason, metadata=metadata)
    fault = metadata["scenario"]
    accepted = result["success"]
    if fault == "empty":
        accepted = reason == "explore_exhausted" and scene.delivered == 0
    elif fault == "pickup-failure":
        accepted = reason == "pickup_fault_recovered_to_exploration" and scene.delivered == 0
    elif fault == "dropoff-failure":
        accepted = (
            reason == "failed" and mission.failure == "dropoff_retry_limit" and scene.delivered == 0
        )
    result["acceptance_passed"] = bool(accepted)
    result["mission_failure"] = mission.failure
    result["camera_inspection_goals"] = getattr(selector, "inspection_goals", 0)
    result["camera_sweeps"] = getattr(selector, "sweeps", 0)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(
        args.output / "grids.npz",
        log_odds=pipeline.grid.log_odds,
        camera_coverage=pipeline.coverage.detection_probability,
    )
    print(f"ACCEPTANCE: {'PASS' if accepted else 'FAIL'}; reason={reason}", flush=True)
    robot.simulationQuit(0 if accepted else 1)


if __name__ == "__main__":
    main()
