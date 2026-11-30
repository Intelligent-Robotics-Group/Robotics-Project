"""Capture and record one real Webots camera observation."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "controllers" / "turtlebot"))

from controller import Supervisor  # noqa: E402

from devices import Devices  # noqa: E402
from warebot.config import load_config  # noqa: E402
from warebot.perception.demo import DetectionDemo  # noqa: E402
from warebot.perception.detection import ColorCargoDetector  # noqa: E402


def capture_frame(robot, devices, demo, timestep):
    warmup_steps = 16
    frame_wait_steps = 32
    for step in range(warmup_steps + frame_wait_steps):
        if robot.step(timestep) == -1:
            break
        observation = devices.observe()
        if step >= warmup_steps and observation.image is not None:
            demo.update(observation.time, observation.image, observation.scan, save_frame=True)
            return
    raise RuntimeError("No camera frame arrived after sensor warmup")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    robot = Supervisor()
    exit_code = 1
    try:
        config = load_config()
        devices = Devices(robot, config)
        detector = ColorCargoDetector.from_camera(config.camera)
        demo = DetectionDemo(detector, args.output, show=False)
        try:
            capture_frame(robot, devices, demo, int(robot.getBasicTimeStep()))
        finally:
            demo.close()
        exit_code = 0
    finally:
        robot.simulationQuit(exit_code)


if __name__ == "__main__":
    main()
