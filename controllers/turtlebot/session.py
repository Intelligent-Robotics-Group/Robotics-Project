from datetime import datetime
from pathlib import Path

from controller import Supervisor

from devices import Devices
from pacer import Pacer
from scene import Scene
from teleop import HELP, Teleop
from warebot.config import load_config
from warebot.recording import Frame, save

RECORDINGS = Path(__file__).resolve().parents[2] / "recordings"


def run() -> None:
    robot = Supervisor()
    config = load_config()
    timestep = int(robot.getBasicTimeStep())
    devices = Devices(robot, config)
    scene = Scene(robot, config.mission)
    teleop = Teleop(robot.getKeyboard(), timestep, config.robot.axle_length)
    pacer = Pacer(robot)
    frames: list[Frame] | None = None
    print(HELP)

    while robot.step(timestep) != -1:
        observation = devices.observe()
        scene.update()
        keys = teleop.poll()
        devices.drive(keys.command)

        if keys.level is not None:
            level = teleop.level
            pacer.set(level.pace)
            print(f"speed {keys.level}: {level.speed:.2f} m/s, simulation at {level.pace:g}x")
        if keys.pick_up:
            print("picked up" if scene.pick_up() else "no cargo within reach")
        if keys.drop_off:
            print("dropped off" if scene.drop_off() else "not at the drop-off point")

        if keys.toggle_recording:
            if frames is None:
                frames = []
                print("recording")
            else:
                path = RECORDINGS / f"{datetime.now():%Y%m%d-%H%M%S}.npz"
                save(path, frames)
                print(f"saved {len(frames)} frames to {path}")
                frames = None
        if frames is not None:
            frames.append(Frame(observation, scene.robot_pose()))
        pacer.wait()
