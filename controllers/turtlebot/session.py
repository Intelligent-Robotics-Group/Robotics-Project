import sys
from datetime import datetime
from pathlib import Path

from controller import Supervisor

from devices import Devices
from pacer import Pacer
from scene import Scene
from teleop import HELP, Teleop
from warebot.config import load_config
from warebot.recording import Recorder

RECORDINGS = Path(__file__).resolve().parents[2] / "recordings"


def run() -> None:
    robot = Supervisor()
    config = load_config()
    timestep = int(robot.getBasicTimeStep())
    devices = Devices(robot, config)
    randomize = "random" in sys.argv[1:]
    scene = Scene(robot, config, randomize=randomize)
    teleop = Teleop(robot.getKeyboard(), timestep, config.robot.axle_length)
    pacer = Pacer(robot)
    recorder: Recorder | None = None
    collisions = scene.collisions
    print(HELP)
    if randomize:
        print(f"random world from seed {config.seed}")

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

        if scene.collisions != collisions:
            collisions = scene.collisions
            print(f"collisions: {collisions.static} static, {collisions.moving} moving")

        if keys.toggle_recording:
            if recorder is None:
                recorder = Recorder()
                print("recording")
            else:
                _finish(recorder)
                recorder = None
        if recorder is not None:
            recorder.add(observation, scene.robot_pose())
        pacer.wait()

    if recorder is not None and len(recorder):
        _finish(recorder, compress=False)


def _finish(recorder: Recorder, compress: bool = True) -> None:
    path = RECORDINGS / f"{datetime.now():%Y%m%d-%H%M%S}.npz"
    recorder.save(path, compress)
    print(f"saved {len(recorder)} frames to {path}")
