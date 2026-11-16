from collections.abc import Iterator
from dataclasses import dataclass

from controller import Keyboard

from warebot.types import Twist


@dataclass(frozen=True, slots=True)
class Level:
    speed: float
    pace: float


LEVELS = (
    Level(0.08, 1.0),
    Level(0.13, 1.0),
    Level(0.22, 1.0),
    Level(0.22, 1.5),
    Level(0.22, 2.0),
    Level(0.22, 3.0),
)
DEFAULT_LEVEL = 3
SPIN_RATE_PER_SPEED = 5.0
ARC_RATE_PER_SPEED = 3.2
RAMP_TIME = 0.2
MAX_SIMULTANEOUS_KEYS = 7

HELP = "arrows: drive   1-6: speed   P: pick up   D: drop off   R: start or stop recording"


@dataclass(frozen=True, slots=True)
class Input:
    command: Twist
    pick_up: bool
    drop_off: bool
    toggle_recording: bool
    level: int | None


class Teleop:
    def __init__(self, keyboard: Keyboard, timestep: int, axle_length: float) -> None:
        self._keyboard = keyboard
        self._keyboard.enable(timestep)
        self._interval = timestep / 1000
        self._half_axle = axle_length / 2
        self._held: set[int] = set()
        self._level = DEFAULT_LEVEL
        self._command = Twist(0.0, 0.0)

    @property
    def level(self) -> Level:
        return LEVELS[self._level - 1]

    def poll(self) -> Input:
        held = {key & Keyboard.KEY for key in self._keys()}
        pressed = held - self._held
        self._held = held

        level = next((n for n in range(1, len(LEVELS) + 1) if ord(str(n)) in pressed), None)
        if level is not None:
            self._level = level

        speed = self.level.speed
        target = self._target(held, speed)
        ramp = self._interval / RAMP_TIME
        self._command = Twist(
            _approach(self._command.linear, target.linear, speed * ramp),
            _approach(self._command.angular, target.angular, speed * SPIN_RATE_PER_SPEED * ramp),
        )
        return Input(
            command=self._command,
            pick_up=ord("P") in pressed,
            drop_off=ord("D") in pressed,
            toggle_recording=ord("R") in pressed,
            level=level,
        )

    def _target(self, held: set[int], speed: float) -> Twist:
        throttle = (Keyboard.UP in held) - (Keyboard.DOWN in held)
        steer = (Keyboard.LEFT in held) - (Keyboard.RIGHT in held)
        if throttle == 0:
            return Twist(0.0, steer * speed * SPIN_RATE_PER_SPEED)
        turn_rate = steer * speed * ARC_RATE_PER_SPEED
        linear = speed - abs(turn_rate) * self._half_axle
        return Twist(throttle * linear, turn_rate)

    def _keys(self) -> Iterator[int]:
        for _ in range(MAX_SIMULTANEOUS_KEYS):
            key = self._keyboard.getKey()
            if key == -1:
                return
            yield key


def _approach(value: float, target: float, step: float) -> float:
    return value + max(-step, min(step, target - value))
