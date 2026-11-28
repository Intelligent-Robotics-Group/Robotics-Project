import time

from controller import Supervisor

MAX_LAG = 0.1


class Pacer:
    def __init__(self, robot: Supervisor) -> None:
        self._robot = robot
        self._step = robot.getBasicTimeStep() / 1000
        self._factor = 1.0
        self._deadline = time.monotonic()

    def set(self, factor: float) -> None:
        self._factor = factor
        self._deadline = time.monotonic()
        faster = factor > 1.0
        self._robot.simulationSetMode(
            Supervisor.SIMULATION_MODE_FAST if faster else Supervisor.SIMULATION_MODE_REAL_TIME
        )

    def wait(self) -> None:
        if self._factor <= 1.0:
            return
        now = time.monotonic()
        self._deadline = max(self._deadline + self._step / self._factor, now - MAX_LAG)
        if self._deadline > now:
            time.sleep(self._deadline - now)
