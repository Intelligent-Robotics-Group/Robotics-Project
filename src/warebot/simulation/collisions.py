from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Collisions:
    static: int = 0
    moving: int = 0


class CollisionCounter:
    def __init__(self, pause: float = 1.0) -> None:
        self.count = 0
        self._pause = pause
        self._last: float | None = None

    def update(self, time: float, touching: bool) -> None:
        if not touching:
            return
        if self._last is None or time - self._last > self._pause:
            self.count += 1
        self._last = time
