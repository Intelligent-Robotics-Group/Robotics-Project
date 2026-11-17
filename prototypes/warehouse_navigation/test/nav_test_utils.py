"""Helpers shared by the unit tests: synthetic maps and a tiny kinematic robot."""

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from warehouse_navigation.costmap import Costmap
from warehouse_navigation.navigation_core import NavigationCore, NavOutput
from warehouse_navigation.occupancy_grid import OccupancyGridMap
from warehouse_navigation.transforms import Pose2D, wrap_angle


class GridBuilder:
    """Draw rectangles (in grid-frame metres) onto a blank occupancy grid."""

    def __init__(self, width_m: float, height_m: float, resolution: float = 0.05,
                 fill: int = 0, border: bool = False):
        self.resolution = resolution
        self.width = int(round(width_m / resolution))
        self.height = int(round(height_m / resolution))
        self.values = np.full((self.height, self.width), fill, dtype=np.int16)
        if border:
            self.values[0, :] = self.values[-1, :] = 100
            self.values[:, 0] = self.values[:, -1] = 100

    def rect(self, x0: float, y0: float, x1: float, y1: float, value: int = 100):
        """Fill every cell whose centre lies inside [x0, x1] × [y0, y1]."""
        res = self.resolution
        c0 = max(0, int(math.ceil(x0 / res - 0.5)))
        c1 = min(self.width - 1, int(math.floor(x1 / res - 0.5)))
        r0 = max(0, int(math.ceil(y0 / res - 0.5)))
        r1 = min(self.height - 1, int(math.floor(y1 / res - 0.5)))
        self.values[r0:r1 + 1, c0:c1 + 1] = value
        return self

    def cell(self, col: int, row: int, value: int = 100):
        self.values[row, col] = value
        return self

    def build(self, origin: Pose2D = Pose2D(0.0, 0.0, 0.0)) -> OccupancyGridMap:
        return OccupancyGridMap(self.values.ravel(), self.width, self.height,
                                self.resolution, origin)


def corridor_with_wall(gap_top: bool = True) -> OccupancyGridMap:
    """4 m × 3 m room with a wall at x = 2 m that leaves a 0.75 m gap at the top."""
    b = GridBuilder(4.0, 3.0, border=True)
    b.rect(1.95, 0.0, 2.05, 2.2)
    return b.build()


@dataclass
class SimLog:
    poses: List[Pose2D] = field(default_factory=list)
    outputs: List[NavOutput] = field(default_factory=list)
    times: List[float] = field(default_factory=list)
    time: float = 0.0

    @property
    def states(self):
        return [o.state for o in self.outputs]


def run_closed_loop(core: NavigationCore,
                    costmap: Optional[Costmap],
                    start: Pose2D,
                    dt: float = 0.05,
                    max_time: float = 120.0,
                    pose_fn: Optional[Callable[[float, Pose2D], Optional[Pose2D]]] = None,
                    costmap_fn: Optional[Callable[[float], Optional[Costmap]]] = None,
                    move_fn: Optional[Callable[[float], bool]] = None,
                    start_time: float = 0.0) -> SimLog:
    """Drive a unicycle robot with the navigator's commands until it stops being active.

    ``pose_fn(t, true_pose)`` lets a test hide or corrupt the pose the navigator sees.
    ``costmap_fn(t)`` lets a test swap the map mid-run. ``move_fn(t)`` returning
    False freezes the robot (wheels stuck).
    """
    log = SimLog()
    pose = start
    t = start_time
    while t - start_time <= max_time:
        seen = pose if pose_fn is None else pose_fn(t, pose)
        cm = costmap if costmap_fn is None else costmap_fn(t)
        out = core.step(t, seen, cm)
        log.poses.append(pose)
        log.outputs.append(out)
        log.times.append(t)
        if not core.active:
            break
        if move_fn is None or move_fn(t):
            pose = Pose2D(pose.x + out.linear * math.cos(pose.yaw) * dt,
                          pose.y + out.linear * math.sin(pose.yaw) * dt,
                          wrap_angle(pose.yaw + out.angular * dt))
        t += dt
    log.time = t - start_time
    return log
