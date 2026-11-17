import argparse
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np  # noqa: E402

from warehouse_navigation.costmap import Costmap  # noqa: E402
from warehouse_navigation.navigation_core import NavigationCore, NavState  # noqa: E402
from warehouse_navigation.occupancy_grid import OccupancyGridMap  # noqa: E402
from warehouse_navigation.transforms import Pose2D, wrap_angle  # noqa: E402

RES = 0.05
WIDTH_M, HEIGHT_M = 6.0, 4.0
START = Pose2D(0.5, 0.5, 0.0)
BOX = (4.6, 3.2)              # centre of the 0.2 m cargo box
DROP_OFF = (0.6, 3.4, math.pi)
OBSTACLE = (2.6, 0.0, 2.8, 1.6)


def build_warehouse() -> OccupancyGridMap:
    w, h = int(WIDTH_M / RES), int(HEIGHT_M / RES)
    g = np.zeros((h, w), dtype=np.int16)

    def rect(x0, y0, x1, y1, v=100):
        g[int(round(y0 / RES)):int(round(y1 / RES)), int(round(x0 / RES)):int(round(x1 / RES))] = v

    rect(0, 0, WIDTH_M, RES)
    rect(0, HEIGHT_M - RES, WIDTH_M, HEIGHT_M)
    rect(0, 0, RES, HEIGHT_M)
    rect(WIDTH_M - RES, 0, WIDTH_M, HEIGHT_M)
    rect(1.2, 2.0, 3.6, 2.4)        # shelf row
    rect(4.2, 0.6, 4.6, 2.4)        # shelf column
    rect(*OBSTACLE)                 # static obstacle (pallet) across the lower aisle
    rect(BOX[0] - 0.1, BOX[1] - 0.1, BOX[0] + 0.1, BOX[1] + 0.1)   # cargo box
    return OccupancyGridMap(g.ravel(), w, h, RES)


class OdometryModel:
    """Integrates commanded velocities with systematic scale errors and noise."""

    def __init__(self, start, linear_scale=1.0, angular_scale=1.0, noise=0.0, seed=1):
        self.pose = start
        self.ls, self.as_, self.noise = linear_scale, angular_scale, noise
        self.rng = random.Random(seed)

    def update(self, v, w, dt):
        v_odo = v * self.ls + self.rng.gauss(0.0, self.noise * abs(v))
        w_odo = w * self.as_ + self.rng.gauss(0.0, self.noise * abs(w))
        p = self.pose
        self.pose = Pose2D(p.x + v_odo * math.cos(p.yaw) * dt,
                           p.y + v_odo * math.sin(p.yaw) * dt,
                           wrap_angle(p.yaw + w_odo * dt))


def run_mission(costmap, odom_error, dt=0.05, max_time=240.0):
    core = NavigationCore()
    true_pose = START
    odom = OdometryModel(START, **odom_error)
    t = 0.0
    legs, trail = [], []
    for name, goal in [('cargo box', (BOX[0], BOX[1], None)), ('drop-off', DROP_OFF)]:
        core.set_goal(goal[0], goal[1], goal[2], t)
        t0, start_true, first = t, true_pose, len(trail)
        cpu = 0.0
        while core.active and t - t0 < max_time:
            c0 = time.perf_counter()
            out = core.step(t, odom.pose, costmap)
            cpu = max(cpu, time.perf_counter() - c0)
            trail.append((true_pose, odom.pose))
            true_pose = Pose2D(true_pose.x + out.linear * math.cos(true_pose.yaw) * dt,
                               true_pose.y + out.linear * math.sin(true_pose.yaw) * dt,
                               wrap_angle(true_pose.yaw + out.angular * dt))
            odom.update(out.linear, out.angular, dt)
            t += dt
        target = core.planned_goal or goal[:2]

        min_clear = min(costmap.distance[costmap.grid.world_to_grid(p.x, p.y)[::-1]]
                        for p, _ in trail[first:])
        legs.append(dict(
            leg=name, goal=goal, planned_goal=target, state=core.state.value,
            code=core.error_code.name, message=core.message, time=t - t0,
            start=start_true, final_true=true_pose, final_odom=odom.pose,
            odom_err=math.hypot(odom.pose.x - target[0], odom.pose.y - target[1]),
            true_err=math.hypot(true_pose.x - target[0], true_pose.y - target[1]),
            drift=math.hypot(true_pose.x - odom.pose.x, true_pose.y - odom.pose.y),
            path_len=core.last_plan.length if core.last_plan else float('nan'),
            replans=core.replans, max_step_ms=cpu * 1000, min_clearance=min_clear))
        if core.state is not NavState.SUCCEEDED:
            break
    return legs, trail


def plot(grid, costmap, runs, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(runs), figsize=(6.5 * len(runs), 4.8))
    extent = [0, grid.width * RES, 0, grid.height * RES]
    for ax, (title, (legs, trail)) in zip(np.atleast_1d(axes), runs.items()):
        shade = np.where(grid.occupied, 0.0, np.where(costmap.inflated, 0.65, 1.0))
        ax.imshow(shade, cmap='gray', origin='lower', extent=extent, vmin=0, vmax=1)
        ax.plot([p.x for p, _ in trail], [p.y for p, _ in trail], color='#1f77b4', lw=2,
                label='true path')
        ax.plot([o.x for _, o in trail], [o.y for _, o in trail], color='#ff7f0e', lw=1.2,
                ls='--', label='odometry estimate')
        ax.plot(*START[:2], 'go', ms=8, label='start')
        ax.plot(*BOX, 's', color='#8c564b', ms=9, label='cargo box (goal)')
        ax.plot(*DROP_OFF[:2], 'r*', ms=13, label='drop-off')
        ax.set_title(title)
        ax.set_aspect('equal')
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
    np.atleast_1d(axes)[0].legend(loc='lower right', fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def write_markdown(runs, path, plot_name):
    lines = ['# Kinematic simulation record (not Gazebo)', '',
             f'Generated by `tools/kinematic_demo.py` on {time.strftime("%Y-%m-%d %H:%M")}.',
             'Synthetic 6 m × 4 m warehouse, 5 cm grid, 0.175 m inflation. The robot is a '
             'perfect unicycle executing the commanded velocities at 20 Hz.', '',
             f'![trajectories]({plot_name})', '']
    for title, (legs, _) in runs.items():
        lines += [f'## {title}', '',
                  '| Leg | Start (true) | Goal → planned goal | Result | Time (s) | '
                  'Path (m) | Replans | Final error, odometry (m) | Final error, true (m) | '
                  'Min centre-to-obstacle (m) |',
                  '|---|---|---|---|---|---|---|---|---|---|']
        for leg in legs:
            g, pg, s = leg['goal'], leg['planned_goal'], leg['start']
            lines.append(
                f"| {leg['leg']} | ({s.x:.2f}, {s.y:.2f}) | ({g[0]:.2f}, {g[1]:.2f}) → "
                f"({pg[0]:.2f}, {pg[1]:.2f}) | {leg['state']} {leg['code']} | {leg['time']:.1f} | "
                f"{leg['path_len']:.2f} | {leg['replans']} | {leg['odom_err']:.3f} | "
                f"{leg['true_err']:.3f} | {_clear(leg['min_clearance'])} |")
        worst = max(leg['max_step_ms'] for leg in legs)
        lines += ['', f'Slowest control step (includes A* planning): {worst:.1f} ms.', '']
    with open(path, 'w') as f:
        f.write('\n'.join(lines))


def _clear(d):
    return '> 0.45' if math.isinf(d) else f'{d:.3f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/evidence')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    grid = build_warehouse()
    costmap = Costmap(grid)
    runs = {
        'Run A: ideal odometry': run_mission(costmap, {}),
        'Run B: drifting odometry (+2% distance, −3% rotation, 2% noise)': run_mission(
            costmap, dict(linear_scale=1.02, angular_scale=0.97, noise=0.02)),
    }
    for title, (legs, _) in runs.items():
        print(title)
        for leg in legs:
            print(f"  {leg['leg']:10s} {leg['state']:9s} {leg['code']:14s} t={leg['time']:5.1f}s "
                  f"path={leg['path_len']:.2f}m odom_err={leg['odom_err']:.3f} "
                  f"true_err={leg['true_err']:.3f} drift={leg['drift']:.3f} "
                  f"clear={_clear(leg['min_clearance'])} {leg['message']}")
    plot(grid, costmap, runs, os.path.join(args.out, 'trajectories.png'))
    write_markdown(runs, os.path.join(args.out, 'kinematic_demo.md'), 'trajectories.png')
    print(f'wrote {args.out}/kinematic_demo.md and trajectories.png')


if __name__ == '__main__':
    main()
