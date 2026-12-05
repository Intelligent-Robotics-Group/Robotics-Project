# Robotics-Project

Group 10, Intelligent Robotics. A TurtleBot3 Burger explores an unmapped warehouse in Webots, spots the cargo boxes using its camera and moves them to the delivery point. Plain Python, not ROS.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Webots R2025a. On macOS 27, install the R2025a nightly build since the release cannot launch there.

```sh
uv sync
uv run pytest
uv run ruff check
```

## Run

Open `worlds/mvp.wbt` in Webots and click inside the 3D view. The robot is controlled via the keyboard.

`worlds/warehouse.wbt` is a larger warehouse, 10 x 8 m, with five boxes scattered from `seed` in `config/default.toml` and one wandering obstacle that waits for the robot. Collisions are printed, static and moving counted separately.

With `WAREBOT_MODE=auto` in the environment the robot runs the whole mission in `worlds/warehouse.wbt` by itself: explore, pick up and deliver the five boxes. `WAREBOT_SEED` sets the seed. The pose comes from SLAM; `WAREBOT_LOCALIZATION` overrides `backend` in `config/default.toml` with `slam`, `odometry` (wheel odometry only) or `ground_truth` (the simulator's pose), for comparison.

| Key | |
| --- | --- |
| arrows | drive |
| 1 to 3 | speed, 3 is the maximum robot speed |
| 4 to 6 | maximum speed with the simulation sped up 1.5x, 2x or 3x |
| P | pick up the closest box if close enough |
| D | deliver it, only if on the dark square |
| R | start/stop recording |

Records are saved to `recordings/` and can be played back without Webots using `warebot.recording.load`. Every record frame has the sensor data and the true pose.

## Trials

Command `uv run python experiments/run_trials.py --seeds 0 1 2` runs the mission with each seed in minimized Webots. For each seed, the mission saves `run.csv`, `events.csv`, and `webots.log` in `results/trials/<strategy>-<localization>-<seed>/`, and collected runs are stored in `results/trials.csv`. `--localization slam odometry ground_truth` runs each seed with each localization backend; the default is `backend` in `config/default.toml`. `uv run python experiments/plot_trials.py` creates `results/trials.png`. Use the flag `--webots` to specify the location of Webots if it is not in the default location.

| Column | |
| --- | --- |
| `strategy`, `localization`, `seed` | The goal selection method, localization backend and seed of that particular run. |
| `state` | The final state of the mission. `done` means all the boxes have been delivered. `failed` means the run ended without a result. |
| `cargo` | The total number of boxes in the world. |
| `found` | The number of boxes the camera has seen or picked up. |
| `delivered` | The number of boxes that have been delivered. |
| `time_s` | Simulated time in seconds that the mission has run. |
| `distance_m` | Distance in meters the robot has driven. |
| `collisions_static` | Number of collisions with obstacles or other fixed objects. |
| `collisions_moving` | Number of collisions with the moving obstacle. |
| `position_rmse_m` | RMS position error of the robot, in meters, with respect to the true position of the robot. Zero position error means the robot is using the true position. |

## Detection calibration

Open `worlds/calibration.wbt` in Webots. The simulation moves the box to all of the distances and bearings and runs the detector on each, for every box colour and with a screen hiding part of the box. It saves each trial to `results/detection.csv`. Distances and bearings are relative to the robot.

| Column | |
| --- | --- |
| `color` | colour of the box |
| `visible_fraction` | share of the box's width the screen leaves visible |
| `nominal_distance_m`, `nominal_bearing_rad` | grid point |
| `trial` | trial number at that grid point |
| `box_distance_m`, `box_bearing_rad`, `box_yaw_rad` | where the box really was |
| `detected` | 1 if the box was detected, 0 if not |
| `detected_distance_m`, `detected_bearing_rad` | detector output, empty if not detected |
| `other_detections` | detections in the same frame that are not the box |

Run `uv run python experiments/plot_detection.py` to create images of the detection results and save to `results/detection.png` and `results/occlusion.png`.

## SLAM

`warebot.localization.slam.SlamLocalizer` estimates the pose without the simulator. Each step it moves the last pose by the wheel odometry since the previous step, then corrects it by matching the lidar scan against its own scan map, a second lidar map with 2.5 cm cells, and adds the scan to that map once the robot has moved 10 cm, turned about 3 degrees or a second has passed. The scan map clears where the lidar sees through, so the moving obstacle's old positions are not matched, and hits within 0.6 m are left out of the match because the obstacle waits close to the robot. `wheel_radius` and `axle_length` under `[localization]` are the odometry's own values, fitted to the simulator's true motion; `[robot]` is still used for driving. `position_rmse_m` in `run.csv` measures the result against the true pose.

## Notes

- Every module implements its interface from `src/warebot/interfaces.py`. Should something need to be changed in the interface, it should be done in a pull request.
- The settings are defined in `config/default.toml`.
- SI units and radians. World coordinate system origin is defined by the robot's initial pose: x-axis to the front, y-axis to the left. Since the robot initially starts on the delivery pad, it is the origin.
- Grids have `[row, col]`, i.e., `[y, x]` indexes.
- Lidar measurements are in the robot's frame of reference, therefore the angles are per ray and not uniformly spaced. Rays that hit nothing are marked as `inf`.
- The Webots lidar is rendered as four images. The last ray of each (bearings of 45 and 135 degrees on both sides) can overshoot at an edge; `devices.py` replaces such a reading with its nearer neighbour.
- Camera frames are BGR.
- Everything below `src/warebot` does not depend on Webots.
