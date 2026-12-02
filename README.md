# Robotics-Project

Group 10, Intelligent Robotics. A TurtleBot3 Burger explores an unmapped warehouse in Webots, spots the cargo boxes using its camera and moves them to the delivery point. Plain Python, not ROS.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Webots R2025a. On macOS 27, install the R2025a nightly build since the release cannot launch there.

```sh
uv sync
uv run pytest
uv run ruff check
```

When reusing an environment from another checkout, run its Python directly with this
checkout's `src` directory on `PYTHONPATH`.

## Run the detection demo

Run the commands from the repository root. For a non-default Webots installation on
Windows, set `WEBOTS_HOME` to the installation directory.

```sh
uv run python scripts/run_detection_demo.py --output artifacts/detection_demo_example
```

The demo checks for one detection of each fixture colour and writes the raw and annotated
frame, `detections.csv`, and `calibration.json`. The CSV records detection status and
robot-relative position. Add `--show` to see the simulation.

## Run an autonomous mission

```sh
uv run python scripts/run_experiment.py --scenario single --seed 0 --strategy lidar_frontier --max-time 90 --output artifacts/single_seed_0
```

Use a fresh `--output` directory for each run, or omit the option to let the launcher
create one. Add `--show --realtime` to watch the mission. For the single-box example,
check for `success: true`, `delivered: 1`, and `termination_reason: done` in `summary.json`.
The same directory contains `events.jsonl` for mission transitions and `telemetry.csv`
for poses, commands, and measurements. The `empty`, `pickup-failure`, and
`dropoff-failure` scenarios exercise the recovery paths. Use `acceptance_passed`
to check the expected outcome of those scenarios.

## Replay and compare experiments

```sh
uv run python scripts/run_detection_stress.py --output artifacts/stress
uv run python scripts/replay_detection_stress.py --input artifacts/stress --output artifacts/stress_replay --verify
uv run python scripts/run_paired_experiments.py --scenario multi_dynamic --seeds 0 1 2 --max-time 600 --output artifacts/paired
uv run python scripts/plot_comparison.py artifacts/paired/comparison.json
uv run python scripts/plot_run.py artifacts/single_seed_0
```

Replay uses the saved camera and LiDAR observations and checks the scores against the
original run. The paired runner checks the world checksum for each seed and retains
completed trials with partial deliveries. Use `comparison.json` for paired results.
The per-run summary records delivered fraction, completion time in simulation seconds,
camera coverage, collision episodes, and position RMSE. Failed runs retain their
elapsed time and have a `null` completion time.

## Interfaces and coordinates

- `ColorCargoDetector.detect(image, scan)` takes a `uint8` BGR camera frame and a
  `LaserScan`. It returns `Detection` objects with a colour, bearing, and distance.
  `detect_candidates` also provides the pixel bounding box and distance source. Pixel
  coordinates start at the top-left of the image, with x to the right and y down.
- `TaskPlanner.step(pose, grid, coverage, detections)` returns a map-frame `Waypoint`
  or `None`. The planner uses the `GoalSelector` and `CargoHandler` protocols in
  [`interfaces.py`](src/warebot/interfaces.py). The handler reports the outcome of
  `pick_up()` and `drop_off()` and exposes `carrying` for confirmation. The autonomous
  controller advances the planner on fresh camera frames.
- Detections use the current robot frame. Positive x points forward, positive y points
  left, and positive bearing turns toward the left. Distances are in metres and angles
  in radians. LiDAR supplies per-ray angles and uses `inf` for misses.
- The map origin is the robot's start position on the delivery pad. Its axes point
  forward and left from the initial heading. The planner projects detections into
  that frame. Grids are indexed `[row, col]` or `[y, x]`.
- The Webots controller reads its camera, LiDAR, and wheel encoders through `Devices`
  and uses `Scene` for virtual cargo handling. Settings are in
  [`config/default.toml`](config/default.toml).

## Known limitations

The colour thresholds depend on lighting. Range estimates assume the configured camera
geometry and use the configured box height for camera-only estimates. Edge clipping
and heavy occlusion can cause missed detections. Touching boxes of the same colour may
merge into one contour.

`camera_priority` uses the local camera-grid implementation. Coverage is a 2D proxy
over the known navigable fixture area. Position RMSE compares the local pose estimate
with Webots ground truth. Runs with moving obstacles can end with partial delivery
after navigation or drop-off retries. Check `termination_reason` and `mission_failure`
in the run summary.

## Manual control

Open `worlds/mvp.wbt` in Webots and click inside the 3D view to use keyboard controls.

| Key | |
| --- | --- |
| arrows | drive |
| 1 to 3 | speed, 3 is the maximum robot speed |
| 4 to 6 | maximum speed with the simulation sped up 1.5x, 2x or 3x |
| P | pick up the closest box if close enough |
| D | deliver it, only if on the dark square |
| R | start/stop recording |

Records are saved to `recordings/` and can be played back without Webots using `warebot.recording.load`. Every record frame has the sensor data and the true pose.

## Platform support

Webots needs an OpenGL context, so where a run can happen depends on the platform.

| Platform | Batch runs | Notes |
| --- | --- | --- |
| Windows | Yes, unattended | The launcher finds `C:\Program Files\Webots` by default and runs Webots without a visible window. |
| Linux | Yes, unattended | Run through `scripts/run_headless.sh`, which starts a virtual display with `xvfb-run` and falls back to software rendering. Needs `xvfb`, `libgl1` and the Linux build of Webots. |
| macOS | Manual only | Webots must run inside a logged-in desktop session; there is no virtual display. Launch from a terminal in that session, and expect the window to appear. |

The default installation path is resolved per platform, and `WEBOTS_HOME` overrides
it. `--minimize` is Windows-only and is not passed elsewhere. One Webots instance
uses one port, so parallel runs need distinct `--port` values.

## Notes

- Every module implements its interface from `src/warebot/interfaces.py`. Should something need to be changed in the interface, it should be done in a pull request.
- Everything below `src/warebot` does not depend on Webots.
