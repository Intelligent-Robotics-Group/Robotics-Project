# Group 10 Robotics Project Handover

Intelligent Robotics, University of Birmingham. The project runs a TurtleBot3
Burger in Webots. The robot explores the arena, detects coloured cargo boxes,
picks them up through the simulator interface and returns them to the delivery pad.
Xiaotong Geng's Vision & Experiments work covers detection, the mission state
machine, task selection, and experimental evaluation.

## Checkout and verification

This handover describes the local rebuild on `xiaotong/demo`, based on `f350a28`.
The base includes the group’s earlier task-planner merge, navigation, device and
scene interfaces, and manual control. The later implementation and verification
work is present as local working-tree changes. Review and integration into the
team's `develop` branch are pending.

The local check passed **232 tests** and Ruff. The detection demo and single-box
mission were also run after the English [README](README.md) was updated. The
recorded runs used Windows, Python 3.12.16, NumPy 2.5.5, OpenCV 5.0.0.93, and
Matplotlib 3.11.2. The project targets Webots R2025a.

Xiaotong carried out the staged local reproduction, captured the experimental
outputs, and generated the figures. AI assistance was used to prepare code and
test patches, troubleshooting steps, and documentation.

## Implementation and interfaces

| Area | What the rebuild provides | Code entry points |
| --- | --- | --- |
| Cargo detection | HSV thresholds for red, green, blue, and yellow. Frame validation and contour filtering. Nearby separate contours stay distinct. Range uses a matching LiDAR return when available and the configured box height for camera-only estimation. | [Detector](src/warebot/perception/detection.py), [display and CSV logging](src/warebot/perception/demo.py), [frame scoring](src/warebot/perception/evaluation.py) |
| Mission and recovery | Selection of the nearest eligible cargo, association by colour and position, fresh visual confirmation for pickup, and bounded recovery from failed pickup, drop-off, or navigation. Stale waypoint failures are checked against the active goal. | [Task planner](src/warebot/mission/task_planner.py), [dispatcher](src/warebot/mission/dispatcher.py), [mission interfaces](src/warebot/interfaces.py) |
| Webots integration | A single-frame detection demo, a stress fixture, and an autonomous controller. The autonomous harness uses the group navigation pipeline and virtual cargo handler with local mapping, pose and camera-coverage adapters. | [Detection world](worlds/detection_demo.wbt), [autonomous controller](controllers/autonomous/autonomous.py), [pipeline](src/warebot/pipeline.py), [local integration](src/warebot/integration.py), [Webots launcher](scripts/webots_runner.py) |
| Exploration comparison | The group LiDAR frontier selector and a local camera-grid selector. Generated worlds use a fixed seed for cargo placement and obstacle motion. | [LiDAR selector](src/warebot/exploration/lidar_frontier.py), [camera selector](src/warebot/exploration/camera_coverage.py), [scenario launcher](scripts/run_experiment.py), [paired runner](scripts/run_paired_experiments.py) |
| Metrics and figures | Per-run logs, compatible-run aggregation, paired trial checks, trajectory and diagnostic plots, and a comparison of cargo retrieval and collisions. | [Metrics](src/warebot/metrics.py), [pairing and source checks](src/warebot/experiments.py), [trajectory plots](scripts/plot_run.py), [comparison plots](scripts/plot_comparison.py) |

- The detector receives an unsigned 8-bit BGR frame and a `LaserScan`. The
  planner consumes `Detection` records with colour, bearing in radians, and range
  in metres. The demo CSV adds a detection flag, robot-relative x and y,
  bounding-box pixels, and the range source.
- In the robot frame, x points forward, y points left, and positive bearing
  turns left. LiDAR supplies a bearing per ray and uses infinity for a miss.
  Image pixels start at the top-left with x to the right and y down.
- The map is fixed to the robot's initial pose on the delivery pad. The mission
  projects robot-relative detections into the map using the current pose estimate.
  Grid indices are `[row, col]` or `[y, x]`.
- `TaskPlanner.step` consumes a pose, occupancy grid, coverage grid, and
  detections. It returns a map-frame waypoint or `None`. The controller advances
  it on fresh camera frames. The cargo handler reports the result of `pick_up()`
  and `drop_off()` and exposes `carrying` for confirmation. The nominal state
  sequence is `explore → approach → pickup → deliver → drop → done`. Multi-box
  tasks return to exploration between successful drops.
- The Webots [device adapter](controllers/turtlebot/devices.py) expects the
  camera, `LDS-01`, wheel motors, and encoders. The
  [scene handler](controllers/turtlebot/scene.py) uses the supervisor and the
  `DROPOFF`, `DELIVERY_BAY`, and consecutive `CARGO_0`, `CARGO_1`, ... nodes.
  Shared settings are in [config/default.toml](config/default.toml).

## Reproduce the work

Run these commands from the repository root with Webots installed. Set
`WEBOTS_HOME` on Windows for a custom installation. If reusing a Python
environment from another checkout, put this checkout's `src` directory on
`PYTHONPATH` and use that environment's Python in place of `uv run python`.
Choose a fresh output directory for each new run. Add `--port` to a Webots
launcher if its external-controller port is occupied.

### Tests and the shortest live check

```sh
uv sync
uv run pytest -q
uv run ruff check src tests scripts controllers/autonomous controllers/detection_demo controllers/detection_stress
uv run python scripts/run_detection_demo.py --output artifacts/handover-detection
uv run python scripts/run_experiment.py --scenario single --seed 0 --strategy lidar_frontier --max-time 90 --output artifacts/handover-single-0
```

The detection demo expects one detection in each of the four colours. It writes
the raw and annotated frame, `detections.csv`, and `calibration.json`. The
single-box mission should report `success=true`, `delivered=1`, and
`termination_reason=done` in `summary.json`. Use `--show` for the demo or
`--show --realtime` for the mission. For teleoperation, open
[worlds/mvp.wbt](worlds/mvp.wbt) and use the [manual controls](README.md#manual-control).

### Detection stress and replay

```sh
uv run python scripts/run_detection_stress.py --output artifacts/handover-stress
uv run python scripts/replay_detection_stress.py --input artifacts/handover-stress --output artifacts/handover-stress-replay --verify
```

Capture writes frame records, compressed camera and LiDAR observations, and a
summary. Replay checks the per-frame and aggregate scores against the original
recording. Evaluation matches boxes of the same colour one to one at an
intersection-over-union threshold of 0.3.

### Mission recovery, fixed layouts, and repeated runs

```sh
uv run python scripts/run_experiment.py --scenario pickup-failure --seed 0 --max-time 120 --output artifacts/handover-pickup-failure
uv run python scripts/run_experiment.py --scenario dropoff-failure --seed 0 --max-time 120 --output artifacts/handover-dropoff-failure
uv run python scripts/run_experiment.py --scenario empty --seed 0 --max-time 120 --output artifacts/handover-empty
uv run python scripts/run_experiment.py --scenario multi --seed 0 --max-time 500 --output artifacts/handover-multi
uv run python scripts/run_experiment.py --scenario warehouse --seed 0 --max-time 500 --output artifacts/handover-warehouse
uv run python scripts/run_experiment.py --scenario single --seed 1 --strategy lidar_frontier --max-time 90 --output artifacts/handover-single-1
uv run python scripts/run_experiment.py --scenario single --seed 2 --strategy lidar_frontier --max-time 90 --output artifacts/handover-single-2
uv run python -m warebot.metrics artifacts/handover-single-0/summary.json artifacts/handover-single-1/summary.json artifacts/handover-single-2/summary.json --output artifacts/handover-single-aggregate.json
```

The launcher defaults to `lidar_frontier`. For the injected failure and empty
scenarios, check `acceptance_passed=true`, `success=false`, zero deliveries, and
the expected mission events. Aggregation checks the scenario, strategy, delivery
target, time limit, source hashes, and environment metadata before combining
results. Failed missions keep their elapsed time and have a null completion time.

### Paired trials and plots

```sh
uv run python scripts/run_paired_experiments.py --scenario multi_dynamic --seeds 0 1 2 --max-time 600 --output artifacts/handover-paired
uv run python scripts/plot_comparison.py artifacts/handover-paired/comparison.json --output artifacts/handover-plots/comparison.png
uv run python scripts/plot_run.py artifacts/handover-paired/multi_dynamic_2_lidar_frontier --output artifacts/handover-plots/seed2-lidar_frontier
uv run python scripts/plot_run.py artifacts/handover-paired/multi_dynamic_2_camera_priority --output artifacts/handover-plots/seed2-camera_priority
```

Each seed runs both strategies against the same generated world. The launcher
checks trial integrity and world hashes, preserves task failures in
`comparison.json`, and records the process outcomes in `processes.json`.
For individual missions, `run_config.json` holds the configuration and source
hashes, `events.jsonl` records transitions, and `telemetry.csv` records poses,
commands and measurements. Start with `webots.log` when a run produces no
summary. Plotting reads the saved records.

## Recorded results

The links below refer to artefacts in this working tree. Git ignores
`artifacts/`. Keep that directory with the local evidence when transferring the
checkout, or regenerate the outputs with the commands above. JSON source
paths describe the machine that originally ran the experiment.

| Check | Observed result | Evidence |
| --- | --- | --- |
| Detection demo | Four colours detected. Robot-relative lateral position was +0.425 m for the red box and −0.426 m for the yellow box. | [Annotated frame](artifacts/detection_demo/run_wk911zt_/frame_00000_detected.png) and [detection CSV](artifacts/detection_demo/run_wk911zt_/detections.csv) |
| Stress and replay | 12 conditions and 72 frames. 150 true positives, 0 false positives, and 6 false negatives, all from edge clipping. Recall was 96.15% in this fixture. Replay reproduced the saved scores. | [Capture summary](artifacts/stress-step07-20261130-015226-120523/stress_summary.json) and [replay summary](artifacts/replay-step07-20261130-015226-120523/stress_summary.json) |
| Single-box MVP | Seed 0 delivered 1/1 in 21.248 simulation seconds with zero collision episodes. Seeds 0, 1, and 2 all succeeded. Mean completion time was 20.992 seconds. | [MVP event log](artifacts/single-step10-20261130-020942-ed2cdb/events.jsonl) and [three-seed aggregate](artifacts/single-seeds-step13-20261130-022137-50add4/aggregate.json) |
| Expected recovery | Pickup failed twice, then exploration resumed. Drop-off failed three times, then the mission ended with `dropoff_retry_limit`. The empty arena ended with `explore_exhausted`. All three scenario checks passed with zero deliveries. | [Pickup failure](artifacts/faults-step11-20261130-021324-0fbc53/pickup-failure/summary.json), [drop-off failure](artifacts/faults-step11-20261130-021324-0fbc53/dropoff-failure/summary.json), and [empty arena](artifacts/faults-step11-20261130-021324-0fbc53/empty/summary.json) |
| Fixed layouts | Five-box run delivered 5/5 in 432.768 seconds with two drop-off retries. Warehouse run delivered 1/1 in 109.056 seconds. Both recorded zero collision episodes. | [Five-box summary](artifacts/fixed-step12-20261130-021650-17ae27/multi/summary.json) and [warehouse summary](artifacts/fixed-step12-20261130-021650-17ae27/warehouse/summary.json) |

The moving-obstacle batch recorded six valid runs, with matching world SHA-256
hashes within each of the three seed pairs. All 47 source and configuration
hashes recorded for the batch match the current checkout. The two plotting
scripts were added after those runs.

| Strategy | Full missions completed | Boxes delivered | Collision episodes | Mean coverage proxy | Mean position RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| LiDAR frontier | 1/3 | 11/15 | 0 | 96.52% | 0.234 m |
| Local camera grid | 2/3 | 14/15 | 3 | 99.79% | 0.223 m |

| Seed | LiDAR frontier | Local camera grid |
| --- | --- | --- |
| 0 | 3/5, `dropoff_retry_limit` | 4/5, `dropoff_unreachable` |
| 1 | 5/5, done in 258.944 s | 5/5, done in 251.008 s |
| 2 | 3/5, `dropoff_retry_limit` | 5/5, done in 300.416 s |

Successful-only completion means were 258.944 s for LiDAR and 275.712 s for
the local camera strategy. Those means cover different successful seed sets.
Seed 1 is the pair in which both strategies finished, so it supports a direct
completion-time comparison for its layout.

[Paired comparison](artifacts/paired-step14-20261130-023057-93b3c7/comparison.json) ·
[Trial process records](artifacts/paired-step14-20261130-023057-93b3c7/processes.json) ·
[Strategy figure](artifacts/plots-step15-20261130-024349-c71590/comparison.png)

The four seed 2 figures show trajectories and diagnostics for both strategies.
The solid trajectory is simulator ground truth and the dashed trajectory is
the estimated pose.

[LiDAR trajectory](artifacts/plots-step15-20261130-024349-c71590/seed2-lidar_frontier/trajectory.png) ·
[LiDAR diagnostics](artifacts/plots-step15-20261130-024349-c71590/seed2-lidar_frontier/diagnostics.png) ·
[Camera trajectory](artifacts/plots-step15-20261130-024349-c71590/seed2-camera_priority/trajectory.png) ·
[Camera diagnostics](artifacts/plots-step15-20261130-024349-c71590/seed2-camera_priority/diagnostics.png)

## Known limits and team integration

- Detection depends on colour, lighting, and camera geometry. A cropped, heavily
  occluded, or touching same-colour box can be missed or merged. The camera
  fallback assumes the configured box height of 0.2 m.
- `cargo_retrieval_fraction` is delivered boxes divided by the delivery target.
  Completion time is simulation time from the first logged observation to
  successful completion. A collision episode is a contiguous series of sampled
  contacts.
- Coverage is a two-dimensional approximation of the camera field of view over
  mapped free space, measured against known navigable fixture area. Position RMSE
  compares the local wheel-odometry and scan-corrected pose with simulator truth.
  The local estimator also uses the green home pad as a landmark. The paired
  results exercise a seeded obstacle moving in one lane. Both strategies logged
  zero dedicated camera inspection goals and sweeps in this batch.
- `dropoff_retry_limit` marks exhausted virtual drop-off attempts at the estimated goal.
  `dropoff_unreachable` records the navigation failure limit for that goal.
  Review the event timeline alongside the estimated pose, ground-truth pose,
  path availability and cargo-handler return values when investigating either.
  Waypoint failures are currently matched by position.

When the team is ready to integrate, review the local changes against the
current `develop` version and align the sensors, coordinates and cargo
interface with the team controller. Re-run the detection demo, single-box
mission, and failure scenarios on the integrated branch. Use the team
localisation and exploration modules for the final comparison and retain the
new run configuration, seeds, logs, and plots. Record personal contributions
and AI assistance in the course declarations alongside the group report and
demonstration.
