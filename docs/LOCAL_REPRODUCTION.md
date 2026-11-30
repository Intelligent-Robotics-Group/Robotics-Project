# Local reproduction and implementation notes

## Source and contribution boundaries

This working tree was cloned from the existing local Git history at
`f350a289ac967ff45b766cd211e858361b7203b2`. On 2026-11-29, the user supplied
`Robotics-Project-main.zip`, downloaded separately from GitHub. Its ZIP comment
contains the same commit ID, and all 57 files and the complete tracked file list
match that commit byte-for-byte. The original archive was extracted separately;
these repairs do not overwrite it. [SOURCE_SNAPSHOT.json](SOURCE_SNAPSHOT.json)
records the archive and per-file SHA-256 hashes.

Authentication is not required to reproduce the supplied snapshot. The live
remote HEAD and other branches have not been queried, so this verification does
not assert that GitHub has no newer commits. No push, pull request, remote merge,
or release has been performed. Existing experiment metadata keeps its original
remote-verification fields; the later ZIP comparison is separate evidence and
does not alter recorded results.

This working tree contains AI-assisted repairs, integration adapters, tests and
reproduction tools. The student must review them, perform experiments, explain
the implementation, and disclose assistance as required by the course. Existing
group modules and their Git authorship remain distinct from these local changes.

The original shared interfaces, A* planner, pure-pursuit controller, LiDAR
frontier detector/selector, sensor wrappers and virtual cargo scene are reused.
The empty localisation/mapping packages are not presented as finished team SLAM.
`integration.py` provides a local baseline: wheel odometry, limited scan-to-grid
correction, log-odds ray mapping, planar camera-footprint coverage, and an optional
known green home-pad landmark. There is no loop closure or claim of full SLAM.
The home pad is a known map origin; camera unprojection uses a level camera at
0.12 m height and a 0.05 m forward offset.

## Environment

Use Python 3.12 and Webots R2025a. Run from the repository root:

```powershell
uv sync --frozen
New-Item -ItemType Directory -Force artifacts | Out-Null
& '.\.venv\Scripts\python.exe' -m pytest -q --basetemp artifacts/pytest_manual
& '.\.venv\Scripts\python.exe' -m ruff check src tests controllers/autonomous controllers/detection_demo scripts
```

An offline installation from the local cache was also verified with `uv sync --frozen --offline`.
The new environment uses CPython 3.12.16; run metadata records actual dependency
versions and SHA-256 hashes of Python/configuration sources for each experiment.

## Detection

```powershell
& '.\.venv\Scripts\python.exe' scripts/run_detection_demo.py
& '.\.venv\Scripts\python.exe' scripts/run_detection_demo.py --interactive --show
```

The automated detector fixture checks four colours, near/far observations,
simulator camera noise, camera-only distance fallback and absence of cargo.
It teleports the robot between fixtures; it is not an autonomous mission.
The 0.20 m detector fixture tolerance is a local test threshold, not a course rubric.
CSV detection positions are robot-relative metres: x forward, y left. LiDAR
returns a visible surface, not the centre of a cube. Detection does not use
simulator ground truth or the fixture's expected colours.

## Sensor-driven missions

```powershell
& '.\.venv\Scripts\python.exe' scripts/run_experiment.py --scenario single --seed 0 --show --realtime
& '.\.venv\Scripts\python.exe' scripts/run_experiment.py --scenario warehouse --seed 0 --max-time 500
& '.\.venv\Scripts\python.exe' scripts/run_experiment.py --scenario multi --seed 0 --max-time 500
& '.\.venv\Scripts\python.exe' scripts/run_experiment.py --scenario empty --seed 0
& '.\.venv\Scripts\python.exe' scripts/run_experiment.py --scenario pickup-failure --seed 0
& '.\.venv\Scripts\python.exe' scripts/run_experiment.py --scenario dropoff-failure --seed 0
```

Each run has a unique output folder unless `--output` names a new empty one.
Use `--webots-home` for a non-default installation and `--port` for a separate
instance. The launcher adjusts only child-process paths and IPC directories.
It uses the [official external-controller launcher](https://github.com/cyberbotics/webots/blob/R2025a/docs/guide/running-extern-robot-controllers.md).
Worlds are generated beneath that run's `project/worlds/` folder, and use installed
`webots://` resources. Camera/noise and physical simulation observations are real.

Normal flow: `EXPLORE -> APPROACH -> PICKUP -> DELIVER -> DROP -> DONE`.
After a successful delivery, multi-box missions return to `EXPLORE` until the
delivery target is reached. `PICKUP` and `DROP` acknowledgements can occur in the
same control step and are preserved in `events.jsonl`.
Navigation failures are forwarded to exploration, approaching an unreachable
cargo blacklists that target, and repeated drop-off failures terminate as `FAILED`.
Close-range camera servoing bridges the gap between an inflated A* endpoint and
pickup range. Virtual pickup/drop-off still require the scene's actual acknowledgement.

Ground truth is read only for evaluation and the simulator's virtual cargo
mechanism. The navigation pipeline does not receive true poses, cargo fixture
coordinates, or the evaluation floor mask. A known home-pad image can correct
position without reading a simulator pose.

## Metrics and evidence

Every mission writes:

- `run_config.json`: scenario, seed, strategy, environment and source fingerprints.
- `telemetry.csv`: estimated/true poses, errors, commands, states, deliveries and coverage.
- `events.jsonl`: task transitions, including transient pickup/drop states.
- `summary.json`: success/failure, elapsed time, completed deliveries, collision episodes and RMSE.
- `grids.npz`: final occupancy log odds and camera coverage proxy.
- `detection/`: raw and annotated camera observations, calibration and detection CSV.
- `webots.log`: simulator/controller diagnostics, including resource warnings.

`completion_time_s` is null for failed runs. A fault-injection test can have
`acceptance_passed=true` and `success=false`: this means the expected recovery or
failure was observed, not that cargo delivery succeeded. Do not include fault
injections in normal-task success-rate aggregates.

Coverage is a planar FOV/occlusion proxy over mapped free cells, divided by the
known fixture's navigable floor cells. It is not exact 3D camera visibility.
Collision episodes count rising edges of non-floor robot contacts, rather than
counting every contact frame as a separate collision. Position RMSE is computed
against simulator truth, which never feeds back into the estimator.

```powershell
& '.\.venv\Scripts\python.exe' scripts/plot_run.py artifacts/YOUR_RUN
& '.\.venv\Scripts\python.exe' -m warebot.metrics artifacts/RUN_A/summary.json artifacts/RUN_B/summary.json --output artifacts/aggregate.json
& '.\.venv\Scripts\python.exe' scripts/run_acceptance.py --full
```

Aggregate only the same scenario, strategy and delivery target. Keep failed
trials in the success-rate denominator; completion-time means use successes only.
For a controlled comparison, run `lidar_frontier` and `camera_priority` with the
same seeds in the warehouse. `camera_priority` is a locally implemented
occupancy/coverage-grid adapter. It does not establish that the group's final
camera-grid research method has been integrated or improves performance. Inspect
failures and avoid claims from a small number of seeds.

The local adapter also selects mapped-free camera blind spots and performs
bounded inspection sweeps. See [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md)
for the current algorithm, same-observation detector replay, strict visual
target association, and paired five-box/moving-obstacle experiments. Earlier
experiment folders describe the older adapter and must retain their own results.

## Limitations and local interface changes

- `MissionState.FAILED` is a proposed local enum extension; review it with the
  integration owner before any future submission or merge.
- Same-colour nearby boxes can still be confused; no persistent object IDs or
  general occlusion reasoning are implemented.
- Lighting, camera tilt, cargo size, unseen warehouse layouts and long-run drift
  require additional testing. Fixed-fixture success is not a 100% guarantee.
- Green-pad anchoring assumes a fully visible, uniquely coloured known home pad.
- Missing Webots tyre textures and motor sounds may produce warnings in this
  installation. Check actual camera frames; do not silently interpret warnings
  as successful resource downloads.
- The supplied snapshot matches the development base. Compatibility with other
  branches or future remote changes requires a separate comparison.

Personal Chinese learning materials are stored outside this formal source tree.
