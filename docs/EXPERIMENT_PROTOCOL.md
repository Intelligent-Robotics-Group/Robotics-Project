# Detection boundaries and paired mission experiments

This protocol extends the local reproduction harness. It does not integrate the
team's unavailable final camera-grid implementation or establish final team acceptance.
No code is uploaded. Old evidence remains in `artifacts/final_acceptance`; new
evidence is stored in separate directories and must be assessed against its own
source fingerprints. The code before these repairs is preserved in
`artifacts/phase12_before/source.zip`.

## Detection experiment

```powershell
& '.\.venv\Scripts\python.exe' scripts/run_detection_stress.py --output artifacts/my_stress
& '.\.venv\Scripts\python.exe' scripts/replay_detection_stress.py --input artifacts/my_stress --output artifacts/my_stress_replay
```

Twelve fixture conditions cover normal/dim/bright illumination, sensor noise,
same-colour neighbours, side/full occlusion, distance, off-axis and edge-clipped
objects, plus floor/shelf negatives. Three geometry seeds and two camera frames
per condition produce 72 images. Some conditions deliberately hold geometry
fixed; these frames and seeds are not 72 independent random trials. Light
intensities are simulator settings, not measured real-world lux.
The two named floor/shelf negative cases reuse the same background arrangement;
treat them as repeated negative controls, not two distinct environments.

The evaluator uses [Webots recognition segmentation](https://github.com/cyberbotics/webots/blob/R2025a/docs/reference/camera.md)
with object IDs separate from appearance colours. RGB images and LiDAR alone
enter the detector. Segmentation, fixture coordinates and object colours enter
only the evaluator. Visible masks with at least 32 pixels are scored. A
one-to-one same-colour match requires bounding-box IoU >= 0.3. Duplicate
predictions are false positives; unmatched visible objects are false negatives.
These are declared local evaluation choices, not teacher-specified thresholds.

Edge-clipped objects remain false negatives in aggregate recall, even when
abstaining prevents an unreliable position estimate. Fully hidden objects have
no visible mask and are not visible-object false negatives. Position errors
compare estimated visible surfaces to box centres, so the approximately 0.1 m
surface/centre offset is part of this measure. This is not a centre estimator's
calibrated accuracy. Precision/recall are null when their denominator is zero.

Outputs include `frames.jsonl`, `stress_summary.json`, raw/annotated PNGs and
NPZ files containing the exact RGB/LiDAR observations and evaluator masks.
Replay uses those saved observations, avoiding a newly generated noise sequence
in before/after comparisons. Report every condition, including deliberate
abstentions. The rejected first fixture-development run is explicitly marked
`INVALID_FIXTURE.json` and is excluded from comparisons.

The detector now preserves visible gaps between neighbouring colour components.
Global morphological closing was removed because it merged nearby boxes.
Completely touching or occluding same-colour objects remain ambiguous; there is
no general instance-segmentation or persistent-ID system.

## Task planner boundaries

Cargo association uses colour plus a 0.22 m spatial gate. Competing associations
within a 0.07 m score margin are rejected. Near-range steering uses this same
association, rather than the nearest object of the same colour. Pickup requires
fresh visual confirmation. Six missed image observations return the mission to
exploration; temporary occlusion is not proof that a box has been delivered.
These parameters are configurable and depend on localisation stability.

After a failed drop-off acknowledgement, the next attempt requires a closer
estimated approach (the retry radius halves, down to 0.05 m). Delivery navigation
failures are retried up to a configured limit, allowing transient obstacles to
clear. Operation and navigation retry limits remain finite. Old unit fixtures
were updated to supply the fresh near-range observations now required before
testing pickup/drop-off acknowledgement branches.

## Paired mission experiment

```powershell
& '.\.venv\Scripts\python.exe' scripts/run_paired_experiments.py --scenario multi_dynamic --seeds 0 1 2 --max-time 600 --output artifacts/my_paired
& '.\.venv\Scripts\python.exe' scripts/plot_comparison.py artifacts/my_paired/comparison.json
```

Each seed samples five cargo positions across the 6 x 4 m arena using rejection
sampling, with wall/start clearance, >=0.65 m cargo separation and clearance from
the moving obstacle lane. This is broader than the previous fixed positions
with +/-0.08 m jitter. It is still one arena family, not unseen large warehouses.

One 0.18 m radius obstacle moves at 0.12 m/s along eight seeded random waypoints
on a fixed lane. The waypoint loop is continuous, repeatable, and independent of
robot state or strategy. It models one-dimensional kinematic motion, not a
general random walk or physically actuated pedestrian. `obstacle_motion.jsonl`
records the actual fixture updates. Motion setup uses supervisor privileges;
the navigation pipeline never receives obstacle fixture coordinates or future
motion. Both strategies receive the same current sensor observations.

The protocol fixes seeds 0, 1 and 2, two strategies and a 600 s simulation limit
before the batch starts. Strategy order alternates by seed. Generated world
hashes must match within each pair; source hashes, dependencies, Python version,
time limit and delivery target are also checked. All seeds use one source
revision. Missing summaries make the experiment incomplete. Trial failures are
retained, including partial retrieval, collisions and null completion times.
The batch command's exit status indicates whether evaluation completed; task
success is read from the actual summaries and `comparison.json`.

`lidar_frontier` reuses the group's nearest-frontier selector. `camera_priority`
now uses a local occupancy/coverage-grid adapter: it scores unseen frontiers,
then plans reachable viewpoints for mapped-free camera blind spots, with bounded
inspection sweeps. This is a locally implemented comparison baseline, not a claim
about the team's final research algorithm. Compare task outcomes and coverage;
do not claim the camera method is better without supporting observations.

Both strategies share localisation, mapping, navigation, cargo detection and
mission handling. A shared LiDAR emergency stop halts forward motion for a close
front obstacle. There is no full dynamic-obstacle prediction/planning system.
A moving obstacle can still strike a stopped robot. Local scan correction,
known-home-pad assumptions and long-run drift remain limitations of the shared
integration baseline, and must not be presented as a completed team SLAM system.

Coverage is the existing planar camera/map proxy; collision episodes use the
existing contact-height filter. Aggregate success includes failures in the
denominator. Mean completion time includes successful trials only and is null
if there are none. A small set of seeds cannot establish general performance.

## Evidence scope in this copy

The `artifacts/` paths in this document refer to the reference working copy, not to this repository. Repeats run here used the directories recorded in `HANDOVER.md`: the stress set is `artifacts/stress-step07-20261130-015226-120523` and the paired set is `artifacts/paired-step14-20261130-023057-93b3c7`. The pre-fix sensor set, the pre-change source ZIP and the acceptance batch exist only in the reference copy.