# Local results for items 1 and 2

These are observed local results, not a grade prediction or final team acceptance.
No code was uploaded. Original evidence remains unchanged in `artifacts/final_acceptance`.
The comparison protocol and assumptions are described in [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md).

## Detection on identical sensor observations

Twelve controlled conditions, three geometry seeds and two frames per condition
produce 72 frames. Repeated frames are not independent trials. The valid original
sensor set is `artifacts/phase12_stress_before_valid`; exact replay with the current
detector is in `artifacts/stress-step07-20261130-015226-120523`.

| Measure | Before | After exact replay |
| --- | --- | --- |
| True positives / false positives / false negatives | 138 / 0 / 18 | 150 / 0 / 6 |
| Precision | 1.0000 | 1.0000 |
| Recall | 0.8846 | 0.9615 |
| Position RMSE to box centre, metres | 0.1041 | 0.1024 |

Same-colour neighbours improved from 6/12 to 12/12 matched objects; off-axis
observations improved from 6/12 to 12/12. All six remaining misses are deliberate
edge-clipping abstentions, retained in the recall denominator. Position errors
include the surface-versus-centre offset. This does not establish general dataset
accuracy. An earlier invalid fixture-development run is marked and excluded.

## Paired five-box moving-obstacle trials

Evidence: `artifacts/paired-step14-20261130-023057-93b3c7`. Each pair uses an identical world, source
revision, dependency environment and time limit. The obstacle follows a seeded
one-dimensional kinematic waypoint loop; this is not arbitrary pedestrian motion.

| Seed | Strategy | Delivered | Whole task success | Simulation seconds | Collision episodes |
| --- | --- | --- | --- | --- | --- |
| 0 | camera_priority | 4/5 | False | 426.752 | 2 |
| 0 | lidar_frontier | 3/5 | False | 200.704 | 0 |
| 1 | camera_priority | 5/5 | True | 251.008 | 1 |
| 1 | lidar_frontier | 5/5 | True | 258.944 | 0 |
| 2 | camera_priority | 5/5 | True | 300.416 | 0 |
| 2 | lidar_frontier | 3/5 | False | 149.504 | 0 |

The LiDAR baseline succeeded in 1/3 trials, delivering 11/15 boxes in total with
zero recorded collisions. The local camera-grid adapter succeeded in 2/3 trials,
delivering 14/15 boxes with three recorded collisions. This is a small sample with
a retrieval/safety tradeoff, not evidence of general superiority. Successful-time
means use different successful subsets; do not rank speed using those means.

No blind-spot inspection fallback was triggered in these six runs: the observed
strategy difference came from camera-aware frontier scoring. Focused tests cover
the fallback separately. The later warehouse comparison triggered one inspection
goal and one sweep, then failed during delivery. The local adapter is not the
team's unavailable final camera-grid module.

Two baseline failures ended with estimated home distances near 0.06 m but true
home distances of 0.350 m and 0.457 m. The simulator correctly rejected drop-off.
The camera seed-0 run exhausted its bounded delivery navigation retries. These
observations identify position discrepancies and path failures; the estimator's
root causes require further investigation with localisation/navigation owners.
Ground truth was used for evaluation and virtual handling, never navigation.

## Regression and practical limits

202 unit tests passed and Ruff checks passed. All nine original core acceptance
cases passed again in `artifacts/phase12_acceptance`. The warehouse camera
comparison still failed, so overall `all_passed` remains false. Failure injection
acceptance is distinct from successful delivery.

The original fixed five-box fixture still delivered 5/5 with zero collisions,
but took 432.768 s versus 263.168 s before these changes: approximately 64.4%
longer in this trial. The new log includes two visual-target-loss events and a
changed route/target order. No ablation establishes a single cause. This timing
regression is retained and needs further tuning; it must not be omitted when
reporting detector improvements.

Current assumptions include a level calibrated camera, known cargo size, known
home-pad origin, approximate camera coverage/contact filtering, local odometry
correction without full SLAM, and unresolved same-colour occlusion ambiguity.
Final team integration and stronger navigation/localisation remain outside this
local items-1-and-2 verification.

## Evidence scope in this copy

The `artifacts/` paths in this document refer to the reference working copy, not to this repository. Repeats run here used the directories recorded in `HANDOVER.md`: the stress set is `artifacts/stress-step07-20261130-015226-120523` and the paired set is `artifacts/paired-step14-20261130-023057-93b3c7`. The pre-fix sensor set, the pre-change source ZIP and the acceptance batch exist only in the reference copy.