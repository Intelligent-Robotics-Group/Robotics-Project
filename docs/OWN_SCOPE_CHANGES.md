# Responsibility-scoped mission and evaluation corrections

This round changes only `src/warebot/mission/task_planner.py` and
`src/warebot/metrics.py` in production source. Perception, localisation, mapping,
navigation, exploration and simulator controllers retain their previous source
bytes. Detection is replayed for regression verification, without retuning.
The pre-change source is preserved in `artifacts/own_scope_before/source.zip`.
No code is uploaded or merged into the group repository.

## Mission responsibilities

- Pickup acknowledgement must agree with the handler's `carrying` property.
  Conflicting information stops the mission as `pickup_state_mismatch`.
- Drop-off acknowledgement must agree with the cleared carrying state. A
  conflict stops as `dropoff_state_mismatch` and never increments delivery count.
- Navigation failures must match the active exploration, cargo or drop-off goal.
  A callback with different coordinates or no active goal is ignored, including
  a repeated cargo failure after the state has changed to exploration. This
  prevents an older callback from blacklisting a new target, exhausting its retry
  budget or being forwarded to the wrong module. This is coordinate matching
  within the existing interface, not a new asynchronous request-ID API.
- Retry and delivery limits must be positive integers; `max_deliveries=None`
  retains its documented meaning. NaN, infinity, fractional values and booleans
  are not valid attempt limits.
- The drop-off retry floor cannot enlarge the configured acceptance radius.
  A radius below 0.05 m remains below that value; the retry floor is capped by
  the user's original setting.

The handler checks use the existing synchronous pickup/drop-off contract and its
observable carrying state. They do not infer success from robot position or
read simulator truth. Real localisation error can still cause the simulator to
reject a correctly requested drop-off. Such outcomes belong in integration
evidence and are distinct from incorrect mission state/count handling.

## Evaluation responsibilities

- Telemetry must contain finite times, poses, commands and coverage values.
  Coverage must be in [0, 1]. Delivery counts must be integers within the target
  and cannot decrease; observation time cannot go backwards. Invalid samples are
  rejected before counters, path length or CSV rows are updated.
- Success requires the `done` termination reason, the `DONE` mission state and
  the required delivery count. Other termination reasons have null completion
  time even if a contradictory input snapshot says `DONE`.
- Aggregation rejects repeated resolved input paths and refuses to overwrite an
  input summary with its output.
- Scenario, strategy and delivery target must match. Recorded source hashes,
  time limits, dependencies, Python version, mission settings, coverage definition
  and localisation description must also match. Different seeds are permitted.
- Legacy summaries that all omit the same metadata remain readable. Missing
  fields are listed explicitly as unrecorded, rather than treated as verified
  conditions. Unique recorded seeds are reported separately from trial count.

These checks preserve failures in success-rate denominators and preserve the
successful-trials-only completion-time convention. They do not establish that
unrecorded historical experiments used compatible conditions.

## Manual verification

```powershell
& '.\.venv\Scripts\python.exe' -m pytest tests/test_owned_contracts.py -q
& '.\.venv\Scripts\python.exe' -m warebot.metrics artifacts/RUN_SEED_0/summary.json artifacts/RUN_SEED_1/summary.json --output artifacts/my_aggregate.json
```

Use two runs from the same source revision, scenario and strategy. Inspect
`condition_fields_verified`, `condition_fields_not_recorded` and
`unique_recorded_seeds`. For learning, try passing the same path twice and then
try combining revisions; verify that these operations are rejected without
overwriting the original evidence.

The synthetic handler faults in `tests/test_owned_contracts.py` test interface
boundaries. They are not physical robot failure measurements. Existing real
camera data and Webots scenarios provide a separate regression check. Historical
paired strategy results in `PHASE12_RESULTS.md` remain associated with their own
code revision and must not be silently combined with these corrected sources.

## Evidence scope in this copy

The `artifacts/` paths in this document refer to the reference working copy, not to this repository. Repeats run here used the directories recorded in `HANDOVER.md`: the stress set is `artifacts/stress-step07-20261130-015226-120523` and the paired set is `artifacts/paired-step14-20261130-023057-93b3c7`. The pre-fix sensor set, the pre-change source ZIP and the acceptance batch exist only in the reference copy.