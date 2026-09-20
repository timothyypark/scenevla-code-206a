# AIGP empirical validation campaign

Started **2026-09-20 09:08:30 UTC**; eight-hour deadline
**2026-09-20 17:08:30 UTC**. Branch: `aigp`; starting commit: `e08c3a6`.
Source recordings: `/home/ckwolfe/AIGP/ROSBAGS`.
Machine-readable experiment state and large outputs live in
`logs/validation_20260920_090830/` (ignored by Git).

## Objective and acceptance

Build and empirically validate a stable SITL-backed training path for zero-shot
sim-to-real research. A training run, passing simulator tests, or matching a map
file does not itself establish real-flight transfer. Keep empirical results,
assumptions, and missing evidence distinct. Do not operate hardware.

Priorities, in order:

1. Audit source integrity, clocks, frames, motor order, and available signals.
2. Establish the physical course contract from the handoff, then validate the
   corresponding simulated crossing and collision geometry.
3. Evaluate physical dynamics and sensor-delivery models on declared held-out
   recordings. Separate physical-airframe evidence from competition-sim fits.
4. Validate Betaflight 4.4.3 SITL coupling, bounded responses, timing behavior,
   resets, stale-command handling, and repeatability.
5. Run training and held-out evaluation through the same action/observation
   contract. Change priors or DR only with recorded evidence.
6. Commit coherent changes, maintain this log, and leave reproducible commands
   and results with explicit unresolved limitations.

## Work log

- 09:08 UTC: started the eight-hour campaign. Sixteen primary MCAP recordings
  occupy approximately 113 GB. Several recordings have missing footers or
  metadata; source files remain immutable. About 85 GB of disk space is free.
- Initial inspection: newer bags and loaded blackboxes contain evidence absent
  from the previous branch setup. A sibling numerical-simulator worktree has
  useful analysis and SITL adapters, but also extensive unrelated uncommitted
  work; consume through explicit interfaces and record source hashes.
- Initial contradiction: the handoff interpretation in the numerical simulator
  treats the upper/lower stacked openings as alternatives, while the inherited
  Isaac pilot requires both. The previous branch note establishes agreement with
  that pilot, not correctness of the physical race rules. Resolve from sources.
- Initial contradiction: the props-off motor time constants near 0.13 s differ
  greatly from the loaded blackbox evidence (millisecond scale). Verify units,
  sample clocks, filtering, excitation and airframe provenance before fitting.

## Experiment register

Results will be entered as experiments finish. Failed experiments and rejected
models remain recorded; held-out data must not silently become training data.

### 09:25 UTC — integrity, loaded motors and firmware baseline

- Audited all 16 primary MCAPs, 1,741,716 messages. Nine have complete endings;
  seven truncated recordings are quarantined. No ROS decoding errors. Every
  source was SHA-256 fingerprinted. These recordings contain zero-valued chunk
  and data CRC fields: parsing succeeded, but source CRC verification is not
  possible. [Compact inventory](validation_20260920/recording_integrity.json).
- The first audit prototype omitted numeric fields from generated ROS messages
  because their fields use `__slots__`. Corrected, tested against the official
  ROS2 writer (including corrupt-chunk and truncated-footer cases), and reran
  the entire audit. Initial outputs remain separately labeled in local logs.
- Independently decoded four unique blackbox flights using the official
  decoder. Static command/RPM fit uses `clean_lap` and `flat_orbit`; model
  validation uses `slow_quick_orbit`; `step_response` is reserved. The preliminary
  blackbox summarizer computed descriptive statistics for all four flights,
  including the reserve; those statistics do not enter this candidate fit.
- On the validation flight, quasi-steady RPM RMSE improves from 54.49 to
  24.74 rad/s versus the provisional sqrt(command) mapping. Conditional 0.25 s
  transient RMSE is 14.91 rad/s (loaded 6/11 ms prior: 20.84; unloaded 132/136 ms
  prior: 32.07). Candidate observed lags are 24.49/36.90 ms. This includes
  telemetry filtering and static-model error; it is **not** a pure motor-lag
  identification. Training quasi-steady commands span only 0.096–0.529, so
  full-command extrapolation is not qualified.
  [Candidate and metrics](validation_20260920/motor_response_candidate.json).
- Betaflight 4.4.3 SITL passes all 33 firmware/configuration/protocol checks.
  The provisional four-second open-loop pulse run remains armed but ends at
  93.29 m altitude: this is a transport smoke test, **not stable flight**.
- The primary handoff explicitly makes openings 11 and 11b alternatives at
  one station, identifies element 7 as the timing line, and excludes venue
  circles from race obstacles. The inherited split-S route contradicts it.
  Immutable handoff files and hashes are saved under
  `calibrations/physical_course_handoff/`; the baseline map recommendation is
  superseded pending the corrected implementation and tests.

Reproduction uses a separate Python 3.12 environment with
`scripts/validation/requirements.txt`. Do not upgrade Isaac's NumPy for analysis.

```bash
uv run --no-project --python /path/to/analysis/python python \
  scripts/validation/audit_recordings.py /home/ckwolfe/AIGP/ROSBAGS \
  --output logs/validation_20260920_090830/bag_audit
uv run --no-project --python /path/to/analysis/python python \
  scripts/validation/fit_motor_response.py \
  logs/validation_20260920_090830/blackbox_signals \
  --output logs/validation_20260920_090830/motor_response_candidate.json
```

### 09:33 UTC — primary course and sustained SITL failures

- Implemented the handoff as 11 unique physical frames and 10 ordered stations.
  The two stacked openings both credit station 9 once. After 20 station passes,
  completion requires the final timing-line crossing; the line is not rendered
  or projected as a detector gate. No venue-furniture obstacles are spawned.
- Corrected gate passage to evaluate the swept segment's plane intersection,
  rather than its final sample. A fast diagonal pass can otherwise be wrongly
  accepted or rejected. Ordinary courses retain their configured order.
- Actual Isaac/PhysX GPU integration: **4 tests passed**, including all 11 open
  apertures and solid side bars, lower/upper alternatives versus the solid gap,
  diagonal and reverse crossings, and two-lap timing-line completion.
- First scene run exposed a missing rigid root in the static handoff USD. Added
  a reference wrapper with `PhysicsRigidBodyAPI`, preserving original geometry
  and source bytes. A subsequent raycast test initially lacked PhysX scene-query
  support; enabling that explicit test facility verified the real colliders.
- `PhysicalCourseGeometryCfg` deliberately retains the inherited Q2 plant for
  these geometry diagnostics. It is **not** the calibrated physical training
  plant; loaded dynamics and deployment observation parity remain open.
- Sustained SITL run 01 failed at 7.33 simulated seconds on motor output older
  than 50 ms. Pipelined reception and pacing without catch-up bursts let run 02
  hover, track both one-metre position steps, and recover from a 1 m/s velocity
  impulse plus 2 m/s wind, but firmware output dropped to zero at ~106 s and
  the vehicle fell. This remains a failed qualification, despite small tracking
  errors before the dropout. Run 03 failed the same output-age guard during
  startup under concurrent host load. Detailed status/RC diagnostics were added;
  the 50 ms guard has not been relaxed.

Run the course tests with the existing Isaac interpreter:

```bash
OMNI_KIT_ACCEPT_EULA=YES uv run --no-project --python /path/to/isaac/python \
  python scripts/validation/isaac_pytest.py -q tests/isaac/test_physical_course_integration.py
```

### Interim push checkpoint

The user requested an interim push while the campaign continues. The recording
audit and candidate fits are in `9ead2c8`; the corrected course and GPU scoring
tests are in `751f114`. The sustained SITL harness and its initial failures are
also tracked, with [compact failure reports](validation_20260920/sitl_failures_initial.json).
Large traces and recordings remain local. This checkpoint does not qualify a
training plant or claim stable sustained SITL.

Static checks pass for the new analysis, geometry, configuration and test files.
The existing `commands.py` has 17 type diagnostics both before and after the
change, with no added diagnostic messages; its two Ruff mutable-default
diagnostics predate this work and arise from Isaac's `configclass` convention.
Changed command ranges were formatted without reformatting unrelated code.

SITL reproduction uses the numerical simulator's installed Python environment,
the flightstack's `bf_sitl` package, and an EEPROM image that passed its full
33-check validator:

```bash
uv run --no-project --python /path/to/numeric/python python \
  scripts/validation/run_sitl_stability.py \
  --flightstack-sitl /home/ckwolfe/AIGP/AIGP_main_flightstack/sitl \
  --source /tmp/cakeflight-betaflight-4.4.3 \
  --eeprom logs/validation_20260920_090830/sitl_baseline/eeprom/eeprom.bin \
  --model docs/validation_20260920/motor_response_candidate.json \
  --duration 180 --output logs/new_sitl_experiment
```
