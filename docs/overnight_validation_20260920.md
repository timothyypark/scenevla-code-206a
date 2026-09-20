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
  `maps/source/physical_course_handoff/`; the baseline map recommendation is
  superseded pending the corrected implementation and tests.

Reproduction uses a separate Python 3.12 environment with
`scripts/validation/requirements.txt`. Do not upgrade Isaac's NumPy for analysis.

```bash
uv run --no-project --python /path/to/analysis/python python \
  drone_racer/data/audit_recordings.py /home/ckwolfe/AIGP/ROSBAGS \
  --output logs/validation_20260920_090830/bag_audit
uv run --no-project --python /path/to/analysis/python python \
  hardware/dynamics/fit_motor_response.py \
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
  drone_racer/interfaces/run_sitl_stability.py \
  --flightstack-sitl /home/ckwolfe/AIGP/AIGP_main_flightstack/sitl \
  --source /tmp/cakeflight-betaflight-4.4.3 \
  --eeprom logs/validation_20260920_090830/sitl_baseline/eeprom/eeprom.bin \
  --model docs/validation_20260920/motor_response_candidate.json \
  --duration 180 --output logs/new_sitl_experiment
```

### 09:55 UTC — reserved data, sensor timing and clock diagnosis

- The interim checkpoint `ca0864b` was pushed to `origin/aigp`; the campaign
  continues. No physical aircraft interface has been opened.
- The frozen motor candidate was evaluated on the reserved `step_response`
  flight without refitting. Across 92 conditional transient windows, RPM RMSE
  is 17.38 rad/s, versus 49.20 for the loaded prior and 98.93 for the unloaded
  prior. Window-bootstrap 95% bounds are 15.99–18.75 rad/s; these describe
  windows within one flight, not population uncertainty across flights.
  Acceleration prediction RMSE is 1.243 m/s² versus 2.304 and 2.511. Both RPM
  and acceleration telemetry are filtered, so this does not establish a bare
  actuator time constant. [Reserved evaluation](validation_20260920/motor_reserved_evaluation.json).
- Causal 50 Hz camera/IMU selection uses only messages already available at
  each tick and retains their paired temporal structure. The two training
  flights have camera p99 ages 66.3 and 49.0 ms. The validation-stress flight
  contains a 19.48 s camera-age burst above 100 ms and a 1.88 s IMU-age burst.
  The reserved flight's camera p99 is 49.7 ms. These are recorder availability
  ages, excluding VIO, detector and policy computation. Applying the Sept 20
  camera/IMU offset to older recordings remains an explicit assumption.
- A status-instrumented legacy-clock flight disarmed at 159.20 simulated
  seconds with FAILSAFE/BADRX despite correct continuing RC values. Compiling
  the actual clock functions against controlled time reproduced 11,000 us
  versus 2 ms at the same instant. Unifying their integration fixes that
  defect and passes all 33 firmware checks, but a sustained flight still
  failed at 30.68 seconds.
- Further instrumentation found arrival-based clock-rate spikes of
  **381–1253×** when the receiver drained queued UDP packets. Virtual time
  advanced from 38.69 to 64.10 seconds in about 47 ms of wall time. Measured
  RC send gaps never exceeded 61.92 ms in that run; there was no corresponding
  real RC outage. Its failure at 16.92 simulated seconds is retained.
- The next patch makes packet timestamps authoritative and bounds clock
  extrapolation to one incoming physics interval. It passes the compiled C
  queue/pause checks and all 33 actual firmware checks, including RC-loss
  behavior. A five-minute sustained flight is in progress. The unchanged
  motor-output expiry is 50 ms wall time; stalled physics is not treated as
  continuing simulated time.
- External numerical-plant and flightstack modules were changing during the
  campaign, so they are now copied into a read-only-by-convention dependency
  snapshot under the run directory, with a SHA-256 manifest. New flights hash
  inputs before execution and reject qualification if any input changes.
  Early runs hashed files at the end; those source hashes alone cannot prove
  their in-memory source version. Do not use them as reproducibility evidence.

New flight qualification additionally requires continuous armed status,
completion of the requested duration, maximum tracking error at most 1.5 m,
maximum tilt at most 30°, and settled coordinate RMS error at most 0.5 m,
excluding the first five seconds after each declared step/disturbance.
This tests an ideal-state outer controller, not a deployed perception policy.

### 10:00 UTC — strict freshness and first complete flight qualification

- The five-minute packet-clock flight remained armed for 300 simulated
  seconds, with coordinate RMSE `[0.133, 0.059, 0.014]` m and maximum tilt
  10.55°. It nevertheless **failed end-to-end qualification**: the harness
  stopped FDM before disarm, pausing the simulated clock before the shutdown
  acknowledgement. FDM now continues until disarm is confirmed.
- Reviewing the complete trace exposed 57–147 ms Python pauses as the nested
  flight-log object graph grew. The prior receiver also timestamped datagrams
  when read, so queued old packets could appear fresh. Neither behavior is
  acceptable freshness evidence. Flight and RC logs now use preallocated
  arrays, UDP age uses Linux kernel receive timestamps, and a physics exchange
  gap above 50 ms fails even if packets subsequently arrive. The threshold
  remains 50 ms. Real loopback UDP integration tests verify queued packet age
  and expiry, source motor ordering, and rejection after a physics pause.
- The subsequent 30 s flight **passes**, including disarm. Maximum flight
  tick gap is 15.16 ms, maximum motor-output age 14.10 ms, maximum tracking
  error 1.043 m at a commanded one-metre step, and maximum tilt 10.64°.
  No hashed input changed during execution. A 30-minute loaded-prior run and
  a separate 120 s three-axis rate chirp are now running on isolated ports.
  [Compact experiment reports](validation_20260920/sitl_clock_experiments.json).
- The complete firmware patch applies cleanly to a fresh upstream 4.4.3
  worktree; the compiled C integration check passes against that applied copy.
  [Patch and reproduction](../patches/betaflight/README.md).
- A causal, whole-flight-separated closed-loop rate fit uses only `clean_lap`
  and `flat_orbit`. Pooled tau is `[4, 3, 12]` ms, effective delay `[8, 8, 2]`
  ms, and DC gain `[1.0222, 1.0584, 1.0076]`. Many tau/delay pairs score within
  5% of the minimum: individual lag and delay are weakly identifiable. The
  fitting report retains those ranges instead of treating the optimum as a
  precise physical constant. Pitch has only seven excited training windows.
- Frozen rate-model validation RMSE is `[0.0548, 0.0571, 0.0249]` rad/s;
  reserved step-response RMSE is `[0.1276, 0.1492, 0.2286]` rad/s, with yaw
  substantially less accurate in the aggressive flight. Ten-second conditional
  windows are also reported; absent excited pitch windows are marked unavailable.
  The initial report attempt stopped on that absence; the model was unchanged
  when reporting was corrected. This rate surrogate is an **alternative** to
  the firmware-plus-motor plant, never another controller placed below it.
  [Frozen candidate](validation_20260920/closed_rate_candidate.json),
  [evaluation](validation_20260920/closed_rate_evaluation.json).
- Saved the paired Kalibr intrinsics, distortion, extrinsic and time offset
  byte-for-byte for the physical observation contract. The old competition
  camera and competition response parameters remain separate.

### 10:25 UTC — recorded configuration and timing fidelity

- The requested 1800 s endurance run **failed at 346.358 simulated seconds**:
  motor output expired at 54.12 ms. The physics tick gap stayed below 16.28 ms.
  Stable position tracking before the failure does not qualify the run. The
  baseline 120 s rate chirp passed, but its response boundary includes MSP and
  RC smoothing, unlike the blackbox internal-setpoint fit.
- Comparing all four blackbox headers against the baseline EEPROM exposed
  omitted controller/filter settings. A separate historical profile now has
  127 settings read back equal after reboot and passes all 33 firmware checks.
  [Profile, derivation, and limitations](../hardware/calibrations/aigp_drone691460/recorded_controller/README.md).
  The first attempt incorrectly interpreted accelerometer header units and
  encountered PWM's PID-period restriction; that failed result is retained.
- Short 30 s recorded-profile hover/step runs passed at 2 ms and 0.25 ms
  physics steps, with settled RMS position error 5.36 and 5.66 mm. A subsequent
  2 ms chirp escaped the envelope at 1.282 s. The 0.25 ms chirp instead failed
  the 50 ms motor-age check at 6.876 s, and a 0.125 ms attempt failed startup.
  Short hover stability is insufficient evidence of timing fidelity.
  [Compact reports, including failures](validation_20260920/sitl_recorded_experiments.json).
- RC transmission now follows 50 Hz **simulation time**, with physics-step
  choices down to 125 us. Firmware startup is verified by an MSP status reply
  before switching to packet-driven time. The 50 ms watchdog is unchanged.
- Source review found non-owner mutex unlocking in motor notification and a
  TCP lock acquisition for every outgoing UART byte. The candidate firmware
  replaces the former with an atomic notification and lets the TCP worker
  drain UART transmission asynchronously. Its 33 protocol checks pass; two
  finer-step chirps are running. Endurance remains unqualified. The audit
  initially attempted MSP after the validator stopped FDM; the paused clock
  explains that post-validation failure. It now ends that mode after the
  completed checks and uses a fresh process for a separate CLI audit.
- The reserved acceleration evaluation now applies the source-confirmed
  10 Hz PT2 observation filter and excludes its first 100 ms after conditional
  initialization. Candidate versus loaded-prior RMSE is 1.090 versus
  1.215 m/s². The paired window-bootstrap improvement interval is
  **[-0.091, 0.327] m/s²**, which includes zero. Thus the accelerometer does
  **not resolve a clear physical-lag advantage**, despite the candidate's
  better RPM prediction. The earlier direct-force comparison overstated the
  separation. No model parameter was refitted on this reserved flight.
  [Corrected evaluation](validation_20260920/motor_reserved_pt2.json).
- Four integration checks pass: the actual compiled C clock functions,
  actual compiled firmware PT2 versus the observation evaluator, and two real
  loopback UDP freshness/order checks. Scoped Ruff and ty checks pass.

### 10:51 UTC — fine-step chirps and native-plant qualification

- Two asynchronous-UART/Torch chirps failed the unchanged 50 ms wall-time
  watchdog. Instrumentation now preserves worker errors, kernel packet age,
  physics gaps, per-step cost and garbage-collection pauses separately.
- A compiled single-body implementation matches the independent frozen
  Torch plant across six 2000-step trajectories (125 us, 250 us, 2 ms;
  loaded and observed motor hypotheses). Every compared state, rotor speed
  and specific-force value agrees within 2e-10 absolute/relative tolerance.
  The first native implementation still failed: repeated ctypes pointer
  conversion created ownership cycles, producing 60–65 ms gen-2 GC pauses.
  Reusing pointer objects removes that allocation pattern without disabling
  GC or changing the watchdog. A 100,000-step follow-up had median 3.75 us,
  p99 4.90 us, maximum 1.45 ms, and no garbage collections.
- Loaded-prior 120 s chirps now qualify at **both 250 us and 125 us**, including
  continuous arming, confirmed disarm, unchanged input hashes, tracking and
  freshness criteria. Settled coordinate RMS errors are 0.0680 and 0.0664 m;
  maximum motor ages 45.97 and 45.24 ms. A separate 250 us observed-motor
  chirp also qualifies, with settled RMS 0.0732 m and maximum age 42.51 ms.
  [Compact reports, including failures](validation_20260920/sitl_native_experiments.json).
- The first attempt to freeze runtime inputs lost the copied ELF's executable
  mode and failed before flight. The corrected snapshot records file hashes
  and modes. Its **1800 s endurance run remains active**, so no endurance
  success is claimed here. Source development cannot alter its frozen inputs.
- Comparing the frozen hardware rate fit plus the recorded 15 Hz RC PT3
  against SITL produces normalized chirp RMSE of approximately 24% roll,
  10–15% pitch, and **51–52% yaw**. Send/ack times bracket MSP receipt and
  are converted into simulation time. The hardware fit predicts filtered
  gyro from internal setpoint; SITL currently supplies ideal body rate.
  The discrepancy is retained as a model limitation, not fitted away on a
  reserved hardware flight. [Boundary comparison](validation_20260920/sitl_rate_boundary.json).
- Nine integration tests pass: six independent native/Torch trajectories,
  actual firmware C throttle lookup and PT3 versus the candidate command
  contract, and actual firmware PT2 versus the motor observation evaluator.
  Scoped Ruff and ty checks pass for the native harness and evaluator.
  The new physical Isaac training body and action contract remain candidates
  under integration testing; no physical-course training checkpoint is claimed.

### 11:11 UTC — physical training integration and synchronization diagnosis

- The frozen 1800 s asynchronous endurance attempt failed at **140.700 s**
  on a 51 ms physics-exchange stall. GC pauses were below 28 us, so the earlier
  ctypes-cycle explanation does not explain this failure. Maximum reported
  completed-step gap excluded the failing step; the developing harness now
  separately records maximum exchange and round-trip gaps, including failures.
- Optional internal setpoint/filtered-gyro telemetry exposed another failure:
  the asynchronous 250 us candidate developed pitch oscillation and escaped
  the position envelope at 73.371 s. Its telemetry intervals had a 1.08 ms
  p99 and 15.51 ms maximum, despite a 250 us median. CPU/GIL/scheduler coupling
  therefore remains part of the investigation; short successes do not prove
  asynchronous temporal fidelity.
- A lockstep candidate queues FDM for the main firmware thread, freezes time
  between samples, and acknowledges each 125 us sample with its motor output.
  Its first attempt starved SERIAL because only the gyro scheduler pass ran.
  Running the ordinary background-task pass in the same interval resolves
  that failure without modifying the PID equations. The next 30 s chirp
  qualifies, including disarm: maximum round-trip 13.00 ms, exchange gap
  14.51 ms, settled position RMS 0.0147 m. The unchanged 50 ms watchdog remains
  enforced. A 120 s candidate is running; longer lockstep stability is not yet
  claimed. These firmware changes are still under qualification at this entry.
- The separate [physical training contract](physical_training_contract.md)
  now has actual GPU body/contact and nominal/DR end-to-end integration checks.
  The body tests pass mass, inertia, collision dimensions, free fall, torque
  and settled support impulse. The first collision query used a stale CPU
  query transform after a GPU pose write; physical contact independently
  verifies the moving collider. A DR reset test initially supplied a Python
  list to an upstream collection requiring tensor indices; the corrected real
  reset path passes. These are recorded test failures, not removed assertions.
- Shared physical command conversion and RC PT3 agree with compiled firmware
  C. The full paired Kalibr transform and radtan projection agree with OpenCV.
  Stressed recorded camera/IMU ages select past root states with less than
  2 ms added quantization delay. Full contiguous paired traces are archived
  with hashes and train/validation/reserved roles. No detector/VIO error
  distribution is inferred from these recorder-age traces.
- The initial PPO screen is actually running on **512 physical Isaac
  environments**, with separate 39-D actor and 59-D critic inputs. The first
  four iterations produced essentially no gate success. This is a baseline,
  not a promoted policy. Initial launcher attempts failed on a misplaced
  `uv` option and a missing dependency; installing repository-pinned RSL-RL
  3.0.1 preserved Torch 2.7 and NumPy 1.26.4. Source hashes are retained before
  training, and the existing competition policies remain separate.
- The Isaac pytest launcher now emits an explicit test result and posts that
  result to Kit before fast shutdown. Previously Kit could exit zero before
  the wrapper's final `SystemExit`; disabling fast shutdown instead exposed a
  runtime cleanup crash. The current path reports both successful and failing
  real integration results correctly.

### 11:29 UTC — lockstep qualification and unsuccessful policy baselines

- Interim commit `e96beb6` is pushed to `origin/aigp`. The campaign continues.
- The lockstep **120 s chirp qualifies**: zero timeouts, confirmed disarm,
  unchanged inputs, maximum round-trip 6.387 ms and exchange gap 19.015 ms,
  settled position RMS 0.0677 m. A frozen 1800 s run is in progress with the
  same 50 ms limits. A separate observed-RPM-lag hypothesis is also running.
- Firmware-internal telemetry has an exact 250 us PID interval (maximum
  floating-point interval error 2.3e-14 s). Comparing the frozen physical fit
  at that same internal boundary still gives normalized RMS errors of
  **20.2% roll, 7.5% pitch, 52.8% yaw**. Timing correction therefore does not
  resolve the yaw model discrepancy. No hardware parameter is refitted.
- The complete patch applies and builds from a fresh pinned upstream checkout.
  That build passes all 33 existing configuration/protocol checks. A real
  lockstep fault test disarms after **5.011125 simulated seconds** of RC loss
  while physics continues. A deliberate 71 ms physics pause triggers the
  external watchdog. Compiled real clock functions and loopback transport
  tests cover frozen time, matching sample IDs, absent replies, stale receive
  timestamps, and paused physics. [Evidence](validation_20260920/sitl_lockstep_experiments.json).
- The first 512-environment PPO screen completes 10 iterations / 655,360
  transitions with unchanged source hashes. Deterministic first-episode
  evaluation on 128 randomized starts scores **0 gates**, with 99 stalls and
  29 flyaways; terminal altitude is 16.23–32.84 m. Its actor export, including
  normalization, matches inference exactly. It is not a usable racing policy.
- A fresh hover-mean initialization reduces the constant-policy evaluation
  reward loss from -67.48 to -10.23, but still scores zero gates as expected
  without steering. A second 10-iteration screen changes the initialization
  mean, output weights and exploration jointly; it is not an isolated test
  of any one of those factors. Its source remains unchanged, and a frozen
  pre-correction package preserves its evaluation model.
- Direct collective comparison exposes a missing training-surrogate stage:
  the real profile applies thrust linearization and throttle boost after RC
  smoothing. The source `thrust_linear=40` equation explains all seven actual
  SITL steady-state outputs from RC1100–1400 within the firmware's one-PWM-unit
  truncation. The historical blackbox records boost5/cutoff15Hz, but does not
  encode thrust linearization; value40 comes from the current exported profile.
  Both original training screens remain pre-correction evidence. The corrected
  collective filter is now being checked against compiled firmware and PhysX.
- The initial hover-checkpoint exporter called RSL's save before its logger
  was initialized. The checkpoint was written, but evaluation setup did not
  finish and Kit cleanup stalled. The owned process was stopped; reloading
  that checkpoint completed evaluation. The exporter now writes its explicit
  initialization checkpoint and reports exceptions before closing the env.

### 11:52 UTC — collective correction, policy transfer checks, endurance failure

- Interim `2ff23b1` is pushed. The campaign remains active until 17:08:30 UTC.
- The corrected collective transition matches 850 samples from compiled
  upstream PT3, PT1 boost and thrust-linearization functions within 3e-6.
  All three command integration tests pass; actual nominal and randomized
  PhysX integration tests also pass. Historical boost settings are supported
  by blackbox headers, while thrust linearization40 is explicitly sourced
  from the current export. [DC evidence](validation_20260920/collective_boundary.json).
- The pre-correction hover-initialized ten-iteration policy is evaluated in
  its frozen original package: 16 gates across 128 first episodes, no course
  completions. A corrected static-hover initialization uses RC1195. Its
  32-episode jittered evaluation scores one incidental crossing and no course
  completion; this constant actor cannot steer. The corrected nominal policy's
  checkpoint10 scores 26 gates across 128 first episodes, no completion.
  An 80-iteration, 1024-environment run is active with unchanged model inputs.
  [Early policy results](validation_20260920/policy_initial_screens.json).
- The standalone CPU adapter matches actual Isaac 39-D observations and
  integer RC commands. Its oriented body/gate-box collision check agrees
  with 300 actual PhysX queries, including 151 overlaps. Actual exported actors
  now run through integer MSP, recorded-profile firmware and the native plant:
  the constant actor reaches the floor at 9.68 s; checkpoint10 contacts gate0
  at 2.78 s. Both preserve input hashes, remain armed until commanded disarm,
  and have no transport timeout. Neither succeeds at the course.
- Policy-runner setup attempts retain a missing Python path and an occupied
  port failure without touching the other workload. A later preflight stalls
  with RXLOSS/ANGLE/BOOTGRACE; the next instrumented attempt and the learned
  actor attempt boot successfully. This intermittent startup remains unresolved.
- The frozen 1800 s lockstep endurance attempt stops at **332.83475 simulated
  seconds** on a **71.003 ms physics exchange gap**. Prior tracking is stable
  (0.0134 m settled RMS); maximum RTT is 27.819 ms, zero ACK timeouts and GC
  pauses below 18 us. Long-duration stability is therefore still unqualified.
  Added thread/process CPU and page-fault diagnostics preserve the 50 ms limit.
  A new 30 s chirp passes, followed by another frozen 1800 s diagnostic run.
  Native host wakeup probes run separately to distinguish Python computation
  from scheduler delays.
- Prior chirps briefly exceed the static-fit command envelope during the
  first 25–34 ms because calibration ends at RC1700. The new harness settles
  at its measured hover command for 0.5 simulated seconds before releasing the
  held body. The old reports remain valid transport/tracking evidence but do
  not establish whole-trajectory operation inside the fitted command range.
- Evaluation now hashes source inputs before/after, includes first-episode
  masks in diagnostic traces, and limits action extrema to those episodes.
  Earlier aggregate episode metrics already excluded automatic resets, but
  their raw sampled traces do not have these masks and require that caveat.

### 12:05 UTC — matched policy trials and cold-boot phase correction

- `cbc1da8` is pushed with the collective correction and initial policy
  evidence. Checkpoints 20/40/60 score 43/0/0 total gates across the same 128
  deterministic first episodes. No complete course is observed. The declared
  [continuation comparison](physical_training_comparison_20260920.md) separates
  nominal training, existing DR, and a longer discount horizon. Before starting
  these arms, an instrumented stochastic-versus-mean evaluation is checking
  whether allocator clipping explains the training/deployment discrepancy.
- The learned actor passes actual CPU/GPU inference comparison, 300 PhysX box
  overlap checks and 20-gate-plus-finish scoring agreement. Matched-start trials
  use exactly equal actor/normalizer weights and initial observations differing
  by at most 3.6e-7. Checkpoint 10 hits the frame at 2.76 s in Isaac and 2.78 s in SITL;
  position RMS differences are 1.9/0.9/4.3 cm. Checkpoint 20 passes one gate in
  Isaac but none in SITL, then both reach the floor at 3.92/3.68 s. Their common
  interval position RMS differences are 1.9/7.7/6.7 cm. These short unsuccessful
  flights establish neither course robustness nor physical transfer.
  [Matched results](validation_20260920/policy_transfer_initial.json).
- Repeated actual cold boots reproduce the readiness problem in 3/20 trials.
  Diagnostics show arbitrary inherited gyro phase; a fixed packet clock can
  repeatedly leave inadequate slack for background/RX scheduling. Aligning
  the gyro schedule to the first FDM sample gives 20/20 readiness, arm and
  disarm passes with unchanged inputs. A 100-boot sweep is running. The complete
  patch applies/builds from a new pinned checkout; fresh firmware fault tests,
  legacy checks and a 120 s chirp are in progress. This correction affects only
  the explicitly enabled simulator lockstep transition.
- Two independent native 125 us wakeup probes each run 1200 wall seconds with
  no gap above 10 ms: maximum 8.77 ms on CPU 2 and 7.98 ms on CPU 14. This does not prove
  the cause of the earlier 71 ms physics pause; it narrows the evidence beyond
  merely attributing the failure to host load. The diagnostic endurance run
  has passed the prior 332.8 s failure point and continues with the 50 ms limit.
- The new hover-settling chirp keeps all motor commands inside the static-fit
  range: observed per-motor extrema span 0.27347–0.37406, zero excursions. Earlier
  calibration-release excursions remain retained and explained.

### 12:16 UTC — completed prefix and exploration-induced lift diagnostic

- The 80-iteration nominal prefix completes 10,485,760 transitions with unchanged
  inputs. Its final checkpoint 79 scores 68 gates across 128 deterministic first
  episodes, mean reward 2.96, and zero complete courses. Early regression therefore
  did not predict the final screen, but neither result qualifies a racing policy.
- Checkpoint 60 with its learned Gaussian exploration lasts 8.67 s on average
  and scores 25 gates; its deterministic mean lasts 1.56 s and scores zero. Force
  instrumentation finds a median 0.985 m/s² of extra collective from independent
  rotor-force clipping in sampled episodes, versus essentially zero for the mean.
- A controlled actual-PhysX experiment separates the cause. At fixed normalized
  collective -0.4828951, constant commands produce 8.433 m/s². Adding only collective
  noise raises this to 8.534. Adding only rotation noise raises it to 9.580, with
  55.7% of physics samples saturated: **1.147 m/s² is introduced by allocation**.
  This is a model diagnostic, not a newly identified physical effect. A second
  experiment uses matched CPU-generated noise streams, and actual Betaflight
  counterparts start at 20 m to retain the complete four-second falling trajectory.
  Continuation training waits for this model check; no correction is yet selected.
- The aligned 120 s chirp qualifies with 0.0684 m settled position RMS, 14.24 ms
  maximum exchange gap, 6.14 ms maximum RTT and zero timeouts. The fresh phase-patch
  build passes all 33 legacy checks and the actual RC-loss/pause fault test
  (disarm after 5.003125 simulated seconds). A validation attempt without starting
  its local firmware reports the missing listener; the corrected owned lifecycle
  runs the full checks. Both frozen 1800 s endurance runs continue.


### 12:35 UTC — bounded allocator comparison and continuing endurance diagnosis

- The independent 100-boot sweep finishes **100/100** ready/arm/disarm passes,
  including clean RC-thread shutdown and unchanged inputs. This adds repeated
  cold-start evidence to the aligned 120 s chirp and fresh-build fault checks;
  it does not qualify sustained flight by itself.
- Correct the prior RNG statement: batching `randn(200,4)` does not reproduce
  200 sequential `randn(1,4)` calls. The original second diagnostic remains valid
  within PhysX, but cannot supply paired cross-runtime evidence. Diagnostic03
  and subsequent comparisons use sequential CPU streams; every raw action in
  all 16 actual-firmware trials matches exactly. Original reports are retained.
- Four seeds × constant / collective-only / rotation-only / combined noise
  complete four simulated seconds through actual Betaflight, with unchanged
  inputs and confirmed disarm. Independent clipping overpredicts collective by
  0.881 m/s² MAE in the rotation-bearing trials. Preserving collective and scaling
  differential rotor forces reduces that error to 0.386 m/s². Firmware itself
  adds lift, so the remaining underprediction is explicit. Up to 1.6% of the
  post-transient high-noise samples are below the static motor-fit domain.
  A lower-noise replication is in progress; no out-of-domain samples are removed.
- The conservative projection improves high-noise roll/pitch rate agreement
  slightly but worsens yaw: rotation-only RMS errors change from
  [0.221,0.128,0.267] to [0.217,0.111,0.296] rad/s. This is a tradeoff, not universal
  model agreement. It does not reproduce transient rotor-inertia/mixer coupling.
  Actual nominal and DR action/PhysX integration tests pass in 17.47/16.51 s.
- Before continuation starts, the declared comparison is amended to three equal
  128-iteration arms: frozen original clipping control, preserved-collective
  nominal, and preserved-collective DR. All use the identical checkpoint79,
  fresh optimizers, seed20260924 and 1024 environments (16,777,216 new transitions
  per arm). The gamma ablation is deferred. All actors are screened on the same
  frozen nominal preserved-collective plant, then checked in actual SITL.
- The first snapshot launch omits `calibrations/` and fails before training.
  Logs and manifests are preserved. New complete snapshots02 include camera,
  controller and timing artifacts, and all three arms successfully load the
  common prefix. Automatic scheduled first-episode screens retain every result.
- Endurance07 is rejected at 506.325 simulated seconds: 144.449 ms exchange gap,
  of which 143.783 ms is physics-thread CPU time. Maximum RTT is 9.514 ms, zero
  ACK timeouts, and tracking remains accurate (0.00505 m settled RMS). The 50 ms
  threshold is unchanged. Endurance06 continues beyond 1000 simulated seconds.
- New endurance08 records wall/thread CPU durations separately for control,
  FDM encoding, exchange, telemetry, plant stepping, trace recording and envelope
  checks. NumPy requests transparent huge pages by default on this local runtime;
  the process has resident huge pages and the kernel permits synchronous
  compaction. That is a hypothesis for the CPU-time spikes, not an attribution.
  Endurance09 uses identical frozen code/firmware, the same CPU affinity, and
  only `NUMPY_MADVISE_HUGEPAGE=0` as the intervention. Both retain all trace samples,
  physics steps, fault checks and strict watchdogs. No system-wide setting changes.


### 12:38 UTC — low-noise tradeoff and localized logging stall

- All 16 lower-noise firmware trials complete with **zero** sampled motor
  commands outside the static-fit domain. This replication does not show a
  universal advantage for collective preservation: rotation-bearing collective
  MAE is 0.0568 m/s² for original clipping and 0.0996 for preservation. Rate RMS
  errors are similar, approximately 0.10/0.047/0.085 rad/s. The high-noise benefit
  and low-noise regression are both retained in the paired comparison. Selection
  cannot rely on a single favorable noise regime.
- Endurance06 also fails, at 1036.464 simulated seconds, with a 221.341 ms gap
  almost entirely spent in physics-thread CPU execution. Endurance08 localizes
  its failure at59.280s to **flight trace recording**:267.993 ms wall and267.933 ms
  CPU; firmware exchange, encoding, telemetry and plant steps each stay below10ms.
  These remain failed endurance results even though tracking is accurate.
- A separate four-round,1GiB recording microbenchmark does **not** reproduce
  the stall with either NumPy page policy: maxima0.425ms with huge pages and
  0.475ms without, no major faults. Thus huge-page compaction remains unproven.
  The no-huge-page endurance09 continues; default-policy endurance10 adds timing
  for each recorded field and allocation addresses to isolate the actual cause.
- Six real-loopback/actual-firmware transport and fault tests pass in28.12s
  after instrumentation. No watchdog threshold or physical acceptance criterion
  is relaxed. Source-frozen training and scheduled checkpoint screens continue.


### 12:48 UTC — page-boundary evidence and gate-transition parity

- Interim commit `50a225a` is pushed; campaign work continues to17:08:30UTC.
- Endurance10 localizes a524ms pause to writing the three body-rate values at
  row328703. The write starts eight bytes before a2MiB boundary and ends16bytes
  after it. This is direct evidence of the stalled operation and its address,
  not yet a kernel call-stack proof of compaction. The no-huge-page endurance09
  and pre-touched-buffer endurance11 continue under unchanged50ms limits.
- Local NumPy source checks the huge-page environment switch at import time.
  The [NumPy documentation](https://numpy.org/doc/2.0/reference/global_state.html)
  documents this process-level control. The
  [kernel THP documentation](https://www.kernel.org/doc/html/v6.7/admin-guide/mm/transhuge.html)
  explains that the observed `madvise` defrag policy can enter direct reclaim;
  this supports the mechanism under investigation without replacing the tests.
  No kernel setting is modified. The prefault experiment writes every trace page
  before starting the physics thread; it preserves all recorded samples.
- The CPU/Isaac adapter test now checks the current/lookahead corner pair on
  every gate-crossing frame and the following frame, not just final gate counts.
  Isaac's command poses lag its index increment by one policy frame. The SITL
  runner now captures corners before course advancement to match that timing.
  The actual integration test passes in5.41s, including300 PhysX overlaps and
  the20-pass-plus-finish sequence. Training snapshots remain unchanged.
- Prefix79 actual-SITL fixed-start probes are running with the corrected timing
  and process-local huge-page advice disabled. The first three finish transport
  and disarm correctly, remain inside the motor-fit command range, but score
  zero gates (gate0 floor8.22s; gate1 stall7.64s; gate2 stall7.62s). These retain
  the unsuccessful transfer evidence; longer training is not assumed to solve it.
- A conditional equal-budget gamma comparison is declared before the first
  continuation checkpoint32 is evaluated. It starts from the fixed final
  preserve-nominal checkpoint if the current three arms finish by14:30UTC.
  The paired noise [figure](validation_20260920/collective_noise_comparison.svg)
  retains the improvement, counterexamples and out-of-domain qualification.


### 13:00 UTC — prefix transfer correction and local buffer test

- Correct a campaign-journal/user-update summary: prefix79's fourth (handoff)
  SITL trial passes **two gates** before contact at6.70s. The three individual
  approach starts pass zero. The already-committed structured report records
  the two gates correctly. All four trials complete transport and disarm,
  preserve input hashes, and keep motor commands inside the fitted range.
- The original-clipping continuation checkpoint32 passes at least one gate in
  every one of128 deterministic first episodes on the common evaluation plant:
  197 total gates, maximum4,0complete courses. Actual Betaflight counterparts
  are running. Sampled training reward is not substituted for this evaluation.
- A buffer-local candidate allocates recording arrays from private anonymous
  mappings marked `MADV_NOHUGEPAGE`; it does not change NumPy's global policy.
  An actual20,000-packet UDP telemetry test crosses the2MiB boundary, verifies
  every recorded value and the kernel's`nh`mapping flag, and measures25.3us
  maximum drain time. All seven recording/transport/real-firmware fault tests
  pass in28.74s, includingRC-loss disarm at5.015125simseconds and the deliberate
  physics-pause rejection. Its frozen1800s endurance13 is in progress.
- The one-hour simulated observed-motor endurance12 retains full physics-state
  recording and the strict watchdog, with optional internal rate telemetry off.
  It uses process-local NumPy huge-page advice0. Endurance09(page advice0) and
  endurance11(pre-touched buffers with default advice) continue independently.

### 13:09 UTC — three-gate matched transfer and interim buffer commit

- Original-clipping continuation checkpoint32 passes3/1/1/1 gates from the
  fixed gate0/gate1/gate2/handoff starts in actual Betaflight. Terminations are
  floor12.34s, contact2.48s, floor3.26s and contact3.86s. All four complete
  transport and disarm, retain input hashes, and remain inside the motor-fit
  range. No complete course is claimed. The NumPy environment switch is
  deliberately1; only the recording buffers opt out through their own mappings.
- A matched Isaac start with exactly the same normalized actor also passes
  three gates and reaches the floor at12.74s. Initial observation difference is
  3.58e-7. Across the common12.3s interval, position RMS differences are
  0.250/0.138/0.039m and maximum position distance0.516m. The trajectory plot
  was visually checked. This is cross-simulator evidence, not physical transfer.
  Compact actual reports are committed as `policy_clip32_sitl.json` and
  `policy_clip32_matched_transfer.json` in the validation evidence directory.
- The common checkpoint32 screen scores197/181/240 total gates for
  clip/preserve-nominal/preserve-DR, respectively, in128 first episodes each;
  every arm has zero complete courses and exact export parity. Four fixed-start
  actual-SITL trials for the DR actor have started using the identical harness.
- Buffer-local allocation, its UDP integration test and the policy runner pass
  scoped Ruff and ty. The new screen CLI records explicit arm/step/deadline
  schedules; the conditional horizon watcher now waits for its declared
  0/64/127 checkpoints, with a16:30UTC latest evaluation-start deadline to
  preserve final-validation time. Frozen training/evaluation source is unchanged.
- Endurance09/11/12/13 are still running. The actual long-run evidence remains
  pending; the buffer change is not labeled endurance-qualified at commit time.

### 13:16 UTC — retained roundtrip failure and independent yaw-prior check

- Interim4222852 is pushed. Endurance12 subsequently fails at296.804125simseconds
  on a75.232ms roundtrip, with unchanged inputs and settled position RMS0.0050m.
  Its largest preceding exchange gap is27.76ms; no recorded trace-field write
  exceeds3.8ms. The failed exchange throws before its old stage timer completes,
  so this failure cannot be attributed to the earlier long recording writes.
- New source14 records slow roundtrips before raising: send/select/receive
  durations, thread/process CPU time, cumulative scheduling counters and the
  kernel-stamped packet age. Eight actual UDP/firmware tests pass in32.41s.
  An actual20ms delayed reply produces20.149ms select wait and0.147ms thread CPU;
  RC loss disarms at5.002625simseconds and the72ms physics pause is rejected.
  Endurance14 repeats the3600s observed-motor request with these diagnostics and
  buffer-local no-huge-page mappings, retaining full8kHz states and50ms limits.
- DR continuation checkpoint32's four fixed SITL starts score2/0/1/2 gates,
  all ending in contact at6.74/6.20/5.68/6.58s. All transport/disarm and input
  integrity checks pass, with no motor-fit excursions. This differs from the
  favorable common Isaac screen and remains part of the transfer evidence.
- The final held-out runner is waiting with its schedule written before actor
  selection. It covers all five comparison arms and the six declared scenarios;
  no held-out or reserved policy evaluation has started yet.
- The native physical baseline omits the source E31 yaw-damping prior0.38/s.
  An explicit optional native damping term now permits a paired120s chirp
  comparison at0 versus0.38/s, without changing other priors, controller gains
  or the frozen training source. Ten compiled-plant integration checks pass
  in9.44s: six original Torch-reference trajectories and four independent
  continuous angular-momentum solutions, including driven yaw and free decay.
  Both actual firmware experiments are declared before their results; neither
  is a fitted replacement for the hardware closed-loop response.

### 13:25 UTC — reward audit passes; scheduling failure retained

- The actual Isaac reward audit passes in18.40s. Its fixture positions the body
  before each of20 individual gate crossings, then uses actual500Hz PhysX motion
  and the ordinary manager step. Each passage pays exactly10 on the following
  policy frame, for200 total; progress remains bounded by twice displacement.
  The alternative upper opening, separate timing line, termination and reset are
  exercised. This validates event bookkeeping, not a policy completing two laps.
  No reward or training-source correction is indicated by this audit.
- Matched DR32 gate1 fails in both engines: zero gates, contact6.32s in Isaac
  and6.20s in SITL. Initial observation error is7.15e-7; position RMS differences
  are0.038/0.028/0.065m across6.1s. The plot was inspected and the unsuccessful
  actor behavior is retained alongside the cross-model differences.
- Endurance13 fails at476.238625simseconds on a60.948ms exchange gap. The slow
  stage is the native plant call:60.329ms wall versus0.100ms thread CPU. The
  entire gap consumes0.696ms thread CPU and0.759ms process CPU. This differs
  from the prior CPU-heavy recording writes; buffer-local page advice alone
  has not qualified endurance. Its maximum preceding roundtrip is11.17ms and
  settled tracking RMS0.00505m; neither rescues the failed qualification.
- A separate source16 experiment declares explicit CPU affinity: physics on0,
  firmware on1(they are SMT siblings of one P-core), service threads on17/23
  (E-cores). It waits for the owned yaw experiment to release that core, then
  requires a30s smoke qualification before starting1800s. All recorded samples,
  dynamics and50ms watchdogs remain. The kernel reports actual thread affinity;
  no scheduler privilege, exclusive-core guarantee or changes to other jobs are
  assumed. Existing endurance09/11/14 retain their original launch conditions.

### 13:31 UTC — yaw-damping counterexample and pending GIL comparison

- Both declared120s firmware chirps qualify with unchanged inputs. Baseline
  zero damping gives settled tracking RMS0.06760m; the E31 prior0.38/s gives
  0.06875m. The prior does not explain the yaw response mismatch: conditional
  yaw RMS is0.110403 versus0.110868rad/s, normalized0.52460 versus0.53105.
  Roll/pitch remain near0.197/0.071 normalized RMS. The small difference is not
  treated as statistically established. The frozen baseline and physical prior
  stay separately labeled; training continues on its hardware response fit.
- Earlier observed-motor-lag telemetry improves normalized yaw error to0.283
  while worsening roll/pitch to0.339/0.140, versus approximately0.20/0.07 for
  the loaded prior. Thus no single successful axis establishes the physical
  motor-lag interpretation or solves all cross-model discrepancies.
- The fixed-affinity source16 smoke run has started. A one-change source17
  hypothesis replaces `ctypes.CDLL` with `ctypes.PyDLL` for the short, nonblocking
  native math call. The [Python ctypes documentation](https://docs.python.org/3/library/ctypes.html#ctypes.PyDLL)
  distinguishes their interpreter-lock behavior. This tests whether avoiding
  release/reacquisition around that call helps the measured wait; it is not
  evidence that the earlier stall was caused by the GIL.
  The actual source17 binary/interface passes all ten reference/analytic
  trajectories in9.52s. Its separately recorded smoke/endurance sequence waits
  for source16, uses the same CPU layout and50ms limits, and starts by15:30UTC
  or records an omission. No production adoption or endurance claim is made.

- Source16's30s smoke qualification passes: settled RMS0.00503m, maximum
  position error1.042m, tilt10.62degrees, no ACK timeouts, maximum roundtrip
  21.59ms and exchange gap22.08ms. Kernel affinity confirms physics0, all four
  firmware/supervisor threads1, services17/23. Its1800s continuation is active.
  Several16ms slow replies were already in the kernel receive queue for about
  15ms before Python consumed them, with approximately0.11ms thread CPU time.
  This localizes those successful-but-slow samples to receipt/scheduling delay;
  it does not identify the cause of an earlier failed run without such stamps.

### 13:46 UTC — untrimmed torque model fails recorded-flight consistency

- The new conditional angular-momentum audit uses recorded rotor speeds, fixed
  bench inertia and torque priors, and nonoverlapping 0.3-second windows. It fits
  no offsets, delays, filters or parameters. The compiled native plant supplies
  independent trajectories for two integration tests, which pass in 4.93s.
  Halving the native integration step halves the momentum residual; dropping
  rotor inertia increases it by more than 25 times.
- The first recording attempt exposed a coarse/fine quality-cohort mismatch
  (271 versus 270 windows) and stopped before reporting metrics. Attempt02
  applies the same declared quality gates once at 0.5ms and uses every second
  sample for the 1ms quadrature comparison. Both attempts remain in the log.
- Across clean lap, flat orbit, validation orbit and step response, baseline
  roll RMSE is 1.359/2.015/4.482/1.576 rad/s and pitch RMSE is
  8.675/4.205/7.144/7.701 rad/s. Pitch bias is 3.49–7.26 rad/s per window.
  Quadrature refinement changes predictions by only 0.015–0.031 rad/s RMS in
  roll/pitch. The 0.38/s yaw prior improves three flights but worsens validation
  yaw from 0.229 to 0.278 rad/s. All variants and windows are retained.
- A direct 101-row-per-flight check against the official decoded CSV gives
  zero gyro discrepancy and less than 2.3e-13 rad/s rotor-speed discrepancy.
  The decoder already reports radians/second; electrical RPM uses seven pole
  pairs. Source E13 verifies FLU gyro and the canonical motor reorder 3/1/0/2.
  All four signal archives still match the original frozen analysis hashes.
- Source E32 explicitly requires unequal-hover-trim removal and per-maneuver
  bias, reports maneuver-dependent roll effectiveness, and leaves pitch
  unmeasured. The result therefore rejects the *untrimmed complete model*,
  without proving individual bench measurements wrong or identifying the
  missing mechanism. No validation trim is fitted away, and the effective
  closed-loop actor-training model remains unchanged. The six-panel plot was
  rendered and visually inspected; compact results and the unit audit are
  retained under `docs/validation_20260920/`.
- The nominal continuation's checkpoint96 screen improves to 489 gates across
  128 first episodes (3.8203 mean), still with zero complete courses. Long SITL
  qualification and the declared training/held-out sequence remain active.

### 13:56 UTC — first complete 30-minute SITL qualification

- Endurance09 exits successfully after 1800.000 simulated seconds, 4833.81 wall
  seconds, and 14,400,001 full flight-state samples. It uses frozen source08,
  phase-aligned firmware, loaded 6/11ms motor dynamics, process-local
  `NUMPY_MADVISE_HUGEPAGE=0`, no prefault, and CPU set 8/10/12/22. All inputs
  remain unchanged. The 50ms watchdog is unchanged: zero ACK timeouts, maximum
  exchange gap 39.494ms, maximum roundtrip 31.133ms, and maximum output age
  12.239ms. The final firmware disarm succeeds.
- The requested 1m position steps, 2m/s sustained wind and 1m/s velocity impulse
  complete. Maximum position error is 1.04284m, maximum tilt 10.63985 degrees,
  and settled component-wise position RMS 0.07067m against the declared 0.5m
  threshold. The sustained wind contributes steady offset; this full-duration
  metric is not directly comparable to failed runs ending before that event.
- A bounded-memory audit reads every float in all 12 flight arrays and all
  five internal-rate arrays, completing each ZIP member's CRC check. All values
  are finite. Flight timestamps retain 125us spacing and all 7,244,953 internal
  telemetry samples retain 250us spacing to below 2.1e-13s interval error.
  Independently recomputed tracking metrics match the flight report. All flight
  motor commands remain within the calibrated static command envelope.
- This pass qualifies the stated frozen configuration under this observed host
  load. It does not retrospectively qualify failed attempts, the newer
  buffer-local mapping/pinning variants, a learned policy, or real hardware.
  Endurance11/14 and the pinned/PyDLL comparison continue separately.
- The voltage coverage audit retains 0.061/0.063/1.94/9.70% outside the frozen
  22–25V DR range in powered samples from the two training, validation and
  reserved flights. The original static-fit gates give 0.023/0.0045/1.36/3.02%.
  E28's separate 20.8V bag hover and unresolved lower thrust/mass ratio remain
  outside this training envelope. No bounds are changed after reserved-data
  inspection. Final actual-SITL sensitivity checks are declared before actor
  selection: the same handoff at 20.8V, and at nominal voltage with observed lag.
- The final actual-SITL runner is waiting for the immutable actor selection.
  It will evaluate every selected arm on all four primary fixed starts before
  the two sensitivity conditions, retaining failures and deadline omissions.
  Episode-summary tooling has processed all 1536 completed screening episodes,
  verified matching initial states for paired contrasts, and rendered an
  inspected screening plot. It does not select actors on held-out results.

### 14:06 UTC — reproducible dependency archive; pinning alone fails

- All three allocator arms finish their 16,777,216-transition continuations
  successfully with unchanged source and common-prefix hashes. Completion times
  are 13:57:08, 13:59:14 and 13:59:47 UTC. Both declared horizon arms start at
  approximately 14:00 from the fixed nominal checkpoint127, with fresh optimizers
  and identical settings apart from gamma. Final allocator screens continue.
- A 72,059-byte dependency archive retains 37 exact source/configuration files,
  including the tested controller EEPROM. All extracted hashes match; 32 files
  also match the endurance09 input manifest directly. A 30-second actual flight
  using the extracted archive and reconstructed historical harness passes:
  maximum exchange gap 7.970ms, maximum roundtrip 5.351ms, zero timeouts,
  settled RMS 0.00505m, unchanged inputs and successful disarm. Every archived
  sample and independently recomputed metric passes the streaming audit.
  This is a packaging/integration test, separate from the 1800-second result.
- The explicit-affinity CDLL endurance fails at 725.247125 simulated seconds.
  The exchange gap is 50.076773ms, exceeding the exact 50ms threshold; it is not
  rounded into a pass. The previous roundtrip is 49.714479ms, including a
  49.622495ms select wait. Its reply is only 0.089877ms old at receipt, and the
  gap consumes 0.466ms thread CPU. This sample points upstream of Python receive
  processing, unlike earlier replies that waited in the kernel queue. No unique
  firmware/OS cause is established. All sources remain unchanged.
- The declared PyDLL counterpart passes its 30-second smoke check and begins
  the 1800-second continuation. It retains the same CPU layout, full recordings
  and exact watchdog. This native-call hypothesis does not necessarily address
  the newly observed late-arrival mechanism, and remains unadopted in the main
  runtime. All favorable and adverse scheduling results are retained together.

### 14:24 UTC — second endurance pass and policy transfer limits

- Endurance11 completes 1800 simulated seconds and 14,400,001 states in
  5851.14 wall seconds. Historical snapshot11 uses prefaulted NumPy arrays with
  default huge-page advice. Its 50ms limits remain unchanged: maximum exchange
  gap 49.584ms, maximum roundtrip 49.004ms, zero timeouts, successful disarm and
  unchanged inputs. Settled component RMS is 0.070642m, maximum position error
  1.04476m and maximum tilt 10.5377 degrees. The complete archive audit checks
  605,185,931 finite values, ZIP CRC, clock spacing and independent metrics.
  The timing margin is narrow. New endurance15 tests current buffer-local
  mappings plus prefaulting, with the same full recording and watchdog.
- PyDLL endurance fails after 299.956625 simulated seconds on a 53.968319ms
  gap. Record preparation takes 48.836398ms wall time but 0.184508ms thread CPU;
  PyDLL is not adopted. Observed-lag endurance14 also fails, at 925.31725s of its
  requested 3600s: an 88.899226ms roundtrip includes 88.803167ms in send. Neither
  result qualifies, and neither establishes a unique kernel/firmware cause.
- All allocator checkpoint127 screens finish. Mean gates are 2.3594/12.0234/
  4.2109 for clipping/nominal/DR, with 0/13/0 completed courses out of 128 each.
  The first horizon screens give 2/128 and 27/128 completions; both arms still
  train, so these are intermediate selection data. Every screen verifies
  unchanged inputs and exact GPU export parity.
- The screen reset distribution contains 34 near-identical handoff copies and
  94 jittered approaches: 95 distinct initial state/gate combinations after
  rounding each component to four decimals. In the nominal127 screen, eight
  of 34 handoff copies finish. They do not demonstrate handoff robustness.
  Summary metadata and the contract now expose repeated states; the declared
  held-out handoff scenario already perturbs pose and velocity. Frozen training
  and selection procedures are unchanged. The updated screen plot is inspected.
- The fixed nominal127 actual-SITL diagnostic scores 10/1/0/2 gates from its
  four starts. Gate0, gate1 and handoff end in contact; gate2 instead fails on
  a 65.566ms roundtrip at 0.46625s and is retained as a transport failure.
  Gate0 exceeds the fitted motor-command ceiling on at least one motor in
  0.0602% of physics steps;
  the other starts have no excursions. An identical-start Isaac gate0 trial
  is running to quantify divergence without changing checkpoint selection.
- Actor packaging verifies source/checkpoint hashes, recorded observation
  replay on CPU, and exact artifact copy. Actual clip127 and nominal127 exports
  pass 511/1637 replay samples with maximum error 4.77e-7/7.15e-7. The manifest
  documents included normalization, the 39-D input, clipped four-action RC
  conversion and 50Hz timing; physical qualification remains false. Preview
  packages do not replace the final frozen selection.

### 14:36 UTC — matched actors complete Isaac courses but fail SITL

- Both nominal127 matched-start Isaac trials complete 20 ordered gates and
  the finish: gate0 at 37.76s and handoff at 37.74s. Their actual-SITL counterparts
  contact a frame after 10 gates at 19.10s and two gates at 4.20s. Actor weights
  are identical; initial observations differ by at most 3.58e-7/2.38e-7.
- Gate0's common 19s interval has position RMS 0.460/0.497/0.127m, maximum
  separation 1.442m and attitude RMS 7.82 degrees. Handoff's common 4.1s interval
  has position RMS 0.154/0.209/0.066m, maximum separation 0.420m and attitude RMS
  4.54 degrees. New early-interval summaries expose growth before contact;
  feedback changes the commands, so these are not open-loop plant-error fits.
  Both trajectory figures are inspected. The handoff comparison was initially
  invoked before its report existed; it stopped without output, then completed
  after the actual Isaac process finished.
- The consolidated endurance report retains all 14 finished attempts requesting
  at least 1800s: two qualified configurations and 12 failures. Current run15 is
  explicitly pending. Timed-clock predecessors and all failed lockstep buffer/
  scheduling interventions remain included. These different configurations and
  changing host loads cannot be pooled into a reliability probability. The
  summary independently checks recorded acceptance metrics for both passes;
  full archive audits remain separately identified.
- Resource inspection finds the original snapshot01 low-noise diagnostic still
  consuming a CPU core and 1202MiB of GPU memory two hours after its recorded
  missing-calibration exception. Its PID, command, working directory and absent
  report are verified before SIGTERM; the process exits and its failed log is
  preserved. The corrected snapshot02 experiment had already completed and is
  unchanged. No unrelated job is interrupted.
- The README now leads directly to the physical contract and corrected handoff
  tasks, with short links to historical evidence and reproduction. A fresh
  origin fetch leaves the richik-dev baseline unchanged. The two horizon arms,
  scheduled screens, strict endurance15, and frozen-selection evaluation
  runners continue. No policy is physically qualified by these results.

## 14:39–14:52 UTC — user-directed Costa Mesa and actual Betaflight training

The user explicitly requires Costa Mesa gates/course, integration of both
Rohan and Richik branches, and learning-policy commands through Betaflight.
The old handoff map and surrogate-only training are superseded, regardless of
the earlier map-source interpretation. Default active route is Richik's latest
`aigp_costa_mesa_2lap_splits.yaml` with Ben's gate USD. An optional route
clarification remains pending; work proceeds on this explicit existing route.

Stopped the two unfinished horizon training jobs and the pending old final
selection/evaluation schedulers at 14:39; exact owned PIDs, checkpoint hashes
and supersession records are retained in `user_direction_1439.json`. Completed
three-arm checkpoints and all earlier results remain unchanged. No held-out
final evaluation was silently substituted or claimed complete.

Richik tip e8053899a867 is already an ancestor. Rohan c181570 was merged by
porting his old root-package modules into `drone_racer/envs/rohan/`, restoring
its direct-motor experiment dependencies, retaining the current Isaac 5.1
setup and package paths, and porting semantic tags plus non-colliding invisible
waypoints without scale hacks. Current physical training does not use that
historical direct-motor action. Actual Isaac tests: 30 registration/config
constructions and real USD visibility/collision/semantic check pass (2 tests,
0.78 s; log `rohan_merge_integration_02.log`). The first test attempt exposed
a test filter assuming all Gym entrypoints were strings; fixed explicitly.
Ruff passes with the Isaac SceneEntityCfg immutable-default declaration.
Ty was run and reports 122 diagnostics in imported historical modules,
primarily dynamic configclass replace methods and disabled optional terms;
these are retained as unqualified historical type debt, not reported as clean.

Pilot data: four unique professional-pilot blackboxes (duplicates excluded)
already supply train/validation/reserved motor and rate-response evidence.
The DVR camera is separate from the calibrated MCAP camera, and folder names
do not establish synchronized action/frame labels. MCAP audit covers all 16
recordings; nine complete and seven quarantined as truncated. Complete bag
004257 has 21,291 compressed frames with median 16.71 ms log cadence and
p99 33.78 ms; image record-age p99 is 7.91 ms. Its logged CameraInfo differs
from the later Kalibr calibration; do not silently treat raw pixels as using
the newer intrinsics. Further visual inspection and actual-controller
training are the next priorities. The full-duration endurance15 continues.

## 14:54–14:57 UTC — actual-controller learning launched

Merge 5a2e045 is pushed; both requested remote branch tips are ancestors.
The Costa Mesa collector now scores exactly 24 ordered targets and excludes
virtual timing planes from contact. The first stochastic actual Betaflight
rollout (`costa_mesa_sitl_learning_smoke_01`) passes eight targets and contacts
a frame at 14.54 simulated seconds (82.91 s wall). Its 727 controls have 727
reward records; transport/disarm pass, maximum exchange gap 15.05 ms,
maximum roundtrip 9.80 ms, and zero changed inputs. A motor exceeds the static
fit envelope during 0.0963% of physics steps; no false claim of full fit-domain
coverage is made.

Actual trace → PPO gradients → independently loaded TorchScript export passes
one integration test in 1.88 s. The first attempt was a test loading a GPU-saved
actor without CPU map_location; corrected. Actual Isaac observation/geometry
integration passes in 6.49 s: 300 oriented overlap comparisons, CPU/GPU
observation/action agreement, all 24 ordered Costa Mesa crossings, upper/lower
opposite direction and no finish-line collider. Scoped Ruff and ty pass.

`betaflight_training_01` is running from `betaflight_training_snapshot_01`:
16 updates × four complete actual-controller episodes requested, one actor
version per batch, fresh critic/optimizer and frozen warm-start normalizer.
No optimizer work occurs while an episode is armed. Warm-start nominal127 is
explicitly inherited surrogate training; new actor versions are updated only
from valid actual Betaflight episodes. Defaults and limitations are frozen in
`docs/betaflight_policy_training.md` and the experiment manifest. The first
training reset passes two targets before contact; it is not a success claim.

Visual review now includes six sampled frames from each of four pilot DVRs
and three complete MCAPs (18 MCAP images, original compressed-message hashes).
Panels and source hashes are under `docs/validation_20260920/data_visual_review/`.
The clean pilot lap shows the red AI-GP gates and intermittent video breakup.
MCAP 004257 gives much clearer gate images than the severely dark 0917 and
172311 examples; illumination/exposure is a distinct perception shift. The
complete 172311/172602 bags include RC and motor telemetry, but all logged
position xyz values are zero; /imu/data_raw orientation is the identity.
Their separate /local_position/pose orientation varies. Therefore these bags
cannot directly label full body velocity or surveyed gate-relative trajectory.
Training/validation/reserved flight roles remain unchanged; no action/video
alignment or synthetic ground truth has been invented from folder labels.

## 15:03 UTC — randomized actual-controller arm and localization boundary

The user confirms there is no good localization approach for these bags.
All-zero bag positions are excluded as training trajectory labels. Ideal
simulated state remains an explicit assumption of current policy learning.
Bag imagery, camera calibration, IMU, RC, motor telemetry and timing remain
usable within their measured scopes; no absolute pose or body velocity ground
truth is fabricated. The gate-map localization path will be assessed separately.

The randomized actual Betaflight collector passes a 3 s timeout experiment
with 150 controls/rewards, no out-of-fit motor commands and a training-only
MCAP timing window. Its trace passes PPO-gradient/export verification, exact
sampled-noise replay and terminal-value bootstrap checks (1 test, 2.52 s).
`betaflight_training_dr_01` now runs from snapshot02 with the same warm start,
seed/reset sequence and requested 16×4 episodes as the nominal arm, adding the
previously declared plant ranges and training-only paired sensor ages. Actual
sampled profiles are logged, including known unmeasured pitch/vertical-drag
assumptions. Normalization remains frozen and both arms use actual firmware.

Nominal update1 accepted all four episodes: 2/6/7/6 targets before contact,
2,111 transitions, two PPO optimizer steps before the declared KL early stop,
actor parameter change L2 0.02811. This proves actual rollout-driven learning,
not improved completion. Both arms continue; no held-out selection is made.

All 122 imported Rohan type diagnostics were corrected with dataclasses.replace,
accurate optional manager/sensor types, matching reset signature and tuple types.
Scoped ty/Ruff now pass. All 30 configs plus the USD waypoint check pass again
(2 tests, 0.74 s). Small gate_v2/v3 LFS assets were restored from the remote;
several original HDR scene textures were never committed upstream. Those
historical appearance dependencies are not represented as qualified rollouts.

Powered pilot setpoints were checked against candidate rate bounds: clean-lap
roll/pitch stay below 2/1 rad/s, but yaw exceeds 2 rad/s in 3.60% of powered
samples and reaches 4.33 rad/s. The flat-orbit yaw exceedance is 0.0563%.
Validation orbit exceeds the roll bound in 2.12% of samples; reserved step
responses intentionally excite much larger rates. Current action bounds are
therefore a restricted candidate envelope, not complete professional-pilot
coverage or measured actuator limits. No held-out-derived retuning is hidden.

## 15:20 UTC — real gate observations and fixed update-8 evaluation

The complete real-frame audit runs unchanged GateNet on 120 sampled images
from each of three complete MCAPs. It finds opening candidates in 46/85/92
frames respectively (0917 flight / 0920 flight / 0918 sysID). This is not
recall: frames are unlabelled and scenes differ. The 0917 CameraInfo is all
zero with no distortion or image dimensions; its detections are retained but
no metric pose is invented. The other two bags use their own recorded
intrinsics/distortion, not the different current Kalibr values.

Both positive-depth planar PnP hypotheses are preserved. The 0920 flight has
39 candidate openings with both hypotheses below 3 px reprojection error;
the sysID bag has 51. All three overlay panels were visually inspected,
including missed, partial and distorted openings. The solver wiring passes
three actual OpenCV projection/PnP integration cases with recorded distortion
(3 tests, 1.53 s initially, then rerun using committed evidence). Scoped Ruff
and ty pass. Full candidate reports, image hashes, calibration and overlays
are tracked under `docs/validation_20260920/gate_observations/`; reproduction
and explicit localization limits are in `docs/bag_localization_audit.md`.
No gate identities, world pose or body-velocity labels have been inferred.

At 15:11:54, before either arm reached update 8, the fixed comparison was
declared and started waiting for both checkpoints. It freezes warm start,
nominal update8 and randomized update8 for nine fresh paired scenarios each:
four handoffs, upper/lower double-gate starts, one randomized physical plant,
validation-stress timing and reserved timing. Seeds 20261050–58, 120 s limits,
two isolated workers and a 16:45 launch deadline are recorded in
`betaflight_evaluation_08_plan.json`. Failures are retained without retries.
Both training arms continue toward 16 updates; update8 is not a selected best
checkpoint. Training progress so far establishes optimizer updates, not
reliable course completion.

A raw blackbox flags audit also resolves a misleading old decoder label.
All 633,366 rows across the four unique pilot logs have raw flightModeFlags
0 or 1; every displayed ANGLE_MODE label corresponds to raw bit0. Upstream
Betaflight 4.4.3 writes the RC activation mask into that field, where bit0 is
ARM and bit1 is ANGLE. The pinned older decoder uses the former runtime enum.
The recorded custom firmware source is unavailable, so layout compatibility
is explicitly an inference; the labels do not establish angle-mode flight.
Original numerical fit inputs remain unchanged. Raw re-decodes and per-file
hashes/counts are preserved; `blackbox_mode_audit.json` records source evidence.

## 15:39 UTC — offline survey localization and independent learning audit

The user confirms all bags were flown on the real Costa Mesa map and requests
offline pose estimation for tuning. `localize_gate_map.py` now enumerates gate
IDs, viewing sides and square symmetries, jointly fitting two openings and
withholding additional openings. The known-pose integration check recovers
the surveyed camera and predicts a withheld third gate (1 test, 2.03 s).
Actual images yield 38/27 multi-opening frames in flight004257/sysID172311;
14/20 fit both openings below 10 px. Mirror and different-gate hypotheses
remain competitive. Held-out openings reject many two-gate fits, so these
remain explicit location hypotheses. Full results are tracked in
`docs/validation_20260920/offline_gate_map/`.

The first own OpenVINS serial replay uses a frozen existing flightstack
baseline, actual decoded camera/IMU data and the remounted calibration prior.
It fails its 30 m/s trajectory-jump check 20.38 s after initialization; its
full state archive shows substantial vertical drift. It is excluded as a
trusted motion prior. The exact state writer confirms that saved timestamps
are IMU-clock values (camera stamp + current offset) and that extrinsics are
saved online. COLMAP 4.2.0 CPU reconstruction is now running with fixed
recorded intrinsics, 2 Hz frames plus all 120 gate-audit frames, RootSIFT and
sequential matching. Metric map alignment and withheld checks remain pending.

The independent Betaflight trace audit passes all 52 then-published accepted
episodes: 10,877 nominal and 6,790 randomized transitions. Reconstructed
observations, sampled actions and integer RC agree exactly; nonterminal
reward errors are at most 1.07e−14. The initial collectors omitted terminal
root state. The current collector records it, and an actual 3 s firmware
timeout trace independently reproduces its terminal observation and reward
exactly. Three actual-trace integration tests pass (1.86 s); scoped Ruff/ty
pass. Omitted historical terminal states are not reconstructed by assumption.

The fixed update8 comparison finishes all 27 planned trials with no full-course
completion. Transport succeeds in 7/9 warm-start, 5/9 nominal and 6/9 randomized
trials; all nine failures remain in the report. One paired nominal handoff
improves from 2 to 8 targets, but these small, incomplete paired results do
not establish reliable improvement. Both training arms continue toward16.

Endurance15 fails at 1468.07975 simulated seconds: 112.961 ms wall gap with
0.929 ms physics-thread CPU, consistent with scheduling delay under shared
load. Every one of its 493,782,541 archived numeric values passes the full
finite/CRC/clock/metric audit. This integrity result does not qualify the run.
Two old Isaac child processes remained alive after the 14:39 interrupt; their
exact command lines were verified and SIGTERM now removed both PIDs. Their
later output is still superseded. Run16 never launched firmware because of a
model-path typo; its startup evidence is retained. Run17 repeats the same
frozen runtime after verified cleanup and fails at 24.59525 s with a 90.070 ms
gap. The unchanged 50 ms contract remains unmet under this host load. The
all-attempt summary now has 2 qualified historical configurations among 16
completed flight attempts, with no pooling into a reliability probability.

## 15:47 UTC — final policy comparison and offline metric reconstruction

The fixed update16 evaluation was declared at 15:41:13 UTC before both final
checkpoints existed. It uses fresh seeds 20261150–58 for the same nine paired
scenario families, one isolated worker and the unchanged 16:45 launch deadline.
This reduces our concurrent firmware demand under the observed shared host
load; it does not relax watchdogs or retry failures. Randomized training has
finished all 16 updates; nominal training continues. The prospective plan is
tracked as `betaflight_evaluation_16_plan.json`.

The sysID172311 COLMAP run finishes with components of 280, 12 and 21 registered
images from 350 inputs. The largest has 939 scene points and 0.673 px mean
feature reprojection error. Additional initial-pair failures remain in its log;
they do not mean the entire reconstruction failed. Flight004257 mapping is
still running and has emitted linear-solver warnings, which remain evidence.

The new metric alignment fits a single Sim(3) transform against even-numbered
gate-audit frames and checks odd-numbered frames. Largest-component selection
uses registration count, not gate-fit quality. Two-frame anchors require both
openings below 15 px and relative rotations within 10 degrees; the best eight
seeds are refined with a 5 px robust loss and 60 px association threshold.
All alternatives are retained. The same choices apply to both bags. Two
known-geometry integration cases pass (1.86 s), including recovery of metric
scale and withheld reprojection. Real alignment results remain pending.

## 15:56 UTC — first offline metric trajectory checked against the IMU

sysID172311 now has a 280-image, 151.04 s camera trajectory candidate. Its
survey scale is 0.47857 m/SfM unit. Withheld map observations: 41/47 below
15 px; median 5.67 px, p90 37.83 px. Two distinct survey placements remain
almost tied (12.894 versus 12.920 px fitting score), so absolute gate identity
is not resolved. Fixed odd-frame overlays and the trajectory plot were
inspected; missing registrations remain visible, and all fit alternatives
are preserved under `offline_reconstruction/sysid_172311`.

Recorded gyro integration checks 273 visual rotation intervals. Fitting only
even five-second blocks yields −17.354 ms camera-to-IMU offset and a 2.51-degree
rotation change from the historical near-level mount. The 130 withheld
intervals have 0.231-degree RMS disagreement, versus 0.307 with that prior.
Independent ODE integration recovers known extrinsic rotation, lag and bias
in the integration test (1 pass, 0.28 s). Typed matrix composition replaced
SciPy Rotation multiplication to avoid its NotImplemented return-type union;
the real check was rerun with the final calculation and preserved separately.

Triangular specific-force integrals check metric displacement without
twice-differentiated position. With surveyed scale and a bias fitted on even
blocks, 98 withheld windows have 0.118 m/s vector RMS residual versus 0.515 m/s
visual velocity-change RMS. Free scale/bias fitting favors scale ratio 0.9484
and 0.117 m/s withheld residual. The discrepancy is retained; accelerometer
bias, visual calibration and map tilt are not uniquely identified. A known
sinusoidal translation plus rotating-lever-arm test recovers scale and bias
(1 pass, 0.28 s). Its initial failure was a SciPy single-axis Euler fixture
shape error, corrected without changing the acceleration calculation.

The same reconstruction settings are now running on sysID172602. Its unchanged
detector supplies 124 openings across 100/120 sampled frames. The gyro fit from
172311 is frozen for an entire-bag check on 172602; no gyro refit will be used
for that check. Nominal Betaflight training has reached update15; randomized
training is complete at16. Final policy evaluation still waits for nominal16.
