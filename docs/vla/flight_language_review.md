# Trajectory audit and language labels — November 20, 2026

Every cataloged recording now has separate intended-task and observed-behavior
records, with timestamps and links to its camera/state evidence. Language labels
can describe a whole episode or a time interval. They start blank and unreviewed;
an intended action is never automatically labeled as a successful outcome.

## Results and limits

The catalog contains all 1,000 original kinematic camera recordings and the 17
previously qualified geometric-controller PhysX examples. Every recorded state
chunk was hash-checked. For all 1,000 kinematic episodes, saved position,
orientation, world velocity and camera angular velocity match the reference at
their saved simulation times. Their reference screen finds:

| Original camera trajectories | Count | Required work |
| --- | ---: | --- |
| Insufficient drone-envelope clearance | 598 | Replan, then retime and test |
| Clearance screen passes; reference too fast | 402 | Retime, then test |
| Already eligible for controller qualification unchanged | 0 | — |

Clearance uses the conservative 0.417 m planning radius: the vehicle's bounding
sphere plus 4 cm clearance and 4 cm tracking allowance. Motion extrema are
analytic for the recorded straight-segment quintic references. The screen uses
0.25 m/s, 0.20 m/s², 0.5 m/s³ and 12°/s reference limits. It reports the minimum
uniform time stretch for those limits. Independent camera pitch is not a drone
attitude certificate, and retiming does not repair a blocked route.

The 17 geometric-controller examples retain their separate simulation
qualification. The broad trace audit re-evaluated retained CPU and PhysX flights,
including rejected experiments; identical trace bytes are checked once and all
source aliases are retained. Missing old stress traces and failed solver builds
are reported explicitly, never counted as passing. See the committed
[audit summary](evidence/flight_language_20261120/summary.json),
[episode records](evidence/flight_language_20261120/episodes.jsonl), and
[trial records](evidence/flight_language_20261120/trials.jsonl).

The original 1,000 RGB collections were not re-decoded during this state/reference
audit. Their prior integrity audit remains separate. A fresh audit of the 17
motor-driven recordings checks retained RGB, state, physics and contribution-mask
evidence; it does not re-run Isaac. No new controller-driven RGB dataset was
generated in this pass.

## Latest perception-aware controller

Remote heads of the supplied `AIGP_main_flightstack` repository were checked on
November 20. The latest explicit perception-aware implementation located is
`src/mpcc_control/mpcc_control/acados_controller.py` on
`ben/frozen-eskf-acados-20260922`, commit
`01db15d5b78bff8ffee093cb4a55f9f74ca994b8`. This is the actual nonlinear acados
v7 controller. The older `cbb6a31` solver-free MPCC and its 8/18 result are a
different experiment.

The new bounded sweep runs this controller against the existing motor-driven
Archer collection plant, using ground-truth state and task target locations.
It does not run learned perception, localization, ROS, or aircraft. Alex's
physical mass/inertia, loaded motor lag and delivered-authority calibration are
unchanged. The OCP's 50 ms rate-servo assumption is a simulation design value,
not another physical motor-lag measurement.

The checked-in adaptation patch makes the racing controller usable for these
slow, open-ended phases: desired-speed and warm-start bounds follow collection
speed, and path lookahead extends the endpoint tangent instead of wrapping to
the start. The existing geometric controller handles stationary phases, endpoint
braking and attempted fault holds. Every controller fault rejects the trial;
falling back to a hold cannot admit it. Some fault holds also violate the limits,
so this supervisor is not a demonstrated safe recovery controller.

Three settings (RTI and full SQP; 0.10–0.15 m/s; different contour/perception
weights) were tested on an object approach and a gate passage. Each runs nominal,
+4% mass with 1 cm XY offsets, and −5% authority with opposite offsets. Phase
durations are compiled at 60% of the controller's cruise speed to allow progress
and braking. Every timestep is checked against the unchanged collection limits,
including 4 cm tracking, 0.5 m/s speed, 0.3 m/s gate speed, 10° tilt, 25°/s
body-rate norm, 100°/s² angular acceleration and 5–70% motor authority.

**Final result: 10 of 18 trials pass; no setting passes every case.** All three
heavy/offset object approaches breach the 4 cm tracking bound. Gate trials fail
tracking or solver validity; two settings pass nominal and reduced-authority
gate passage. Accepted trials also pass the target-projection/dwell checks.
Rendered visibility is not established for these new CPU trials.

The reproducible final batch is
`outputs/synthetic/acados_retimed_20261120`. Each trial retains its full state and
actuator trace, timed reference, actual path projection, phase configuration,
solver diagnostics and failure reason. The report records the upstream commit,
actual patched source hashes and patch hash. It records the pre-commit checkout
SHA plus implementation hashes because the integration was under development.

Earlier attempts resolved the source encoding dependency, SX B-spline support,
inconsistent racing-speed targets, closed-path padding, warm starts and overly
short phase deadlines. After these corrections and the final bounded sweep,
mass regeneration was stopped as requested. This is a failure to qualify this
integration under our limits, not proof that the upstream controller cannot be
made to work. Further work is disturbance rejection, valid optimization under
the heavy/offset case, and a proven stopping policy. Only after every required
CPU trial passes should each candidate proceed through PhysX and rendered
attention checks, then be admitted to collection. Do not relax acceptance limits
merely to generate 1,000 recordings.

## Label the recordings

Open `outputs/synthetic/language_review_20261120/index.html` in a local browser.
It uses local videos and needs no service or network connection. Filter by target,
task or qualification; `simulation_qualified` selects the 17 geometric examples.
Click a recorded event to seek to its simulation time. Review both the video and
the intended-task/feasibility panel before labeling.

1. Enter the requested **instruction**, such as “Pass through gate 1, then stop.”
2. Enter the **actual outcome**, including an abort or failure when applicable.
3. Optionally add paraphrases and timestamped segment descriptions.
4. Enter a reviewer and mark the episode reviewed or excluded.
5. Download annotations regularly. Local browser storage is only a convenience.

The review videos use simulation time; exact camera timestamps and poses are in
`frames.jsonl`, and full state samples are indexed by `state/index.json`.
Gate passage records specify gate number, opening, direction and entry/exit time.
Motor-driven phase records also identify the target and execution-check result.
Unrendered CPU trials have their own intended steps, executed phases, events and
failure reasons in the trial index; they are not presented as camera episodes.

Merge the downloaded annotations into a new training manifest:

```bash
scripts/run_vla_cpu.sh -m drone_vla.episode_catalog merge \
  --catalog outputs/synthetic/language_review_20261120/episodes.jsonl \
  --annotations ~/Downloads/flight_annotations.json \
  --output outputs/synthetic/reviewed_language.jsonl
```

The merge checks episode identity, reference hash, review fields and segment time
bounds. It only changes the language fields and refuses to overwrite an output.
Execution facts and source evidence remain unchanged. For successful
controller-conditioned training, filter on both `simulation_qualified` and
`language.review_status == "reviewed"`; no automatic prose implies task success.
Keep failed/rejected examples separately if intentionally training recovery.

## Reproduce the audits and controller probe

The ordinary audit and labeling paths need no acados installation:

```bash
scripts/run_vla_cpu.sh -m drone_vla.episode_catalog export \
  --output outputs/synthetic/new_language_review
scripts/run_vla_cpu.sh -m drone_vla.trial_audit \
  --output outputs/synthetic/new_trial_audit
```

Use `--batch-prefix acados_retimed_20261120` to audit just that batch. Export
defaults to the original 1,000 camera episodes and the two accepted motor-driven
batches; `--dataset` and `--batches` select other recorded collections. Outputs
must be new directories. Raw videos/states stay local and ignored by Git; the
portable factual index and reports are committed.

To reproduce the pinned controller experiment (C/C++ compiler, CMake, Git, curl
and network access are needed for first setup):

```bash
scripts/setup_vla_acados.sh ../AIGP_main_flightstack
scripts/run_vla_acados.sh --output outputs/synthetic/new_acados_probe \
  --missions approach_dog gate_pass
```

Setup uses acados v0.4.0 commit `43354449192aa51557abda37d1bc17d907077354`,
generic CPU BLASFEO, and isolated `external/acados_python` dependencies. CasADi
3.7.2 is needed for the upstream SX B-spline calls but lies outside acados v0.4's
advertised supported-version list; successful compilation/solving is not a
vendor compatibility guarantee. It leaves the shared Isaac interpreter's
packages unchanged. Missing dependencies and build failures produce failed
admission evidence. The probe returns nonzero when no tuning passes all trials;
even a CPU candidate remains unadmitted until PhysX and rendered checks pass.

Verification includes the real-recording/language-export integration tests,
existing mission/MPCC regression tests, Ruff, ty, shell syntax and a headless
browser test of selection, seeking, local saving, segment removal and annotation
download/import. The optional collected-curriculum PyTest test is skipped in the
ordinary invocation; retained recordings are audited explicitly above.
