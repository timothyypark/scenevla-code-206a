# Motor-driven synthetic missions

The November 14 dataset remains a kinematic camera dataset. Its 1,000 videos do
not establish Archer flight feasibility. This workflow generates new references,
flies them through a controller and motor-driven rigid body, validates the
executed state, and records that execution in Isaac/PhysX.

## Task configuration

`configs/vla/missions/curriculum_faces.yaml` defines the static scene, hardware,
collection limits, fixed camera mount, seeded variation, stress trials, and
composable task steps. Gate numbers/layout remain unchanged.

| Level | Steps / examples |
| --- | --- |
| 1 | Approach an object, full orbit or specified orbit arc, gate passage |
| 2 | Object-relative front/behind/side approaches and observations, above observation, facing-away search |
| 3 | Visit objects in order; visit, gate, stop; inspect then change viewpoint; specified gate sequence |
| 4 | Leave the target out of view and return; misaligned approach, abort, retreat, realign, pass; approach with a visible distractor |

`approach`, `observe`, `orbit`, `find`, `leave_return`, `gate`, `abort_gate`, and
`stop` compose into named phases with target identity, attention requirements,
reference times, and completion checks. `stop` takes a world-coordinate Z
location; object steps use stable object names. Gates specify number, opening,
and forward/reverse direction. Unsupported keys/types are rejected.

`objects.<name>.front_yaw_world_deg` defines an object's semantic front in the
world XY plane, pointing outward from the face toward a camera in front.
Eight rendered bearings per object established the configured annotations:
dog 315° and dinosaur 270°. The dog's head direction differs from its torso.
See the [dog front](evidence/dog_face_front.png) and
[dinosaur front](evidence/dino_face_front.png). These are manually reviewed
semantic annotations, not measured physical-course headings. The `side`
convention is front +90 degrees. Above views specify elevation.
Directional trials cannot pass while `front_confirmed` is false.
`curriculum.yaml` preserves the earlier unconfirmed configuration solely for
reproducing its qualification evidence; new generation defaults to the faces
configuration. There are 17 configured mission families.

Low diagonal viewpoints collide with the conservative object envelopes or net
boundary. The directional examples use a 43° elevated viewpoint and fixed −40°
camera pitch while retaining the requested face-relative azimuth. They are
front/behind/side views from above, not eye-level examples. Gate positions and
clearance limits were not changed to admit them.

The fixed camera pitch is configured per mission and never changes in flight.
The full dinosaur orbit uses an elevated circle and a downward-facing mount
because the low circle intersects the current gate layout. This is a synthetic
camera mount, not a claim of matching the physical Arducam calibration.

The abort task is a scripted recovery example: its projected crossing misses
the safe aperture, but the executed approach stops outside the protected slab,
backs away, realigns, and passes. It is not a test of autonomous hazard detection.
An orbit may not detour around obstacles and still receive orbit credit. A
visible distractor must actually be visible; simply including its name is
insufficient. The distractor example starts farther away so both objects fit.

## Flight and acceptance

The baseline is the pinned flightstack `GeometricController`, ground-truth state
feedback, and an explicit simulated rate servo driving individual motors. It is
separate from Ben Finch's perception-aware MPCC on the flightstack branch
`ck/grant/ben/alex/dev`, pinned at
`cbb6a31f285ec80ec27d9a456265d173662aca01`. Target-directed headings and independent
attention checks provide the qualified collection behavior. The MPCC has a
separate admission experiment described below.

Alex's `hardware/archer_b2.yaml` supplies mass, physical rectangular inertia,
6/11 ms loaded motor response, and 0.54/0.41 delivered roll/pitch authority.
Planner-adjusted inertia is not used as physical inertia. The shared motor model
uses an affine command-to-thrust approximation and applies lag to force, not an
independently validated RPM plant. Horizontal drag is included; no unidentified
vertical drag is invented. The rate servo is a simulation design, not Betaflight
firmware validation. All clocks use simulation time, so slow rendering cannot
silently change controller or motor timing.

The conservative collision sphere encloses the entire 0.422 × 0.486 × 0.20 m
propeller envelope at every attitude. Planning additionally reserves 4 cm for
clearance and 4 cm for tracking error. Executed traces must retain the clearance
margin. This is deliberately conservative; tight passages may be rejected.
Collision certification covers the configured net and solid proxies, not
unmodeled background splat surfaces.

Reference speed is 0.25 m/s, acceleration 0.20 m/s², yaw rate 12°/s. Actual
limits include 0.5 m/s overall speed, 0.3 m/s at gates, 10° tilt, 25°/s body-rate
norm, 0.8 m/s² acceleration, bounded jerk/angular acceleration, and individual
motor commands between 5% and 70% of available force. These are configurable
engineering collection limits, not physical flight safety certification.

Every candidate runs nominally, with +4% mass and a small initial offset, and
with 5% reduced delivered roll/pitch authority and another offset. These are
explicit engineering stress priors, not measured uncertainty distributions.
Every trial must pass; failures and their seeds remain in `attempts.jsonl`.
The current generator resamples bounded candidates up to `--attempts`; it
reports exhausted budgets instead of silently claiming the requested count.

Validation checks every physics-rate state, including reference tracking,
complete ordered passage, actuator headroom, a stable final hover, rigid camera
attachment, and simulation timing. Phase checks include viewpoint, orbit radius
and signed angular coverage, retreat distance, protected slab clearance,
continuous target dwell, out-of-view intervals, and visible distractors.
Projection checks use seven proxy landmarks and solid-proxy occlusion. They do
not alone certify rendered Gaussian visibility.

## Commands

```bash
# CPU qualification (no Isaac/Kit or GPU required).
scripts/run_vla_cpu.sh -m drone_vla.flight_collection generate \
  --suite configs/vla/missions/curriculum_faces.yaml \
  --output outputs/synthetic/my_flight_batch --count 17 --attempts 3

# Limit to named task families or request a larger balanced batch.
scripts/run_vla_cpu.sh -m drone_vla.flight_collection generate \
  --output outputs/synthetic/gate_flights --count 1000 \
  --missions gate_pass gate_sequence --seed 20261115

# On a free GPU: actually fly the accepted references in PhysX and record RGB.
CUDA_VISIBLE_DEVICES=0 scripts/run_vla_flight.sh \
  --batch outputs/synthetic/my_flight_batch
```

Output directories must be new. Failed candidates are retained, and generation
returns nonzero if any requested slot exhausts its budget. Each attempted
reference and all three physics-rate stress traces are retained under
`attempt_NNN/`, with hashes in the trial reports. The renderer refuses
to overwrite previous recordings. Each episode has `reference.npz`,
`mission.json`, `geometry.json`, `cpu_validation.json`, and a nominal CPU
`executed.npz`. `physx/` contains the new executed physics trace, 120 Hz state
chunks, 15 Hz RGB, per-frame poses, validation, integrity hashes, and a completion
marker. Physics runs at 480 Hz. Camera visibility is derived from the executed
body pose; the body is never teleported along a reference. Body visuals are
hidden for the co-located synthetic camera; collision geometry remains active.

`preview.html` shows executed trajectories and phase targets. The preview uses
CPU traces before collection and PhysX traces afterwards. Its camera images
are the recorded physical execution, when present. Generation provenance,
scene/layout/composite/hardware hashes, source hashes, and independent recording
inspection keep reference and execution distinguishable.

## Rendered contribution check

`drone_vla.semantic_visibility export` creates a separate fused NuRec volume
with the same Gaussian positions, rotations, scales, and opacities. Only SH
appearance changes: background black, dog red, dinosaur green. A separate
rendering pass replays exact recorded camera poses and replaces gate materials
with distinct opaque label colors. Original assets and RGB are untouched.
Both RGB and contribution passes use RTX realtime with FXAA and motion blur
disabled. A previous DLSS run carried a ghost of the target across an episode
cut, falsely failing the facing-away phase. An isolated replay and the same
above-view → facing-away transition with FXAA verified the correction. The
entire accepted RGB batch and semantic pass were regenerated with these settings.

This avoids the known Isaac 5.1 issue where separately composed object volumes
left the inserted visuals absent.

Dominant-color masks count visible object contributions after rendering and
occlusion. Ambiguous color mixtures are excluded. This is not an object detector
or a claim about learned-model recognizability. A target must contribute at least
0.2% of image pixels (minimum 64) during required observation phases; absence
allows fewer than 16 pixels. Dwell/fraction checks use the task's configured
attention requirements. The current gate-label palette supports the two active
gates; extending it is required before adding further gates to this audit.

```bash
PYTHONPATH="$PWD:$PWD/external/3dgrut" UV_CACHE_DIR=/tmp/uv-cache \
  uv run --project tools/splat_export --locked python \
  -m drone_vla.semantic_visibility export \
  --output outputs/synthetic/visibility.usdz
# The audit uses the Isaac interpreter, not the export environment.
CUDA_VISIBLE_DEVICES=0 scripts/run_vla_visibility.sh audit \
  --batch outputs/synthetic/my_flight_batch \
  --volume outputs/synthetic/visibility.usdz

# Independently inspect actual stress traces, PhysX RGB/state, and every mask.
scripts/run_vla_cpu.sh -m drone_vla.flight_audit \
  --batch outputs/synthetic/my_flight_batch \
  --volume outputs/synthetic/visibility.usdz
```

CPU/PhysX completion alone is never labeled training-ready. Rendered visibility,
directional annotations, controller identity, and the tested plant/uncertainty
scope must remain explicit when promoting a dataset. The old 1,000 recordings
cannot be relabeled as dynamic flight data; accepted executions need new RGB.
`qualification.json` is the final combined acceptance report; earlier CPU and
PhysX manifests intentionally describe only their own qualification stage.

## Verification

```bash
scripts/run_vla_cpu.sh -m pytest tests/vla/test_flight_missions.py \
  tests/vla/test_synthetic.py tests/flightstack/test_motor_bridge.py \
  tests/flightstack/test_flight.py -q
# The bridge test needs local UDP socket access. No physical aircraft is used.

VLA_FLIGHT_EVIDENCE=outputs/synthetic/dynamic_curriculum_20261115_v5 \
VLA_LABEL_VOLUME=outputs/synthetic/semantic_visibility_20261115.usdz \
  scripts/run_vla_cpu.sh -m pytest tests/vla/test_flight_missions.py \
  -k recorded_curriculum -q
```

The recorded-curriculum test independently recomputes flight and attention
acceptance and rejects a deliberately corrupted mask in a temporary copy. Other
integration tests exercise real scene geometry, motor-driven gate flight,
camera mounting, facing-away search, unknown semantic frames, wrong gate order,
collision/rate/actuator failures, and reference serialization.

## Perception-aware MPCC admission experiment

The team controller is extracted from a pinned commit into ignored `external/`;
its proprietary source and license are not republished in this repository.
The original flightstack checkout and branch are left unchanged.

```bash
scripts/setup_vla_mpcc.sh ../AIGP_main_flightstack
scripts/run_vla_cpu.sh -m drone_vla.mpcc_probe \
  --output outputs/synthetic/my_mpcc_probe \
  --missions approach_dog gate_pass
```

`HybridProbe` supplies the complete geometry of each moving phase to MPCC once.
MPCC owns its path progress; timed waypoint setpoints are not fed to it as a
pretend trajectory interface. Stationary phases use geometric control, as the
upstream documentation requires. Endpoint handoff uses a smooth braking curve.
The probe measures nearest-path error and phase completion deadlines separately
from the baseline's timed-reference error. It records every actual motor-driven
state, active controller, path projection, source hashes, and failure report.

The upstream controller is a Riccati-based path-contouring controller, not a
nonlinear optimizer. Its `count` aim objective uses the current task's target
and the configured synthetic camera FOV/mount. It retains the upstream
cruise-pitch prior; successful CPU aiming would still require actual rendered
attention verification. No learned detector or localization stack is run.

Initial tests revealed instability from the simulated command slew and abrupt
hover handoff. Smooth braking and 60/90°/s² command slew stabilized nominal
flights; actual angular acceleration is still checked against the unchanged
100°/s² limit. The final bounded sweep uses 60/120 Hz controller updates,
0.15/0.20 m/s speed, 0.10/0.15 s design lag, 0.02–0.08 m lookahead, and all three
plant trials on both an object approach and a gate route.

No tested tuning passed all stress cases. The +4% mass trials fail the 4 cm path
error requirement; on the gate route some lose path progress and fail clearance
and completion. Some faster command-slew trials also exceed angular acceleration.
These are failures of this integration under the configured simulation limits,
not evidence that the upstream controller cannot work with further design.
MPCC is **not admitted for data collection**. Further work needs disturbance
rejection and a phase supervisor that safely stops when path acquisition fails,
followed by the same CPU, PhysX and rendered-attention checks.

The 1,000 older kinematic episodes remain intact. No 1,000-episode MPCC dataset
has been generated or relabeled as feasible. Scaling is stopped at qualification,
as requested when reasonable integration attempts fail. The geometric-controller
pilot demonstrates task coverage and synchronized recording, with its controller
identity explicit throughout.

## Verified pilot and local recordings

November 20 update: the controller experiment below is the older solver-free
MPCC. A later acados v7 implementation was located at `01db15d` and tested
separately. See the [complete trajectory audit, latest-controller results and
language-labeling workflow](flight_language_review.md). Neither MPCC version is
admitted for collection. The geometric pilot evidence below remains valid.

The [evidence summary](evidence/flight_missions_20261115/summary.json) records
17 accepted mission examples, 51 CPU stress trials, 12,387 RGB frames, 98,977
state samples, and 395,840 PhysX steps. The separate MPCC sweep passed 8 of 18
trials, with no tuning passing every required case.

Across the 51 accepted CPU trials, maximum speed was 0.2501 m/s, body-rate norm
11.89°/s, tilt 1.21°, tracking error 1.96 cm, and requested motor force 30.1% of
available authority. Minimum conservative swept clearance was 9.69 cm. Each
PhysX recording independently passed the same configured limits and its rendered
attention requirements. These are pilot results, not a guarantee for every seed.

Local batches (raw data are ignored by Git):

- `outputs/synthetic/dynamic_curriculum_20261115_v5`: 11 initial task families.
- `outputs/synthetic/dynamic_directional_20261115_v2`: six face-relative examples.
- `outputs/synthetic/mpcc_probe_20261115_final`: failed admission experiment and
  all 18 raw motor-driven traces.

The [committed video index](evidence/flight_missions_20261115/README.md) links all
17 review videos, stored with Git LFS. Each accepted batch has `preview.html`, `qualification.json`, and
`review_videos/<mission>.mp4`. Videos are review encodings; the source RGB and
state/mask evidence remain in each episode. Portable qualification summaries,
controller diagnostics, face annotations and review videos are committed under
`docs/vla/evidence/flight_missions_20261115/`.

Verification: 24 integrated tests passed; the optional collected-data test passed
separately for both batches, including deliberate mask corruption rejection.
Ruff format/check and ty passed on the changed Python scope. GPU work used the
available RTX 4090 without interrupting other workloads. No aircraft was operated.
