# Synthetic RGB and state collection implementation plan

Status: implemented camera-only baseline; see [runbook](synthetic_collection.md) and
[qualification evidence](synthetic_verification.md). The sections below preserve
the approved design. Implemented choices: exact straight quintic C2 segments, a
co-located camera mount, and a separate `synthetic_recording.py` recorder module.
Optional dynamics and additional gate placements remain future work.
Baseline: `feature/vla-configurable-pvc-gates`, commit `1e94348`.
Prepared: 2026-11-12.

Build a lightweight collector that follows many slightly different trajectories
through explicitly ordered gate openings, records the rendered camera and full
motion state, and supports manual labeling afterward. The initial executor is a
floating camera. No perception inference, estimated localization, ROS graph,
Betaflight process, or aircraft hardware is required. The trajectory is generated
and checked before rendering; recorded state describes the motion actually
presented to the renderer.

**1. Agreed scope and delivery boundary**

- Author tasks using configuration files and inspect them in a visual preview.
- Give physical gates persistent display numbers, retaining their existing IDs.
- Select lower/upper opening and forward/reverse passage separately for every
  visit. Allow repeated visits to the same physical gate.
- Keep scene geometry and gate positions fixed across episodes. Changing a task
  or its seed changes the trajectory, not the gate layout.
- Generate bounded, reproducible trajectory variations. Uncontrolled execution
  timing is not a source of motion variation.
- Record timestamped RGB, camera calibration, full rig/camera motion, and small
  task/provenance/event records. Do not introduce perception, localization,
  planner-debug, controller-debug, or motor-command streams for this mode.
- Allow slower-than-real-time rendering and disk writes without dropping frames.
- Preserve the existing manual-flight workflow and the recently improved gate
  lighting/materials, including the capped dog/dinosaur assets.
- Support more gates through explicitly edited layouts, but do not change the
  current two-gate layout as part of this implementation.

The first complete delivery comprises phases A–F below. A dynamics-based executor
is an optional follow-up, not a prerequisite for collecting varied trajectories.
VLA model training, automatic language labeling, a labeling service, and a 3D
waypoint editor are outside this delivery.

**2. Existing components and integration decisions**

| Current component | Reuse and required change |
| --- | --- |
| `drone_vla/scene.py` | Reuse scene composition, splat transforms, proxies, net and gate appearance. Its `outside_net` helper assumes an Archer body; collection needs its own declared clearance envelope. |
| `drone_vla/gates.py` | Reuse source verification, gate transforms, aperture metadata and individual collision solids. Add stable numbers and a common aperture description. Existing layout validation does not validate connecting trajectories. |
| `drone_vla/sim.py`, `session.py` | Keep as the manual-flight path. Their plant, firmware, arm state and wall-clock scheduling are unsuitable dependencies for the camera collector. |
| `flightstack_sim/camera.py` | Reuse the verified render/readback and pose-synchronization behavior. Extract a small RGB-camera component that accepts a camera prim and explicit calibration; retain the existing drone-mounted adapter. |
| `drone_vla/recording.py` | Reuse PNG encoding and frame metadata logic. Separate the shared image writer from manual RC/motor telemetry; add blocking backpressure for synthetic recording. |
| `drone_vla/inspect.py` | Add synthetic-schema validation and synchronized replay without weakening manual-episode checks. |
| `scripts/isaac_python.sh` | Reuse interpreter selection for Isaac Sim 5.1 / IsaacLab 2.3.1. Use `uv` for all Python/tool execution. |

The earlier flightstack review found useful trajectory and camera-aim concepts,
but no runtime import from `AIGP_main_flightstack` is required here. Its simple
tracker outputs aircraft commands, its trajectory package imports CasADi, and its
standalone gate-crossing helper counts only one crossing per landmark. Its
camera-aim policy also assumes race-course distances. Implement the small
camera-specific pieces locally instead of importing that dependency chain.

**3. Gate identity, opening geometry and task configuration**

Extend gate layout entries with an explicit positive integer `number`, unique
across enabled and disabled entries. Migrate active configs, generator output,
fixtures and parser to `pvc_gate_layout_v2` together; do not maintain two active
parser implementations. Historical recorded manifests remain immutable.

The existing gates become:

| Display number | Persistent ID | Opening IDs |
| --- | --- | --- |
| 1 | `stacked_01` | `lower`, `upper` |
| 2 | `stacked_02` | `lower`, `upper` |

Numbers do not depend on list ordering, position or enabled status. Retain
disabled entries to reserve their numbers; assign new gates new numbers. Resolve
task numbers to persistent IDs when compiling and save that mapping. Unknown,
disabled, duplicate-number or missing-opening references fail before Isaac starts.

Build aperture geometry from the authored USD corridor attributes, not copied
dimensions or heights. The present openings are approximately 1.0788 m square,
at local Z=0.6096 and 1.7884 m. The gate origin is its base, not either opening.
Forward is local +Y, transformed by the gate's saved world pose; reverse is -Y.
The preview draws direction arrows and labels such as `1L`, `1U`, `2L`, `2U`.

A task selects a fixed layout and describes passage/waypoint/hold steps. Use a
small tagged union of those three step types. Gate steps have stable step IDs,
so repeated visits cannot be confused with a landmark identity. A hold can look
at a configured world point or an existing scene object; it ends at zero velocity.

Illustrative proposed YAML, not a route already proven feasible:

```yaml
schema: synthetic_task_v1
task_id: lower_then_upper
scene: ../nighttime_net.json
gate_layout: ../gate_layouts/nighttime_pvc_practice.yaml
start:
  position_m: [0.0, 0.0, 0.45]
  yaw_deg: 0.0
steps:
  - {id: pass_1, type: gate, gate: 1, opening: lower, direction: forward}
  - {id: pass_2, type: gate, gate: 2, opening: upper, direction: forward}
  - {id: finish, type: hold, duration_s: 1.0, look_at: christmas_dog}
motion:
  clearance_radius_m: 0.10
  obstacle_margin_m: 0.05
  max_speed_m_s: 0.8
  max_acceleration_m_s2: 1.0
  max_jerk_m_s3: 3.0
  max_angular_speed_deg_s: 45.0
  max_angular_acceleration_deg_s2: 90.0
  approach_distance_m: 0.6
  exit_distance_m: 0.6
camera:
  resolution: [640, 360]
  hfov_deg: 90.0
  capture_hz: 15
  state_hz: 120
  orientation_mode: look_through_next_gate
variation:
  base_seed: 42
  episodes: 20
  start_xy_radius_m: 0.10
  crossing_offset_max_m: 0.12
  connector_offset_max_m: 0.15
  speed_scale_range: [0.8, 1.0]
  gaze_offset_max_deg: 5.0
  max_attempts_per_episode: 50
```

These numbers are initial engineering choices, not measured dynamics or promises
that every requested route fits. Resolve paths relative to the config file. Keep
task settings separate from the hashed scene geometry JSON to avoid unnecessary
splat rebuilds. Save the fully resolved config in each batch and episode.

**4. Route generation, smoothing and feasibility**

Use a finite CPU pipeline for each episode:

1. Load the scene, numbered layout, task and seed. Obtain the net interior and
   individual gate/decorative collision solids through shared USD composition.
2. Represent the moving rig with a sphere of configured radius. Add the declared
   obstacle margin. This is a camera-clearance model, not the Archer envelope.
   Validate both rig and optical-center paths if the camera has a nonzero offset.
3. For each passage, sample a crossing point in the opening's plane, inset by
   radius plus margin. Construct approach, crossing and exit anchors aligned
   with the requested normal. Keep the actual aperture traversal straight.
4. Connect the start, passage segments and ordinary waypoints. Try direct
   collision-free segments first. If blocked, use deterministic bounded 3D A*
   in the small net volume, with a fixed neighbor ordering and seeded costs for
   variation. Start with 0.10 m cells and permit one configured 0.05 m refinement.
   Cap each search at 100,000 expanded nodes per connecting leg per resolution;
   expose these budgets in generation settings and record budget exhaustion.
   Verify edges, not just grid nodes, to prevent diagonal corner cutting.
5. Treat unrequested gate-opening traversals as forbidden transitions. Routing
   around a gate is allowed; silently passing through an extra opening is not.
   Full compiled-route crossing checks are still required afterward.
6. Simplify collision-free connecting polylines and construct piecewise quintic
   position curves with shared position, velocity and acceleration at joins.
   Keep passage segments collinear with their gate normal. Use nonzero traversal
   velocity through gates; use zero velocity/acceleration at start, holds and end.
7. Allocate segment times and increase them until speed, acceleration and jerk
   satisfy configured limits. Use polynomial extrema or conservative derivative
   bounds, not only a sparse sample grid. Recheck orientation limits after timing.
8. Validate the smoothed curves against all collision solids and net boundaries.
   Use per-solid conservative local bounds/convex geometry; an enclosing box
   around an entire gate would incorrectly fill its opening. Validate continuous
   curve intervals through adaptive subdivision with an explicit chord-error
   bound added to the swept-sphere radius. Reject unresolved intervals at the
   minimum subdivision scale or configured recursion limit (initially 20 levels)
   rather than claiming they are safe.
9. Recompute every aperture crossing on the final timed path and verify the
   exact requested opening/direction sequence, including repeat visits. Check
   approach/exit depth clearance as well as the center plane.
10. Save only accepted compiled trajectories for rendering. On failure, record
    the blocking leg, collider or constraint, seed and attempt count. Stop after
    the configured attempt/search budgets. Never silently reduce margins,
    remove a gate visit, change the layout or substitute a straight line.

Collision guarantees apply to the modeled net/gate/decorative proxies. The
Gaussian reconstruction is not a complete collision mesh; visual inspection
must flag reconstructed obstacles absent from those proxies. Report this scope
with the preview and validation results.

**5. Reproducible variation and camera orientation**

Derive independent RNG streams from `(base_seed, episode_index, attempt_index,
component_id)` using an explicitly recorded generator/version. Starting offsets,
crossing offsets, route offsets, speed and gaze each get their own stream. Save
realized parameters and curve coefficients, not just the seed. Replaying a saved
trajectory must not regenerate it with whatever planner version is installed.

Vary starting pose, allowed crossing points, intermediate routes, speed profiles
and small camera-heading offsets. All variation is sampled before execution and
validated after smoothing. Compare accepted paths at normalized progress to
report spatial/angular/speed diversity; reject exact duplicates within a batch
and report a constrained task's limited diversity rather than inventing it.

The first orientation modes are path heading, look-through-next-gate and an
explicit look-at target. Blend the viewing direction toward a point beyond the
gate before crossing; looking exactly at the gate center while crossing would
produce a singular direction and a possible 180° flip. Unwrap heading, handle
near-vertical directions explicitly, use continuous rate-limited orientation
curves, and derive angular velocity/acceleration from those curves. Keep roll
zero initially. Holds can rotate smoothly toward a target without translating.

The improved gate materials, illumination, scene, lens and resolution remain
fixed within and across the initial trajectory dataset. Appearance randomization
is a separate future dataset dimension, not an implicit part of motion variation.

**6. Visual preview and route numbering**

Generate a self-contained local HTML preview from the compiled artifact, with
no network/CDN dependency or Isaac/GPU requirement. Use a small Canvas-based
projected 3D viewer with rotate/zoom controls, top/side views and a time slider.
Show the net, conservative object proxies, numbered gate outlines, opening names,
passage arrows, route, crossing markers and camera viewing direction/frustum.

Display each gate's physical number separately from route step numbers: the
sequence `1L → 2U → 1U` must visibly contain three visits to two physical gates.
Show duration, seed, clearance envelope and validation/rejection details. State
clearly that this geometry preview is not a photorealistic visibility test.

Provide an optional Isaac camera preview for checking the real splat scene.
Labels, route lines, collision guides and HUD belong only to preview overlays;
they must never appear in the recorded RGB render product. Record a clean scene
even when an interactive preview window is open.

**7. Camera-only execution and timing**

Create `/World/CollectionRig/Camera` with a transform-controlled rig, explicit
synthetic pinhole calibration, and no dynamic drone actor. Compose the existing
scene and gate lighting once. No firmware ports, RC receiver, arm sequence,
physical hardware parameters, or real-time watchdogs are needed.

Extract the minimum camera render/readback functionality from `OnboardCamera`
into a reusable component. The manual adapter retains its calibrated mount;
the collection adapter supplies its own fixed transform and camera prim. Keep
sensor resolution, intrinsics, aperture, clipping, distortion model and pose
conventions explicit and verify them against rendered geometry. The synthetic
camera must not claim hardware calibration.

Audit the shared camera's import graph: plant/firmware imports used only for
annotations move behind type-checking guards. A camera-only import must not
require the sibling flightstack packages, CasADi, ROS or a Betaflight executable.

Use integer timeline ticks with `state_hz` an integer multiple of `capture_hz`;
the proposed 120/15 Hz defaults give an image every eight ticks. Derive floating
timestamps from ticks, never repeated addition or wall-clock deadlines. End on
a camera tick by extending the final stationary hold as needed. Each episode
starts at tick zero; its UUID disambiguates timestamps across episodes.

At each state tick, evaluate and apply the pose and derive state from the exact
same curve. At each image tick:

1. Propagate the rig transform through USD/Fabric into the rendering hierarchy.
2. Read back the actual render-facing camera transform and verify agreement.
3. Render and copy the RGB buffer before it can be reused.
4. Attach the exact state tick/frame ID, calibration and actual optical transform.
5. Submit to a bounded writer; if full, wait without advancing simulation time.

Warm the renderer before recording. On reset, clear/reset temporal history or
perform a fixed, recorded warm-up to avoid previous-episode ghosting. Disable
motion blur initially and explicitly record the antialiasing/temporal settings.
Additional render work at the same pose does not advance motion or create extra
dataset frames. Renderer RGB is not promised bit-identical across GPU/driver
versions; saved trajectories and states must remain reproducible.

Check cancellation and writer health during bounded waits so disk failure cannot
deadlock a full queue. On a crash or write failure, retain an incomplete episode
and its diagnostics; never emit a successful completion marker.

**8. Full state and dataset contract**

Use `synthetic_camera_episode_v1`, distinct from manual Betaflight episodes.
World coordinates use the scene's Z-up, meter-valued frame, named
`nighttime_net_world`; no new surveyed/geographic accuracy is implied. Rig axes
are forward/left/up. Camera optical axes are right/down/forward. Quaternions are
Hamilton `wxyz`; `T_world_camera_optical` maps optical coordinates into world.

Persist the following state at each tick:

| Field group | Contents |
| --- | --- |
| Identity/time | Episode UUID, integer state tick, simulation seconds, host monotonic sample timestamp |
| Rig translation | World position, linear velocity and linear acceleration in SI units |
| Rig rotation | Unit world-from-rig quaternion; angular velocity and angular acceleration expressed in rig axes |
| Camera motion | Actual world-from-optical pose plus optical-center linear velocity/acceleration in world axes and angular velocity/acceleration in optical axes |
| Task progress | Current step ID/index and completed-passage count |

The fixed rig-to-camera transform is stored in calibration. For a nonzero mount
translation, camera velocity/acceleration must include rotational-offset terms:
`v_camera = v_rig + omega_world × offset_world` and
`a_camera = a_rig + alpha_world × offset_world + omega_world × (omega_world × offset_world)`.
Camera motion is not simply copied from the rig origin. No invented motor,
estimated pose, or IMU stream is emitted. In kinematic mode, recorded state is
synthetic truth, with that provenance declared.

Proposed directory structure:

```text
batch/
  batch_manifest.json
  attempts.jsonl
  preview.html
  episode_000000/
    manifest.json
    trajectory.npz
    trajectory.json
    state/000000.npz
    state/index.json
    frames.jsonl
    images/00000000.png
    events.jsonl
    summary.json
    validation.json
    complete.json
```

State is written in bounded chunks with no pickle/object arrays. Each frame row
contains its frame ID, exact state tick, simulation timestamp, optical pose,
image path, capture/write timings and calibration reference. PNG is the initial
lossless training source; MP4 is an optional derived review artifact. Use atomic
renames for chunks/summaries and a completion marker only after all data is
flushed, joined and validated. Manifest/integrity records include sizes and
hashes so truncated, missing or mismatched payloads can be detected.

Manifest provenance includes task/layout/scene snapshots and hashes, gate number
mapping, aperture geometry, compiled path hash, RNG settings, motion envelope,
camera calibration, lighting/material settings, asset hashes, source commit and
dirty-file hashes, runtime/GPU/driver versions, timeline policy and executor mode.
The trajectory artifact is necessary for reproduction and later supervision;
there is no separate internal planner/control debug stream.

Store manual labels in a separate annotation file keyed by episode UUID and
frame/tick intervals, with annotator, revision and free-text instruction fields.
The initial annotation file can be absent; unlabeled episodes are valid. Provide
an example schema and validator, not a mandatory labeling application. Keep raw
episodes immutable when labels change. A later VLA export can derive local future
waypoint targets from the saved motion; privileged future routes/task outcomes
must not accidentally become observation inputs. Dataset train/test splitting
should group related task/route families rather than adjacent frames.

**9. Ordered passage scoring and failure semantics**

Use one geometry/event implementation for offline validation and executed-state
scoring. Transform positions to gate coordinates and solve for directed crossings
of the opening center plane. A passage requires an intersection inside the inset
aperture and clearance through the frame's depth. Track entry, crossing and exit
states; finalize the passage after the rig clears the exit side.

Use a documented plane tolerance and hysteresis to avoid duplicates from samples
on the plane or a hovering camera. Swept intervals must detect a crossing between
ticks. Re-arm detection only after leaving the plane slab. Every requested visit
has a separate step ID, including revisits in the same or opposite direction.
Crossings of any other opening/direction are recorded as unexpected and invalidate
strict-order collection. Starting inside a passage slab is rejected unless an
explicit future task type defines that behavior.

Suggested outcomes: `success`, `trajectory_infeasible`, `unexpected_crossing`,
`clearance_violation`, `state_render_mismatch`, `recording_error`, `cancelled`.
Keep validity separate from task success. A fully recorded unsuccessful attempt
can be retained, but must not enter the successful-episode set silently.

**10. Proposed code and command surface**

| File/module | Responsibility |
| --- | --- |
| `drone_vla/gates.py` | Stable numbers, aperture extraction and existing composition |
| `drone_vla/trajectory.py` | Task schema, route construction, smooth timed curves and seeded variation |
| `drone_vla/trajectory_validation.py` | Collision sweeps, motion bounds and ordered crossing events |
| `drone_vla/trajectory_preview.py` | Offline interactive preview generation |
| `drone_vla/synthetic.py` | CLI, batch lifecycle and camera-only Isaac execution, with lazy GPU imports |
| `drone_vla/recording.py` | Shared bounded image writer and synthetic state-chunk recording |
| `drone_vla/inspect.py` | Schema-aware dataset checks and RGB/trajectory replay |
| `flightstack_sim/camera.py` | Shared RGB-camera component and existing drone adapter |
| `configs/vla/tasks/` | Small validated task examples and variation settings |
| `scripts/run_vla_synthetic.sh` | Existing Isaac interpreter through `uv`, without flightstack environment dependencies |

Prefer concrete data classes and pure functions. Do not create a generic robotics
plugin framework. The command surface below is proposed and must be documented as
available only after implementation:

```bash
# CPU/OpenUSD: resolve and validate inputs, then compile the varied batch.
scripts/run_vla_cpu.sh -m drone_vla.synthetic generate \
  --task configs/vla/tasks/lower_then_upper.yaml --output outputs/synthetic/demo

# CPU: inspect the exact compiled trajectories that collection will execute.
scripts/run_vla_cpu.sh -m drone_vla.synthetic preview \
  --batch outputs/synthetic/demo

# GPU: render the compiled batch without regenerating paths.
scripts/run_vla_synthetic.sh collect --batch outputs/synthetic/demo --headless

# CPU: verify the recorded data and produce synchronized replay assets.
scripts/run_vla_cpu.sh -m drone_vla.synthetic inspect \
  --batch outputs/synthetic/demo
```

Existing output folders are never overwritten silently. Resume skips only
completed, integrity-checked episodes with matching compiled artifacts/settings.
Quarantine partial episodes and rerender them from their beginning; do not append
after an arbitrary renderer state. Keep one Isaac process alive across a batch,
but reset camera/renderer state at every episode boundary.

**11. Implementation sequence and acceptance gates**

| Phase | Deliverable | Required evidence before proceeding |
| --- | --- | --- |
| A — Geometry/task contract | Numbered layouts, aperture catalog, strict task parsing, configuration examples | CPU integration with actual USD: label stability under reordering/disabling, correct opening centers/normals, invalid references rejected |
| B — Route generation | Direct/A* connections, continuous curves, bounded timing and seeded variations | Real-scene CPU paths obey clearance/order; repeat/reverse visits work; infeasible requests terminate with useful reports |
| C — Preview | Self-contained interactive route preview and compiled artifact format | Preview displays the exact saved path, labels, openings and camera direction; no GPU/network needed |
| D — Recorder/executor | Camera-only Isaac runtime, shared camera/writer refactor, exact tick linkage | GPU integration produces complete RGB/state episodes without firmware/ROS; manual recording regression remains passing |
| E — Batch/replay | Resumption, summaries, inspector, annotation contract and optional review video | Chunk recovery/cancellation/disk-error behavior; replay joins every image to its exact state and task events |
| F — Qualification | Seed sweep, repeated short episodes and one sustained collection run | Acceptance matrix below, measured performance/storage report, screenshots/video, documentation and pushed changes |

All new tests are PyTest integration tests spanning actual configuration,
geometry, trajectory, recording or renderer components. Keep CPU geometry tests
independent of Kit. Use the installed supported runtime, `uv run ruff format`,
`uv run ruff check`, and `uv run ty check` on the changed scope.

**12. Verification matrix**

CPU coverage:

- Actual scene → aperture catalog → compiler → validator for lower/upper,
  forward/reverse, repeated visits, waypoint/hold and multi-step tasks.
- Collision cases involving a connector, midpoint rail, decorative proxy and
  net wall; a smooth curve that cuts a corner despite clear anchor points.
- Between-tick crossings, plane grazing, wrong direction, extra openings,
  repeated gate visits and a start within the plane slab.
- Same settings/seed produce the same compiled artifact; batch order and resume
  do not change episode seeds. Different seeds yield measured, valid variation.
- Position/orientation continuity, finite analytic derivatives, unit quaternions,
  speed/acceleration/jerk bounds, bounded angular motion and stationary finish.
- A slow real image encoder exercises backpressure without dropped frames;
  injected disk failures terminate without deadlock or false completion.
- Missing/corrupt images/chunks, inconsistent frame/state IDs and altered
  calibration fail inspection. Annotation edits leave raw data hashes unchanged.

GPU coverage, after checking `nvidia-smi` and avoiding other compute workloads:

- Render the current splat scene and both gate openings from known camera poses;
  verify projected gate geometry against actual RGB within documented pixel
  tolerances and check USD/Fabric optical poses at capture time.
- Complete a validated ordered-gate trajectory and compare executed state and
  scored crossings with the saved artifact. Repeat with reverse/revisited gates.
- Start consecutive episodes from different poses; verify no previous-episode
  image/state contamination and no labels/route guides in recorded images.
- Assert no firmware/ROS process or aircraft-specific telemetry is required.
- Rerun affected manual camera/recording and gate appearance tests after shared
  camera/writer changes. Retain the current gate-only lighting isolation checks.

Final qualification targets:

- A 100-seed CPU compilation sweep, reporting successes, rejection causes and
  diversity rather than promising every request is feasible.
- At least 10 successful short rendered episodes over multiple validated task
  sequences, and one continuous 60-second-or-longer synthetic recording.
- Every accepted episode has exact intended passage order, no modeled clearance
  violations, no missing/duplicate required frames, finite state, correct
  calibration/pose linkage and a stationary final hold.
- No arbitrary real-time pass threshold. Report simulated seconds per wall
  second, render/encode p50/p95, peak RAM/VRAM, queue occupancy, frame count and
  bytes per simulated minute. A 640×360 RGB stream at 15 Hz is about 622 MB/min
  uncompressed; measure actual PNG sizes before planning large batches.
- Demonstrate bounded state/image memory over sustained recording and a clean
  GPU/process shutdown. Save a short review video and representative frames.

Initial geometric tolerances should be explicit in the implementation: 1 mm
plane hysteresis and at most 5 mm curve-to-chord error as starting choices, with
that error included in collision inflation. Camera-pose checks should retain at
least the existing 1e-3 transform agreement requirement, with a separate angular
tolerance. Tighten or revise thresholds only with measured evidence and record
the final values; tolerances do not replace the configured physical clearance.

**13. Optional motion dynamics after the first dataset**

If the validated kinematic trajectories lack useful tracking variation, add a
separately named executor after the baseline works. Begin with bounded second-
order translational/angular response and seeded, time-correlated disturbances.
Record executed pose and derivatives, not just the reference path, and run the
same clearance/order checks on the resulting motion. This is a generic motion
model, not a claim of drone dynamics fidelity.

Actual drone dynamics can instead use the existing calibrated plant and a
controller, but require additional closed-loop validation and may miss gates.
Keep this mode explicitly distinct in manifests and dataset splits. Do not
change Alex's physical authority, plant/actor contracts or use the old flightstack
placeholder constants. Neither alternative requires recording internal controller
outputs for the requested dataset. Physics alone is not a dependable source of
controlled diversity; perturbations still need explicit seeds and bounds.

**14. Completion and bounded investigation**

When a route cannot be compiled within the configured sampling/search budgets,
stop that attempt and report the obstructed leg and constraints. When a rendering
or synchronization check fails, retain the minimal reproducible episode and
investigate the actual failure before increasing batch size. Never conceal it by
dropping frames, relaxing gate order or substituting estimated state.

Delivery includes implemented commands, task examples, the preview, recording
schema, annotation example, CPU/GPU integration evidence, performance/storage
measurements and a runbook linked from README. Commit and push the verified work
on the current branch, preserving unrelated changes. Full implementation is
complete only when phases A–F meet their acceptance gates; optional dynamics and
additional gate placements remain separately identified follow-ups.
