# Synthetic camera collection

The camera-only collector records clean RGB and synthetic ground-truth motion
while following a configured sequence of gate openings. It uses the existing
splat scene, two fixed stacked gates, and their gate-only lighting/materials.
It does not start ROS, perception, localization, Betaflight, or a drone actor.

## Generate, review, collect

```bash
# CPU/OpenUSD: compile five seeded variants against the actual scene geometry.
scripts/run_vla_cpu.sh -m drone_vla.synthetic generate \
  --task configs/vla/tasks/lower_then_upper.yaml --output outputs/synthetic/demo

# Open outputs/synthetic/demo/preview.html in a browser (works offline).
# Regenerate the preview after recording to add synchronized RGB replay:
scripts/run_vla_cpu.sh -m drone_vla.synthetic preview --batch outputs/synthetic/demo

# Check available GPU capacity before collection.
nvidia-smi
scripts/run_vla_synthetic.sh collect --batch outputs/synthetic/demo --headless

# CPU: hashes, decoded PNGs, motion limits, exact frame/state joins, passage order.
scripts/run_vla_cpu.sh -m drone_vla.synthetic inspect --batch outputs/synthetic/demo

# Derived review video; PNGs remain the training source.
scripts/run_vla_cpu.sh -m drone_vla.synthetic video \
  --episode outputs/synthetic/demo/episode_000000 --output outputs/synthetic/demo/review.mp4
```

Generation requires a new output folder. Collection consumes its saved trajectories
without regenerating them. `--limit 1` collects just the first episode; `--resume`
skips only complete episodes that pass integrity checks. Partial episodes move to
`batch/incomplete/` with their diagnostics and are rendered again from tick zero.
Changing the scene, layout or gate appearance after generation fails collection;
generate a new batch for the changed configuration. Keep source assets/configs
available at the manifest paths for collection. Inspection/replay use saved snapshots.

The shell wrappers use the existing Isaac Python through `uv`. CPU commands load
OpenUSD without starting Kit or using CUDA. The GPU wrapper sets only this repo's
Python path; no sibling controller environment or firmware ports are required.
Do not run Python with `-O`: configuration and validation preconditions use assertions.

## Author a task

Start with [lower_then_upper.yaml](../../configs/vla/tasks/lower_then_upper.yaml)
or [reverse_revisit.yaml](../../configs/vla/tasks/reverse_revisit.yaml).
Paths in a task resolve relative to that YAML. All keys are validated; unknown
fields fail rather than being ignored.

Physical gate numbers live explicitly in layout schema `pvc_gate_layout_v2`.
Numbers and IDs remain stable when entries are reordered or disabled. Every
entry, including disabled entries, needs a unique positive integer `number`.
The existing gates are 1 (`stacked_01`) and 2 (`stacked_02`). Labels appear only
in the preview, never in training RGB. Editing a task never moves a gate.

Each task step has a unique `id` and one of these forms:

```yaml
- {id: first, type: gate, gate: 1, opening: lower, direction: forward}
- {id: return, type: gate, gate: 1, opening: lower, direction: reverse}
- {id: move, type: waypoint, position_m: [0.0, 0.0, 0.5]}
- {id: look, type: hold, duration_s: 2.0, look_at: christmas_dog}
```

`forward` traverses gate local −Y to +Y; `reverse` traverses +Y to −Y.
Both `lower` and `upper` openings are supported, as are repeated visits.
Hold `look_at` accepts an object name or a world XYZ point and is optional.
Object names use the configured object's approximate midheight as the target.
The hold duration is a minimum; angular limits or speed variation can extend it.
Waypoints cannot implicitly cross an opening: use an explicit gate step.

Motion defaults are a 0.10 m camera clearance radius plus 0.05 m obstacle margin,
0.8 m/s speed, 1 m/s² acceleration, 3 m/s³ jerk, 45°/s angular speed and
90°/s² angular acceleration. This is a generic spherical camera envelope.
It is not the physical drone's footprint or a claim of flight dynamics fidelity.

Separate seeded streams vary start XY, opening crossing offset, connector shape,
speed and gaze. Seeds depend on base seed, episode index, attempt and component;
they do not depend on batch execution order. Invalid candidates are logged in
`attempts.jsonl`, with a finite attempt budget. A failed generation returns a
nonzero status and preserves accepted candidates plus the failure report.

Connectors first try a straight path, then bounded A* at 10 cm and 5 cm grid
spacing (100,000 expansions each). Every edge and simplification is swept against
expanded per-solid boxes from the real USD colliders. Gates use oriented boxes;
decorations use conservative world boxes. The configured net bounds are also
enforced. Unmodeled visible splat geometry is not collision-certified.

The implemented curve is a quintic smoothstep along each straight segment.
Position, velocity and acceleration are continuous at joins, with zero velocity
and acceleration at connector anchors. A gate's approach-to-exit traversal is
one segment, so the camera does not stop in its opening. This deliberately uses
exact straight-segment clearance instead of sampled curved-spline clearance:
curve-to-chord error is zero. These are smooth stop-to-stop camera routes, not
continuous racing lines. Yaw/elevation follow the same easing, with analytic
angular derivatives and bounded angular acceleration. Roll is zero.

Passage scoring requires entry, an inset-aperture center-plane crossing, then
clearance beyond the exit depth, including the envelope and 1 mm hysteresis.
It handles between-tick crossings and verifies the requested opening/direction
order. Starting within a passage slab is rejected. Preview event times are
analytic; recorded exit events use the first state tick beyond the exit threshold.

## Recording contract

The default camera is 640×360, 90° horizontal FOV, 15 Hz capture and 120 Hz state.
State frequency must be an integer multiple of capture frequency. Intrinsics
are rectified pinhole, with principal point `(width/2, height/2)`, zero distortion
and clipping 0.03–200 m. This is synthetic calibration, not transmitter or hardware
calibration. The initial schema intentionally fixes camera translation to zero
relative to the rig; configurable translated mounts and their rotational-offset
velocity terms are not exposed.

The rig uses forward/left/up axes. Optical axes are right/down/forward.
`T_world_camera_optical` maps optical points into the meter-valued Z-up scene
frame `nighttime_net_world`. Quaternions are Hamilton `wxyz`. State contains:

- Integer tick, simulation time and host monotonic time.
- Rig position, quaternion, world velocity/acceleration, rig angular velocity/acceleration.
- Optical pose, world camera velocity/acceleration, optical angular velocity/acceleration.
- Step index (into the task's ordered steps) and completed-passage count.

The episode UUID is stored once in the manifest and identifies all chunk rows.
All motion is synthetic truth evaluated from the saved curve, not an estimate.
At every image tick the collector also reads the actual render-facing optical
pose and checks it against the state to absolute matrix tolerance 1e-3.

`manifest.json` records task, scene and geometry snapshots; calibration; asset,
layout and composite hashes; compiled trajectory identity; seeds; lighting;
source commit and implementation-file hashes; runtime and GPU/driver versions.
Each image row identifies an exact state tick and calibration reference. State
NPZ chunks hold at most 1,024 samples and never use pickle. The image queue holds
eight frames; collection blocks on a full queue without advancing simulation
time. Motion blur is disabled; each episode gets 16 fixed warm-up renders.
Saved trajectory/state reproduction is deterministic. RGB need not be bit-identical
across drivers or temporal renderer implementations.

`complete.json` is written only after all PNGs/chunks are flushed and inspected.
It anchors a SHA-256 inventory of the raw payloads. Missing/corrupt files,
changed calibration, inconsistent frame ticks, motion-limit violations or incorrect
passages fail inspection. Derived `validation.json`, batch HTML and review videos
are not raw training payloads. An interrupted write never receives a completion
marker. Restart with `--resume`; never treat directory existence as completion.

## Manual labels and future training export

Keep labels outside the episode directory so annotations can change without
changing raw-data hashes. Copy [annotations.example.json](../../configs/vla/annotations.example.json),
set the episode UUID from its manifest, and use inclusive state-tick intervals.

```bash
scripts/run_vla_cpu.sh -m drone_vla.synthetic annotations \
  --episode outputs/synthetic/demo/episode_000000 --labels outputs/labels/episode_000000.json
```

The annotation contract has schema, episode UUID, annotator, positive revision,
and segments with start/end ticks and nonempty instructions. Unlabeled episodes
are valid. Future VLA exports can derive local future waypoints from the saved
motion; keep future route/task information out of observation inputs. Split
datasets by related task/route families, not adjacent frames.

Optional second-order motion disturbances or actual drone dynamics remain future
executors. The implemented variation is seeded and kinematic; it does not change
the plant, actor contract, physical calibration, lighting or gate placement.

## Verification

CPU integration tests span actual scene USD, route generation, motion derivatives,
passage scoring, bounded image writing, integrity checks and annotations:

```bash
scripts/run_vla_cpu.sh -m pytest tests/vla/test_synthetic.py \
  tests/vla/test_synthetic_qualification.py tests/vla/test_gate_layout.py -q
# After checking GPU availability, enable the 11-episode qualification:
RUN_VLA_GPU=1 scripts/run_vla_cpu.sh -m pytest \
  tests/vla/test_synthetic_qualification.py -k multi_episode -q
```

The opt-in GPU test keeps one Isaac process per batch, renders five forward and
five reverse/revisit episodes, then one recording longer than 60 simulated
seconds. It exercises partial quarantine and completed resume. Evidence and
measured performance are in [synthetic verification](synthetic_verification.md).

## 1,000-episode dataset — 2026-11-14

The completed dataset is at `outputs/synthetic/dataset_1000_20261114/`. Open
`index.html` there to browse its 20 batches of 50 episodes and their trajectory/RGB
previews. Every episode also has an MP4 in its batch's `videos/` directory.

The dataset contains 500 lower-then-upper and 500 reverse/revisit trajectories,
with **1,000 distinct geometric paths**, 565,877 PNG images, 4,520,016 full-state
samples and 2,500 ordered gate passages. It covers 10.46 simulated hours at
640×360 RGB/15 Hz and state/120 Hz. Gates, scene assets, lighting and camera
settings stayed fixed; only seeded motion varied. Manual annotations are pending.

All episodes passed collection validation and a separate complete inspection of
raw payload hashes, decoded images, state/calibration linkage, motion constraints
and gate order. Each MP4's resolution, frame rate and frame count were checked
against its episode, and its checksum was saved. There were zero dropped frames
and zero rejected trajectory-generation attempts. Both collection and audit
processes exited successfully and the Isaac GPU process shut down.

The roughly **162.9 GB** dataset remains local, outside Git. The repository tracks
its [summary](evidence/dataset_1000_20261114/summary.json),
[generation recipe](evidence/dataset_1000_20261114/recipe.json) and
[1,000-row episode index](evidence/dataset_1000_20261114/episodes.csv), including
trajectory, geometry, integrity-inventory and video hashes. Episode/video paths
in the index are relative to the dataset directory. Full per-episode audit
receipts are in its `audits/` directory; `audit_complete.json` confirms the total.

The recipe uses the existing task examples with 50 episodes per batch and base
seeds 2026111400–2026111419. Collection used source commit `8ea49b6` throughout,
one GPU collector, and bounded CPU video encoding alongside subsequent batches.
No simulator code or asset changes were needed for this run. All generated task
YAMLs, compiled trajectories, generation-attempt logs and collection logs are
retained with the local dataset for reproduction.
