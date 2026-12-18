# Isaac Drone Racer — AI-GP

Manual data collection in the nighttime Gaussian-splat net scene is available
with `scripts/run_vla.sh`, using the existing Isaac Sim 5.1 installation and
actual Betaflight SITL. It includes the rigid dog and dinosaur, measured net
dimensions, terminal collisions, repeated resets, and synchronized RGB/state/RC
recording. Existing external RC packets remain supported; `scripts/run_vla.sh
--keyboard` provides a local rate-mode input console. See the
[setup, controls, alignment limitations, and recording guide](docs/vla/teleop.md).
The prepared combined NuRec asset uses the existing splats; rebuild it with
`scripts/prepare_vla.sh` after changing scene placement or scale.
Object sizes use the maximum end-to-end span in 3D: 5 ft for the dog and 3.5 ft
for the dinosaur, with the same scale applied to visuals and collision proxies.
The [versioned splat bundle](assets/splats/nighttime_net/README.md) includes the
runtime scene, original exports, and cleaned rebuild inputs. Run `git lfs pull`
after cloning. Setup uses the bundled scene; rebuilding is optional and uses the
locked CPU export environment in `tools/splat_export/`.

USB transmitters can now use their unchanged Open Drone Racing Sim calibration
with `scripts/run_vla_hid.sh --calibration /path/to/calibration.yaml --show-status`.
The isolated SDL adapter also provides a Mode 2 calibration wizard, live disarmed
verification, disconnect protection, and persistent arm/reset switch handling.
The simulator enforces one control owner, rejects stale/reordered input, reads
back real Betaflight rates, and supports opt-in reference profiles. Start
`scripts/run_vla.sh --pilot-camera --uptilt 20` for adjustable pilot optics and a
native status overlay. CPU PhysX for the single drone plus GPU splat rendering is
the lightweight default; `--device cuda:0` permits comparison. Physics retains
the same timestep and calibrated plant. See the [pilot runbook](docs/vla/pilot_compatibility.md)
for configuration, controls, testing, timing evidence and outstanding acceptance
gates. Automated tests and benchmarks do not substitute for human transmitter
acceptance or input-to-display latency measurement.
The [implementation verification report](docs/vla/pilot_compatibility_validation.md)
records measured results and the remaining release blockers.

Two fixed, metric stacked PVC gates are available through
`--gate-layout configs/vla/gate_layouts/nighttime_pvc_practice.yaml`. Their explicit
poses stay unchanged across launches and resets; edit the YAML to change them.
A weak ambient fill and isolated overhead panels give the PVC soft self-shadows
under the room's existing exposure. Off-white pipes and slightly rougher, darker
connectors are composed as material overrides; the source asset stays unchanged.
The splat appearance is checked against light-off renders.
Run CPU/OpenUSD validation with `scripts/run_vla_cpu.sh -m drone_vla.gates check
--layout configs/vla/gate_layouts/nighttime_pvc_practice.yaml`.
See the [PVC gate workflow](docs/vla/pvc_gates.md) for verified Isaac/PhysX passages,
impacts, rendered collision overlays, firmware resets and performance results. Omitting the option
retains the original scene; no splat rebuild is required.

The [motor-driven mission workflow](docs/vla/flight_missions.md) adds object
approach/orbit/observation/search tasks, ordered gate and object combinations,
scripted abort/recovery, and distractor/return examples. It qualifies every
candidate against an Archer motor-driven plant and bounded stress trials before
Isaac/PhysX recording, with separate camera-attention and visibility checks.
Configure the 17 task families in `configs/vla/missions/curriculum_faces.yaml`.
Object fronts follow the rendered faces. The newer perception-aware MPCC has a
separate bounded qualification probe; it must pass before replacing the tested
geometric collection controller. The latest located implementation is the acados
v7 controller at flightstack commit `01db15d`; its November 20 qualification
passed 10/18 CPU trials, with no tuning passing every stress case. Collection
with that controller remains blocked.

The [trajectory audit and language-labeling workflow](docs/vla/flight_language_review.md)
indexes all 1,017 recorded episodes with intended tasks, executed events,
simulation timestamps, feasibility results and evidence hashes. Its local video
review page supports instructions, outcome descriptions, paraphrases and segment
labels, exported separately from immutable execution evidence. The original
1,000 camera-only trajectories require replanning or retiming before physical
controller qualification; they have not been relabeled as feasible flights.

The [1,000-flight replacement workflow](docs/vla/controller_dataset.md) uses the
qualified geometric controller and explicit camera-attention checks across 20
task families. Each accepted episode must pass all CPU stress trials, an actual
PhysX flight, recording integrity and rendered target visibility. Lossless RGB
video is verified against every captured frame. The campaign records new flights
directly to video and retains existing source PNGs when adding a video to an older flight.
Timestamped preliminary language descriptions and contact sheets accompany each
accepted recording; automatic drafts remain marked unreviewed.
An optional local RGB pass identifies objects in sampled recorded frames and
checks those identifications against rendered semantic evidence. The review page
shows these observations and any disagreements alongside verified motion/gate
events, with timestamps and model provenance for manual correction.

The verified Stanford OpenVLA-Mini dataset is in
`outputs/datasets/controller_waypoints_1000_v1/` and contains 162,154 supervised
examples from 1,000 flights.
The release pairs camera frames and task instructions with measured 0.5-second
waypoints, and keeps complete flights together in TFDS train, validation and test
splits. See the [export and training-loader check](docs/vla/controller_dataset.md#export-completed-flights-for-stanford-openvla-mini).
The [two-A100 launch instructions](docs/vla/controller_dataset.md#train-on-two-a100-80-gb-gpus-on-one-node)
cover per-GPU flight assignments, base checkpoint setup and step budgets.

The [scene-conditioned waypoint release](docs/vla/scene_waypoint_training.md)
adds same-tick world pose and a shared drone-vln scene graph to the RGB and
instruction inputs. Each observation predicts measured waypoints at 0.5, 1.0
and 1.5 seconds. The handoff includes the trainer adapter and validation commands.

Fly these waypoints in Isaac with the upstream AIGP ROS controller, Betaflight
SITL and a PhysX body with gentle hover drift in calm air. The runner accepts subscription-backed Codex, GPT vision replies, a
scene-finetuned OpenVLA-Mini checkpoint or a keyless recorded gate passage.
Inference can run during hover, with the simulation paused, or while following
the previous path. See the [waypoint inference runbook](docs/vla/waypoint_inference.md).
The [Codex task evaluation](docs/vla/evidence/codex_task_eval/README.md)
reports flight outcomes across instructions and wind seeds, plus waypoint errors
on camera exposures from all 20 held-out task families. The inference runbook also
covers importing the December 5 OpenVLA-Mini checkpoint for local GPU inference.
The [calm-air comparison and flight videos](docs/vla/evidence/calm_flights/README.md)
show both models flying the same four missions and quantify camera motion.
The [matched controller mission benchmark](docs/vla/evidence/controller_robustness/matched-models.md)
compares subscription Codex and local OpenVLA on the same 40 closed-loop starts
across all 20 task families and the same 400 recorded camera frames. It reports
mission completion, ordered phases, gate clearance, plan latency and waypoint errors.
The prompt study tests explicit stopping instructions and demonstration-derived viewing distances on matched Isaac flights and recorded frames. [Codex prompt experiments](docs/vla/evidence/codex_prompt_study/README.md)
The Astra repeat compares GPT-6.2 Astra and Sol on the same 18 flights and 40 recorded camera frames. [Paired model results](docs/vla/evidence/codex_prompt_study/astra/README.md)
The Ben-3ep checkpoint comparison scores nine matched starts against GPT-6.2 Astra, including two-stage gate-to-landmark instructions. Watch each backend separately or side by side with its scene map. [Reports, videos and checkpoint](docs/vla/evidence/ben_checkpoint_comparison/README.md)
The same nine starts are available at 30 fps with full-scene first-person and stripped-world overhead views. [DroneVLN and Astra video index](docs/vla/evidence/ben_checkpoint_comparison/replays-30fps/README.md)
The Warehouse Night 2 course adds tall and wide two-bay gates, four verified reference passages and eleven matched DroneVLN and Astra starts. [Warehouse course, results and 30 fps videos](docs/vla/evidence/warehouse_prisms/README.md)
A second layout places the wide gate, tall gate and landmarks from reference photos of the warehouse. [Photographic layout and matched flight videos](docs/vla/evidence/warehouse_photo_layout/README.md)

The blue-mat benchmark flies the same eleven missions from the launch area visible in IMG_4394. [Launch map, matched flights and videos](docs/vla/evidence/warehouse_blue_mat/README.md)

Browse the individual DroneVLN and Astra feeds, side-by-side comparisons, and Warehouse Night 2 free-camera flythroughs in the [video library](docs/vla/videos.md).

The [DroneVLN website planning guide](docs/vla/website/README.md) maps the course report to the technical dossier, experiment records and proposed video selections.
Watch the 40 starts side by side with a labeled map drawn over each model’s saved camera footage. [Chaptered replay](docs/vla/evidence/controller_robustness/matched-starts.mp4)
The training audit measures expert speed and gate-crossing coverage across the 800 training flights and proposes data changes for the observed OpenVLA failures. [OpenVLA training analysis](docs/vla/evidence/controller_robustness/openvla-training.md)
Ben’s 24 human-piloted simulator flights provide a reference for stick inputs, gate-crossing speeds and turn timing in the next synthetic collection. [Expert flight analysis](docs/vla/evidence/ben_flights/README.md)
The paired synthetic pilot checks four gate openings followed by either landmark at two travel speeds. [Gate-to-landmark pilot and reproduction instructions](docs/vla/evidence/expert_pilot/README.md)

The continuous-transit collection compares matched gate approaches against Ben’s flights and exports scene-conditioned waypoint data with global pose, onboard RGB and three future horizons. [256-flight generation, dataset and training handoff](docs/vla/evidence/expert_transit/README.md)

The [synthetic camera collector](docs/vla/synthetic_collection.md) follows numbered
gate sequences with seeded trajectory variations, an offline interactive preview,
and synchronized RGB/full-state recordings. Generate a batch from
`configs/vla/tasks/lower_then_upper.yaml`, review its `preview.html`, then render
with `scripts/run_vla_synthetic.sh collect --batch <batch> --headless`.
It runs without perception, localization, ROS, firmware or a drone actor.
See the [implementation plan](docs/vla/synthetic_collection_plan.md) and
[verification evidence](docs/vla/synthetic_verification.md) for scope and checks.
The [1,000-episode dataset](docs/vla/synthetic_collection.md#1000-episode-dataset--2026-11-14)
contains 500 lower-then-upper and 500 reverse/revisit recordings, with independently
verified RGB/state payloads and an MP4 for every episode. Its local browser index is
`outputs/synthetic/dataset_1000_20261114/index.html`.

The active dog and dinosaur use the reconstruction project's **50k-capped**
models (45,398 and 47,603 Gaussians after cleanup). The combined scene has
1,093,001 Gaussians, including the unchanged one-million-Gaussian background.
The exports, collision proxies, rebuild inputs and combined runtime are distributed
through Git LFS. See the [asset bundle](assets/splats/nighttime_net/README.md)
and [capped-asset verification](docs/vla/capped_objects.md).

The sibling flightstack's `autonomy_launch/isaac.launch.py` composes the visible
Isaac world, Betaflight SITL, OpenVINS, segmentation/color/PnP, ESKF and geometric
control. `config:=config/sim/archer_b2_costa_mesa.yaml` selects the shared map and
scene; standalone plants accept `--world-config` with the same file. Rendering
and ROS launch preparation share `flightstack_sim.calibration`, including the
one Arducam IMX477 12 MP perception input at **10° upward tilt** by default.
The other onboard camera is FPV-only. Set `arducam_uptilt_deg` in the world YAML
for another angle; the USD camera, its housing, OpenVINS and PnP update together.
See [simulation](flightstack_sim/README.md).

Simulation interfaces, policy training, domain randomization and visual-inertial
localization for drone racing. The active target is the surveyed **Costa Mesa
split-S course** with Ben's physical gate asset: two laps, 11 physical passages
and one virtual timing line per lap. Learning rollouts send commands through
**actual Betaflight**. The older Isaac surrogate tasks remain useful for geometry,
observation and dynamics diagnostics.

## Package layout

| Subpackage | Responsibility |
| --- | --- |
| `train/` | Betaflight PPO, rollout audits, actor export, skrl/rsl-rl trainers and the diagnostic pilot. |
| `drone_racer/interfaces/` | Betaflight transport, lockstep execution, firmware configuration and the CPU policy adapter. |
| `drone_racer/ros/` | ROS 2 observation bridge and ROS launch helpers. |
| `drone_racer/randomization/` | Gate and plant reset events, scene materials/lighting, shared recorded sensor timing. |
| `maps/` | Survey YAMLs, ordered course geometry, swept crossings, scene construction and procedural courses. |
| `drone_racer/vio/` | Live gate-fix observations, offline camera reconstruction, map alignment and gyro/acceleration checks. |
| `drone_racer/perception/` | GateNet/GatePoseNet inference, dataset adapters and one shared model implementation. |
| `drone_racer/data/` | ROS-bag auditing, timing extraction and demonstration recording. |
| `hardware/dynamics/` | Motor/body models, native plant, command contracts and system-identification tools. |
| `drone_racer/envs/`, `mdp/` | Isaac configurations, actions, observations, rewards, terminations and target commands. |
| `hardware/` | Alex’s measured Archer B2 profile, drone USDs, physical dimensions, frame conventions and calibrations. |
| `maps/assets/` | Gate USDs, floor materials and scene textures. |
| `drone_racer/viz/`, `drone_racer/tools/` | Visualization and course-building tools. |
| `drone_racer/validation/` | Reusable comparison and reporting utilities. |

`hardware/calibrations/` retains measured inputs and provenance. `docs/validation_20260920/`
retains supporting evidence with its original paths and hashes. Generated runs belong in gitignored `outputs/` and
`logs/`; ROS bags stay outside the package in `../ROSBAGS`.

Old campaign scripts, imported Rohan experiment configurations, duplicate
perception training trees and superseded instructions have been removed.
The previous tree is recoverable from remote history at `45b1779`:
`git show 45b1779:path/to/file`. Imports and commands use the new locations;
there are no compatibility wrappers. Existing local training and visual-drag
changes were retained in their new subpackages.

## Trusted hardware and local checkpoints

The [Archer B2 hardware profile](hardware/README.md) is credited to **Alex** and
sourced from his systematically measured `ROSBAGS/_supporting/archer_b2_hw.yaml`.
Physical training and the Betaflight numeric plant use its rectangular frame,
physical inertia, 6/11 ms motor lag, and roll/pitch authority factors 0.54/0.41.
Planner-adjusted single-arm inertia is retained separately as source metadata.

Checkpoint weights, including exported NPZ actors under `checkpoints/`, are
Git-ignored and kept locally. Calibration arrays and USD assets remain versioned.
Hugging Face storage and credentials are deferred.

Run `uv run --no-project --python "$PYTHON" python -m train --help` for the
standalone training command list; `python -m train betaflight --help` describes
the required inputs. The trainer runs its requested updates unless an explicit
`--stop-utc` deadline is supplied. No campaign-specific deadline is implicit.

## Randomization and scoring

Rohan Gulati's v3 reward is now active in the Betaflight trainer through the
explicit `rohan_costa_mesa_v1` adaptation. Richik Pal's visual randomization
has reusable `nominal`, `costa-mesa` and `richik-stress` presets, independent
component switches and seeded manifests. Their original commits remain in
the branch ancestry. See [sources, differences and commands](docs/rohan_richik_integration.md).

```bash
uv run --no-project --python "$PYTHON" python -m drone_racer.randomization \
  --preset costa-mesa --seed 31 --manifest outputs/costa_mesa/scene.json
```

`Isaac-Archer-B2-CostaMesa-Eval-v1` checks the same reward on the complete
24-target split-S route in Isaac. Learning rollouts continue through actual
Betaflight. Existing checkpoints have not been retrained by this integration.

- **Gate placement:** reset from the nominal survey, then sample translation,
  yaw and course scale. Repeated laps share a draw. Stacked openings share
  station displacement/yaw and retain their 2.7 m vertical separation and
  opposite passage directions. Aperture dimensions never scale with the map.
  Costa Mesa timing lines remain fixed. Duplicate lap entries have no second
  rendered/collidable frame.
- **Scoring:** only ordered forward crossings through the aperture count.
  Passage uses the segment's intersection with the plane, so fast motion cannot
  be scored from its endpoint alone. Reward progress uses the target from
  before advancement; switching targets creates no distance bonus. Terminal
  failure suppresses passage credit.
- **Scene appearance:** backdrop and gate-material edits respect selected
  environment IDs. USD handles belong to that environment instance. Dome light
  and RTX exposure are global renderer settings. Appearance ranges are explicit
  training assumptions.
- **Sensors:** Isaac and Betaflight replay the same contiguous camera/IMU age
  pairs at 50 Hz, preserving stalls and cross-sensor correlation. Training,
  stress-validation and reserved recordings remain separate. Episodes longer
  than their source trace are rejected rather than silently freezing timing.

The [randomization evidence](hardware/calibrations/aigp_drone691460/randomization_evidence.json)
records fresh audits of 26.6 GB from `ROSBAGS/flight_20260917_204052` and
`ROSBAGS/flight_20260920_004257`. They reproduce the installed calibration arrays
exactly: camera median age 27.5/29.6 ms and p99 66.3/49.0 ms; IMU median age
3.50/3.24 ms. The first flight includes a 655 ms camera-age tail.
These are recorder-availability ages, excluding detector/VIO computation.
Bag poses do not establish survey error or a VIO position-error distribution;
gate jitter widths remain declared training bounds.

## Run

Use the existing Isaac Sim **5.1 / Python 3.11** runtime. `./setup.sh` provisions
it under `vendor/` when needed. All Python commands go through `uv`; override
`PYTHON` below to reuse an installed interpreter. The numeric plant package and
flightstack SITL package must also be installed or available on `PYTHONPATH`.

```bash
export PYTHON=/path/to/isaac/python
export PYTHONPATH="$PWD:$PWD/../cakeflight-numeric-sim/src:$PWD/../AIGP_main_flightstack_ck_dev/sitl"
uv run --no-project --python "$PYTHON" python -m train.train_betaflight_policy --help
uv run --no-project --python "$PYTHON" python -m drone_racer.interfaces.evaluate_sitl_policy --help
```

Both commands accept `--gate-position-m`, `--gate-yaw-deg` and
`--course-scale-fraction` (all default to zero). For example,
`--gate-position-m 0.2 --gate-yaw-deg 5 --course-scale-fraction 0.02`
requests that training envelope. Plant DR is selected independently with
`--domain-randomization`; measured sensor timing uses `--timing-role train`.
The rollout report records the actual gate layout for independent replay.
See [Betaflight training](docs/betaflight_policy_training.md) for required actor,
firmware, EEPROM and plant inputs. `make help` lists the short launch commands; the learning-free pilot behind `make pilot`
is described in [the pilot runbook](docs/pilot_costa_mesa.md).

Regenerate bag-derived timing without selecting held-out data:

```bash
uv run --no-project --python "$PYTHON" python -m drone_racer.data.audit_recordings \
  ../ROSBAGS --bags flight_20260917_204052 flight_20260920_004257 \
  --output outputs/bag_audit
uv run --no-project --python "$PYTHON" python -m drone_racer.data.audit_sensor_timing \
  outputs/bag_audit --roles train --output outputs/sensor_timing
```

The timing output includes hash-verified arrays and `SOURCE.json`, readable by
`randomization.sensors.timing_traces(role, steps, root=Path(...))`. Install
`.[analysis]` for MCAP/OpenCV/SciPy tools. Offline reconstruction commands live
under `python -m drone_racer.vio.<module>`; see the
[localization audit](docs/bag_localization_audit.md).

GatePoseNet uses `perception/models/gatepose.py` for both baseline and
high-resolution recurrent configurations. Set `GPN_PKG_DIR` to a directory
containing `gatepose.yaml` and `model.pt`; no vendored `sys.path` injection is
needed. Detector-training infrastructure lives in the sibling
`perception-model-training` repository.

## Tests

Tests use PyTest; always prefix execution with `CUDA_VISIBLE_DEVICES=0`.
No tests are added for configuration-only experiment files.

```bash
CUDA_VISIBLE_DEVICES=0 uv run --no-project --python "$PYTHON" python -m pytest tests -q
CUDA_VISIBLE_DEVICES=0 uv run --no-project --python "$PYTHON" \
  python scripts/validation/isaac_pytest.py tests/isaac/test_randomization_integration.py -q
```

The offline suite covers real-bag timing replay, randomized course geometry,
ordered crossings and reward boundaries. Isaac tests launch the simulator to
check actual USD/PhysX geometry, reset isolation and material updates. Tests
requiring unavailable recorded rollouts or a launched simulator report skips.
Simulation checks do not establish physical-flight transfer.

The [flightstack simulator](flightstack_sim/README.md) owns the external-controller runtime, physics, sensors and scoring. The sibling flightstack `src/sim` is its ROS bridge. The Archer visual lives in `hardware/drones/archer_b2/archer_b2.usda` and Ben’s gate stays in `maps/assets/gate`; both are packaged here. The wrapper references the supplied `dual_camera_v6/Neros_Archer_B2.usd`, with both cameras and textures. It preserves Alex’s calibrated mass and physical inertia. The source model is photo-derived, not manufacturer CAD.

Background variation changes only the ground diffuse color, with fixed lighting
and existing assets. It remains fixed during preflight initialization; seeded
color changes start on flight time. No environment assets are loaded at runtime.

Flightstack simulation honors `geometric.thrust_max` from the flightstack airframe
configuration (currently 30 N collective). The controller ceiling is independent
of the calibrated full-throttle plant/RC scale; increasing the ceiling does not
rescale existing thrust commands.

The flightstack firmware monitor now polls Betaflight `MSP_ALTITUDE` and sends
`bf_altitude_m` plus a measurement sequence in simulator telemetry. The ROS
bridge uses only fresh MSP samples for the altimeter topic. Rebuild Betaflight
using the main stack's `bf_sitl build` to install the SITL fake-barometer
registration and NED-height-to-pressure input patch; old SITL binaries can
answer MSP with constant zero despite changing physical height. Validate the
unarmed 1 m step with the main stack's `test_sitl_altimeter.py` before testing
altimeter feedback. This is sensor emulation, not a change to flight gains.

Interactive ROS simulation waits indefinitely for Fly before its first arm.
Commanded disarm returns to a waiting state, allowing another start in the same
world; unexpected firmware disarm remains a reported fault. SIGINT/SIGTERM waits
for the Isaac worker to disarm/close Betaflight and write its report before the
parent exits. An interrupted run remains incomplete in the fixed-duration score,
with commanded stops reported separately.
