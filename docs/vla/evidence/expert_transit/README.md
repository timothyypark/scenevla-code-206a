# Continuous gate-to-landmark flight data

This release is for indoor simulator waypoint learning in the surveyed nighttime-net layout. The dog and dinosaur are static landmarks. Each flight follows an instruction and ends with a scored exit or a settled landmark view. The full roster contains 168 gate-to-landmark flights across seven seen compositions, 32 single passages, 32 gate-approach corrections and 24 independent held-out Gate 1 upper → dinosaur flights. The full split is 192 train, 40 validation and 24 test. The first 64 are a subset of the 256 and have 56 train and eight validation flights.

## Read the dataset

Extract the scene ZIP and choose its top-level release directory. The reader checks the release hashes, opens an actual image/pose/instruction and prints its three target poses in map coordinates. The reader uses Python 3.11 and runs on CPU.

```bash
release="$PWD/ben_continuous_256_scene"
uv venv --python 3.11 .venv-reader
uv pip install --python .venv-reader/bin/python -r "$release/requirements-reader.txt"
uv run --no-project --python .venv-reader/bin/python python "$release/read_dataset.py" "$release"
```

| Input or target | Representation |
| --- | --- |
| Scene | Shared `scene_graph.json`, using `object_affordance_graph_v1`. Gate apertures, object geometry and relations use the same world frame as the pose. The pinned OpenVLA adapter loads this JSON when creating its scene-conditioned prompt. |
| Instruction | `steps/language_instruction`, an execution-grounded, machine-authored mission instruction. Pace is an experimental condition in the design. |
| Current state | `steps/observation/mocap_pose`, seven float32 values. The first three are global XYZ in metres. The next four are the Hamilton WXYZ orientation of body FLU in `nighttime_net_world`. The pose comes from Isaac at the camera exposure tick. |
| Vision | `steps/observation/image`, onboard RGB at 224 × 224. Each supervised observation samples the native 15 Hz camera at 3 Hz. |
| Waypoints | `steps/action`, 12 float32 values. Reshape to (3,4) for 0.5, 1.0 and 1.5 s. Each row gives forward, left, up in metres and signed yaw change in radians relative to the vehicle heading at the **current exposure**. Each horizon starts at that same pose. The last RLDS step carries a masked zero target. |

## Training and evaluation

Use a native OpenVLA-Mini checkout at commit `c58dc238e7fde0479f76a27292c738f2c7d11f83` and its training dependencies. The fork's `SCENE_WAYPOINT_TRAINING.md` documents model assets and the accelerator environment. Supply an extracted native VLA checkpoint including its sibling `config.json` and `dataset_statistics.json`. The bundled launcher initializes from these weights with a fresh optimizer. Set `HF_TOKEN` in the environment on the training machine when downloading model assets.

```bash
export OPENVLA_FORK=/path/to/openvla-mini
export OPENVLA_PYTHON=/path/to/training-venv/bin/python
export VLA_RUNS_DIR=/path/to/runs
checkpoint=/path/to/vla_12_5/checkpoints/step-011926.pt
bash "$release/train.sh" "$release" "$checkpoint" 2 continuous-smoke
```

The smoke command performs two optimizer steps. Use a fresh run ID for a longer run. `GPUS` and `PER_DEVICE_BATCH` select the device count and microbatch. Keep 64-flight and 256-flight experiments separate. To retain the original task families, create a single TFDS root with the original 1,000-flight release and **one** new release, using the simulation checkout and export interpreter. The merger retains split assignments and refits action statistics using training transitions only. It can use hard links when source and destination share a filesystem.

```bash
uv run --no-project --python "$RELEASE_PYTHON" python -m docs.vla.evidence.expert_transit.merge_training \
  outputs/datasets/controller_scene_waypoints_1000_v1 "$release" outputs/datasets/combined_transit_scene
bash "$release/train.sh" "$PWD/outputs/datasets/combined_transit_scene" "$checkpoint" 2 mixed-transit-smoke
```

Test the trained policy on the same fresh validation starts as the original checkpoint, using identical optics, waypoint timing, executor and simulation settings. Compare full-exit time and achieved transit speed alongside contacts, ordered completion and final view dwell. Preserve the compositional test for the selected checkpoint. The speed evidence in this release evaluates the demonstration generator.

## Reproduce collection and verification

Use the Isaac 5.1 project environment, the pinned geometric controller, the scene assets, the precomputed semantic visibility volume and the corrected Ben `batch_01_v1`. The end-to-end command expects the original dependency setup described in the project README. The supplied frozen `design.json` and `inputs.json` contain the generation roster, template parameters, and source rollout error samples. Copy them to a fresh campaign root to reproduce the generation on another machine. Preparing from scratch uses the original 48-flight pilot and benchmark records. For the TensorFlow export, use the interpreter in the project's scene-waypoint training guide and a sibling `drone-vln` checkout at `fa36c41`. Set `DRONE_VLN_SRC` to its src directory when using another location.

```bash
export RELEASE_PYTHON=/path/to/export-env/bin/python
root="$PWD/outputs/synthetic/ben_continuous_256_v1"
expert=/path/to/batch_01_v1
bash docs/vla/evidence/expert_transit/run.sh "$root" "$expert"
```

The baseline decelerates to rest at route knots. The revised reference carries velocity through monotone position changes and observes the gate while translating. Polynomial segments share position, velocity and acceleration at the knots. Repeated positions preserve required dwells. The revised simulator reference targets 0.38–0.44 m/s travel and 36–51°/s turns. The collection's gate speed criterion is 0.50 m/s and its body-rate criterion is 65°/s. The tracking, body clearance, motor, contact and terminal requirements remain in force. CPU qualification exercises nominal, heavier-offset and reduced-authority conditions. Isaac records the accepted flight. A separate class-color render checks actual target pixels, and a CPU audit reads back the saved evidence.

The first 64 include 16 matched pairs with identical starts. The acceptance check requires a median reduction of at least 25% in time to the plane and 20% in total flight time, increased median transit speed and fewer seconds moving below 0.05 m/s. At least 12 pairs must reach the gate sooner and move closer to Ben's held-back approach speed. Per-flight evidence also includes crossing offset, incidence, landmark approach speed and final standoff. Ben supplied single-maneuver demonstrations from one layout. The composed missions combine those primitives and the controller enforces its own terminal dwell.

For the remaining train and validation flights, every other start within each task, opening, target and split also tries a moderately more oblique crossing. It uses the same initial state, pace and controller conditions. A variant is retained only if its achieved angle **and** its two-dimensional crossing offset are closer to the Ben flight that supplied its template. Its gate speed must also reach 95% of the original and its time to the plane must be within 5% of the original or quicker. The full release includes the selection receipts, the per-flight data and a gate-by-gate comparison with separate held-back expert examples. The reserved composition uses its original independent starts.

The recording archive mirrors each release record's `source` path. Open `review.mp4` for playback, `physx/rgb.mkv` for lossless onboard frames, `physx/frames.jsonl` for exposure ticks and `physx/physics.npz` for achieved telemetry. The scene ZIP includes the paired flight scores, pixel-level audit counts and an example decoded pose. SHA-256 sidecars identify the published archives.

The 256-flight ZIP includes `evidence/RESULTS.md` with measured speed, near-stationary time, task coverage, gate-by-gate comparison with Ben and checkpoint decoder clipping.

## Reproduction kit

The separate reproduction ZIP contains the simulator source, original scene assets, class-color volume, controller source, pinned OpenVLA and drone-vln loaders, frozen generation inputs, reference expert telemetry and the starting OpenVLA checkpoint. Extract it beside your installed Isaac 5.1 environment. The simulator records the current Git commit when generating a new reference. In a source-only extracted kit initialize a local snapshot once to supply that provenance. Set `ISAAC_PYTHON` to your Isaac Sim 5.1 / Isaac Lab 2.3.1 Python interpreter. The simulator uses Linux, FFmpeg, OpenCV, USD and an NVIDIA rendering GPU.

```bash
cd simulator
git init -q
git add drone_vla flightstack_sim docs/vla/evidence/expert_transit
git -c user.name=Local -c user.email=local@localhost commit -qm "Imported simulator generation snapshot"
export ISAAC_PYTHON=/path/to/isaac/bin/python
export DRONE_VLN_SRC="$PWD/../drone-vln/src"
export RELEASE_PYTHON=/path/to/export-venv/bin/python
bash docs/vla/evidence/expert_transit/run.sh "$PWD/outputs/synthetic/ben_continuous_256_v1" "$PWD/../expert"
```

Extract the original `controller_scene_waypoints_1000_v1.zip` into `simulator/outputs/datasets` for the combined-training decoder audit and mixed-data workflow. The new scene ZIP can be read or trained on independently. The original checkpoint is in `simulator/outputs/models/vla_12_5` inside the kit. The recorded reference/hash files identify the local originals. For export, install the reader packages plus `opencv-python-headless==4.10.0.84`, `scipy`, `pytest`, `pyyaml` and the scene-graph dependencies in the project export guide. Use `sha256sum -c` on the sidecar beside each archive before extraction.

## Workstation checkpoint comparison

The diagnostic uses the original checkpoint and a copy with its last Qwen decoder block updated. It uses 128 optimizer updates of four examples drawn from a 1,024-example training reservoir balanced across both sources and four mission phases. Its decoder normalization uses all original and first-wave training actions. Both models fly the same eight validation starts. The 24 compositional test flights are reserved for subsequent evaluation.

Use the original scene dataset and first-wave release. The reproduction kit includes the patched inference loader, tokenizer, original training phase metadata and clocked Linux x86-64 SITL executable. Extract with `unzip` to preserve the executable bits. Supply the existing CUDA Torch 2.5.1 / torchvision 0.20.1 Python 3.10 environment. The single-GPU jobs share the recorder lock and release it between policy flights. The outputs include a native checkpoint, normalization, training losses, and per-flight reports and scores. Run these commands from the simulator checkout.

```bash
export OPENVLA_BASE_PYTHON=/path/to/torch-2.5.1/bin/python
source outputs/openvla-runtime/env.sh
bash scripts/setup_openvla_inference.sh
bash docs/vla/evidence/expert_transit/compare_checkpoints.sh "$PWD/outputs/synthetic/ben_continuous_256_v1"
```

The comparison writes `checkpoint-comparison/comparison.json` under the campaign. It reports ordered completion, full passages, collisions and path length per second of simulated flight. Transfer `outputs/models/ben_continuous_64_last_block.zip` to move the diagnostic checkpoint. Its weights, configuration and decoder statistics must stay together. After extraction, set `OPENVLA_CHECKPOINT` to the enclosed `checkpoints/step-000128.pt` when using the local inference runtime.
