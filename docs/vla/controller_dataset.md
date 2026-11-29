# Controller-feasible replacement recordings

The requested endpoint is 1,000 distinct, qualified flights with preliminary
language labels. The user selected the geometric controller with independent
camera-attention verification. The acados controller is not used for this
collection. The original 1,000 kinematic recordings remain intact and are not
reclassified as feasible.

`configs/vla/missions/collection_1000.yaml` retains the calibrated Archer plant,
static gate layout, conservative limits and three stress cases from the pilot.
It contains the 17 existing families plus approach-the-dinosaur, gate-2-then-dog,
and gate-2-then-gate-1. Fifty batches of 20 produce 50 variations per family,
using distinct seeded starts, timing and view variation. This replaces the
gate-only camera dataset with the broader requested task curriculum; it is not
a byte-for-byte retiming of the old videos.

Every admitted episode requires:

1. Full motor-driven CPU execution under nominal, +4% mass/offset and −5%
   roll/pitch authority/offset conditions, with all configured limits passing.
2. Actual nominal Isaac/PhysX execution using the same controller and calibrated
   plant, with rigidly attached camera, 480 Hz physics, 120 Hz state and 15 Hz RGB.
3. Rendered contribution checks showing required targets visible, absent or
   present alongside a distractor, as specified by the task phases.
4. Independent rechecks of CPU traces, PhysX trajectory, RGB/state integrity,
   frame timestamps, gate sequence, attention and stable terminal hover.

Failures remain recorded and cannot enter the final catalog. No acceptance
limit is loosened to reach the requested count. The simulation qualification
covers the configured model and uncertainty cases, not physical-flight transfer.

## Storage and labels

The campaign records new camera frames directly to `physx/rgb.mkv` using
lossless H.264 RGB. The recorder hashes the captured pixels and decodes every
frame to verify its hash before sealing the flight. For a previously completed
flight with PNGs, the packer adds an archive and verifies each decoded frame
against the original PNG and its integrity entry. It preserves all existing
PNGs and original completion receipts. In both formats, `physx/media.json`
records the archive hash and ordered per-frame pixel hashes.

`review.mp4` is a separate browser-compatible review encoding. Its frame rate
and simulation clock match the lossless source. The lossless recording remains
the RGB training source, and the existing recorder/auditor can read either
retained PNG recordings or new archives.

For frame-level training access, `drone_vla.flight_media.recorded_images`
iterates the checked pixels alongside `physx/frames.jsonl`. It yields OpenCV
BGR arrays; convert with `pixels[:, :, ::-1]` for RGB. The `image` field retains
the original logical frame name; when `media.json` exists, use this reader
to locate the stored pixels. Segment labels use simulation seconds;
use half-open intervals `[start_s, end_s)` to select frames at task boundaries.

The [three qualified new task examples](evidence/controller_collection_pilot_20261120/README.md)
include review videos, sampled camera frames and preliminary descriptions.
The [1,000-trajectory CPU report](evidence/controller_1000_cpu_20261120.json)
records 3,000 passed stress trials and the associated report hashes. It covers
CPU qualification only; final recording qualification is tracked separately.

Preliminary instructions and outcome summaries use accepted executed phases,
actual gate crossings and rendered target evidence. A “turn around” phrase is
added only when the actual net yaw change for that object step is 150–210°.
Each task step receives a timestamped segment label. Every record also includes
sampled RGB contact sheets for visual review, with the video and timeline in
the labeling page.

These automatic drafts are **not a claim that a vision model watched every
video**. `label_provenance` distinguishes the evidence-based draft, sampled-RGB
review and full-video review. Labels start `unreviewed`; manually reviewed frame
samples must be recorded separately, and do not imply full-video review. This
lets a reviewer correct the words without changing the flight evidence.

A separate local RGB object-check pass uses
[Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct), pinned at
`89644892e4d85e24eaac8bacfd4f463576704203` with Apache-2.0 model licensing.
It reads 20 chronological RGB samples plus phase midpoints and gate-crossing
anchors from each actual recording. Images stay local. The model identifies
the dog, dinosaur and PVC gates independently in each frame, without receiving
the task script or desired action sequence. Positive object observations must
also agree with the rendered semantic-contribution evidence. Unsupported model
predictions and missed objects are retained and flagged for review; they do not
become claims in the displayed observation timeline.

Freeform narration was rejected after the pilot invented a crossing, reversed
a gate sequence and misidentified an end target. The model therefore makes no
motion or gate-order claims. Those parts of the preliminary language labels
come from validated execution, including numbered gate crossings and measured
yaw changes. RGB results are saved separately as `visual_caption`, with raw
per-frame responses, confirmed observations, disagreements, input frame
IDs/times, source hashes, model revision and prompt.

The [RGB pilot report](evidence/controller_caption_qualification_20261120.json)
records the rejected narration and the grounded replacement. The final dog and
dinosaur identifications were correct, but 61 of 83 sampled frames had at least
one model/render disagreement. Those frames remain flagged; the model's raw
predictions are not training-label truth.

Visual descriptions do not affect flight acceptance or overwrite factual event
records. The labeling page shows the object-observation timeline separately and
lets the user copy it into the editable outcome description. Observations remain
unreviewed; sampled-frame inference is not full-video review.

## Run and resume

```bash
# Six independent CPU workers; individual attempts and failures are retained.
scripts/run_vla_cpu.sh -m drone_vla.collection_campaign generate \
  --root outputs/synthetic/controller_feasible_1000_20261120 --workers 6

# In another terminal, use an available GPU. It waits for each CPU batch.
# Run this only after checking GPU availability with nvidia-smi.
scripts/run_vla_cpu.sh -m drone_vla.collection_campaign collect \
  --root outputs/synthetic/controller_feasible_1000_20261120 --gpu 0

# Counts each acceptance stage separately; this does not rerun the simulations.
scripts/run_vla_cpu.sh -m drone_vla.collection_campaign status \
  --root outputs/synthetic/controller_feasible_1000_20261120
```

The collector explicitly selects the GPU for Isaac subprocesses, even though
the parent uses the CPU wrapper. It preserves the existing runtime and never
operates aircraft. It stops before starting another batch if disk free space
falls below 20 GiB. Solver-free CPU qualification and GPU recording may overlap;
GPU workloads are serialized.

For the separate local video-label stage:

```bash
scripts/setup_vla_captions.sh
# Test on the three qualified examples first.
CUDA_VISIBLE_DEVICES=0 scripts/run_vla_captions.sh batch \
  --root outputs/synthetic/collection_pilot_20261120
# Then wait for each qualified collection batch and describe its videos.
scripts/run_vla_captions.sh campaign \
  --root outputs/synthetic/controller_feasible_1000_20261120 --gpu 0
```

The public model download uses bounded byte ranges and checks the complete
SHA-256 before loading. Caption dependencies live under `external/caption_python`;
the shared Isaac packages remain unchanged. Captioning uses the same GPU lock
as the two Isaac stages. Each batch releases its model/GPU allocation on exit.
The captioned review page is `video_language/index.html` at batch or campaign
level. `video_labels_complete.json` is written only when all requested
controller-qualified episodes also have preliminary visual descriptions.

After both stages finish, export the compact evidence for version control:

```bash
scripts/run_vla_cpu.sh -m drone_vla.campaign_report \
  --root outputs/synthetic/controller_feasible_1000_20261120 \
  --output docs/vla/evidence/controller_feasible_1000_20261120
```

This command requires the final CPU, flight and video-label markers, verifies
each batch's report and label hashes, checks unique references, and verifies
each caption's RGB/state evidence before writing the index. Its summary includes
task counts, total duration, stress-trial count and worst CPU/PhysX metrics.
It refuses an unfinished campaign; it never upgrades partial evidence to a
completed dataset. The exported records retain local video paths and label
provenance, while the large recordings remain in the collection directory.

The campaign plan freezes the suite hash, requested count, batch size and seed.
Completed CPU batches and completed collection batches are checkpointed and
can be skipped on rerun after their manifest/report hashes are checked. Within
an interrupted rendering batch, complete recordings/visibility checks are
revalidated and retained. Incomplete episode directories are preserved and
require explicit recovery into a new output; they are never overwritten.
The run stops on a failed batch rather than claiming a smaller dataset as 1,000.

Progress is in each `batch_*/batch_manifest.json`, `cpu_complete.json`,
`collection_complete.json`, and the CPU/PhysX/visibility logs. The root
`collection_complete.json` is written **only after all 1,000 recordings qualify**.
The final review page is `language/index.html`, with a full `episodes.jsonl`.
Per-batch labeling pages are available sooner under `batch_*/language/index.html`.

Use the [existing language merge workflow](flight_language_review.md#label-the-recordings)
to import manually reviewed labels into a new manifest. Dataset RGB, state and
review videos remain local; source code, configuration and portable audit
records belong in Git. Do not infer completion from the existence of the
campaign directory or from CPU qualification alone.

## Export completed flights for Stanford OpenVLA-Mini

The full local release is `outputs/datasets/controller_waypoints_1000_v1/`.
Verification finished on November 28, 2026. This directory is the OpenVLA-Mini
dataset root to upload or copy. It contains 11.56 GiB, including 162,154
supervised examples and 1,000 terminal images across 20 task families.

| Split | Flights | Supervised examples |
|---|---:|---:|
| Train | 800 | 129,606 |
| Validation | 100 | 16,300 |
| Test | 100 | 16,248 |

The audit matched all 163,154 exported images to the source camera and all
162,154 action targets to the 480 Hz physics traces. The registered
OpenVLA-Mini loader consumed a batch. The local verification receipt is
`outputs/campaign_runs/20261127T214442Z/verification.json`. All 1,000 language
labels remain drafts pending human review at
`outputs/synthetic/controller_feasible_1000_20261120/language/index.html`.

The first release is `outputs/datasets/controller_waypoints_300_v1/`. It contains
48,788 supervised examples from 300 simulations. The split counts are 38,890
examples from 240 training flights, 6,587 from 40 validation flights and 3,311
from 20 test flights. Use this directory directly to read a training batch.

From this checkout, use the existing campaign as the source. Each completed batch
already has a hash-linked qualification report covering the CPU controller stress
trials, motor-driven PhysX execution, recording integrity and rendered attention.
The export reads those receipts and the original lossless camera/state recordings.
A stopped campaign can supply a release. Additional caption inference and simulator
reruns are unnecessary for this step.

```bash
uv venv --python 3.11 /tmp/isaac-vla-release-env
uv pip install --python /tmp/isaac-vla-release-env/bin/python \
  'tensorflow==2.15.0' 'tensorflow-datasets==4.9.3' 'tensorflow-metadata==1.14.0' \
  'setuptools<81' 'numpy<2' 'opencv-python-headless<4.12' scipy pyyaml pillow pytest

export VLA_WAYPOINT_CAMPAIGN="$PWD/outputs/synthetic/controller_feasible_1000_20261120"
export VLA_WAYPOINT_RELEASE="$PWD/outputs/datasets/controller_waypoints_next"
CUDA_VISIBLE_DEVICES='' OPENCV_FFMPEG_THREADS=2 uv run --no-project \
  --python /tmp/isaac-vla-release-env/bin/python -m drone_vla.waypoint_dataset \
  "$VLA_WAYPOINT_CAMPAIGN" "$VLA_WAYPOINT_RELEASE" --workers 6
uv run --no-project --python /tmp/isaac-vla-release-env/bin/python -m pytest -q \
  tests/vla/test_waypoint_release.py::test_recorded_waypoints_match_rlds
```

The release contains native TFDS shards under `drone_waypoint/1.0.0`.
`release.json` records the batch, task, source identifiers, layout/plant hashes,
split and example count for each flight, plus SHA-256 hashes of the release files.
Batch numbers ending in 3 go to validation, those ending in 7 go to test, and
the remaining batches go to training. Each batch covers the same 20 task families.
These splits measure variation between flights on the same scene and layout.

Every third of a second the exporter takes the rigid-camera RGB frame, resizes it
to 224×224 and stores it as PNG. The instruction is the whole mission's
evidence-based language draft. The four targets are forward, left and up in
meters plus signed yaw change in radians. Translation uses heading at the
observation tick, with roll and pitch removed. Each target ends exactly 240
physics ticks (0.5 s) later in the **measured** PhysX trajectory. To recover the
target, rotate the horizontal displacement by the current yaw, add the current
position, and add the yaw change to the current yaw. The last observed frame
is an RLDS terminal step and the loader removes it before sampling supervised
actions. Actions near the end with insufficient lookahead are omitted.

For the complete 1,000-flight release, wait for the campaign's root
`collection_complete.json`, then export to `outputs/datasets/controller_waypoints_1000_v1`.
Set `VLA_WAYPOINT_RELEASE` to that directory and `VLA_WAYPOINT_CAMPAIGN` to the
source campaign. The `test_every_waypoint_against_physics_trace` integration
check reads every shard, matches each stored PNG to the resized camera frame at
its recorded tick, reconstructs each supervised action from the physics trace,
and checks the instructions, episode splits, terminal flags and training quantiles.
Run the loader check below against the same release. The campaign's
`language/index.html` provides the review page for all 1,000 instructions.

### Read a training batch

The sibling Stanford checkout at `0822b36227b5a771be4eb2680e34c559734c8fdc`
needs the dataset registration in `patches/openvla-mini-drone-waypoint.patch`.
The local checkout already has it. On a clean copy at that revision, run
`git -C ../openvla-mini apply "$PWD/patches/openvla-mini-drone-waypoint.patch"`.
The registered VLA config is `prism-qwen25-dinosiglip-224px+0_5b+mx-drone-waypoint`.
Its dataset root is the directory containing `release.json` and
`train_statistics.json`. OpenVLA normalizes all four action dimensions using
the training split's 1st and 99th percentiles. Its tokenizer clips the tails
during training. The shards retain the metric actions.

Use the upstream environment for the loader check. The commands below run from
the Isaac checkout and only need the public Qwen tokenizer files. Point
`VLA_QWEN_TOKENIZER` at a local snapshot of `Qwen/Qwen2.5-0.5B` revision
`060db6499f32faf8b98477b0a26969ef7d8b9987`.

```bash
export VLA_WAYPOINT_RELEASE="$PWD/outputs/datasets/controller_waypoints_1000_v1"
export VLA_QWEN_TOKENIZER=/tmp/isaac-waypoint-qwen-tokenizer
uv venv --python 3.11 /tmp/isaac-openvla-mini-env
uv pip install --python /tmp/isaac-openvla-mini-env/bin/python -e ../openvla-mini \
  'tensorflow-metadata==1.14.0' 'setuptools<81' 'huggingface-hub<1' 'numpy<2' pytest
PRISMATIC_DATA_ROOT="$PWD/outputs/datasets" OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 \
  TF_NUM_INTEROP_THREADS=2 uv run --no-project --python /tmp/isaac-openvla-mini-env/bin/python \
  -m pytest -q tests/vla/test_waypoint_release.py::test_openvla_training_batch
```

This checks the trainer's dataset factory, Qwen action-token round trip, language
prompt, supervision mask and collated DINO/SigLIP image tensors. It initializes
the vision preprocessing locally. Learned waypoint accuracy and closed-loop
performance require training and evaluation.

### Train on two A100 80 GB GPUs on one node

Use the full release directory as `VLA_WAYPOINT_RELEASE` on the training host.
Both workers must see the same release, base model and output directory. Use the
OpenVLA-Mini training environment with CUDA-enabled PyTorch and FlashAttention 2.
Set `OPENVLA_PYTHON` to that environment's Python executable.

1. On a fresh Stanford checkout at `0822b36227b5a771be4eb2680e34c559734c8fdc`,
   apply `patches/openvla-mini-drone-waypoint.patch` from the Isaac checkout,
   then apply `patches/openvla-mini-drone-distributed.patch` using `git apply`.
   The existing local Stanford checkout already contains the first patch.
   The second patch assigns disjoint training episodes to the two processes
   before shuffling. Both use the same training-split normalization statistics.
2. Stage the [Stanford base VLM](https://huggingface.co/Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b/tree/main)
   in a local directory containing its `config.json` and
   `checkpoints/step-020792-epoch-01-loss=0.5268.pt`. The local model loader
   opens `checkpoints/latest-checkpoint.pt`. In that checkpoint directory,
   create the link with `ln -s step-020792-epoch-01-loss=0.5268.pt latest-checkpoint.pt`.
   Set `BASE_VLM_DIR` to the absolute path to the model directory.
   The trainer also reads a Hugging Face token file (defaults to `.hf_token`
   in the Stanford checkout) and loads the Qwen and vision backbone assets.
3. From the patched Stanford checkout, launch one process per GPU. Set
   `VLA_RUNS_DIR` to a persistent directory for checkpoints and logs.

```bash
export PRISMATIC_DATA_ROOT="$(dirname "$VLA_WAYPOINT_RELEASE")"
uv run --no-project --python "$OPENVLA_PYTHON" -m torch.distributed.run \
  --standalone --nnodes=1 --nproc-per-node=2 vla-scripts/train.py \
  --vla.type prism-qwen25-dinosiglip-224px+0_5b+mx-drone-waypoint \
  --vla.base_vlm "$BASE_VLM_DIR" --data_root_dir "$VLA_WAYPOINT_RELEASE" \
  --vla.expected_world_size 2 --vla.per_device_batch_size 16 \
  --vla.global_batch_size 32 --vla.max_steps 12151 \
  --run_root_dir "$VLA_RUNS_DIR" --run_id drone-2xa100-3ep --trackers '["jsonl"]'
```

At 32 examples per optimizer step, 4,051 steps sample one training-split
equivalent and 12,151 sample three (129,606 examples per equivalent). The
loader repeats and shuffles. The VLA loop requires one microbatch per optimizer
step per GPU. If memory requires 8 examples per GPU, set the global batch to
16 and use 24,302 steps for three equivalents. Use a distinct run ID for a
short hardware check. GPU memory, NCCL communication and checkpoint writing
should be measured on the target node.

A local two-process CPU/Gloo check parsed these batch and step settings with
the native trainer and read a 16-example batch on each rank. The assigned
episode IDs covered all 800 training flights, 400 on each rank with zero
overlap. Both ranks loaded the release-wide training normalization quantiles.

### Verify and review the first release

All 48,788 action targets in the local release were reconstructed independently
against the 480 Hz PhysX traces. The corpus audit checks the RGB/instruction
episode join, terminal masks, split identities, file checksums and training
quantiles. All 49,088 exported RGB images (48,788 supervised steps and 300
terminal frames) matched the resized source camera pixels at their recorded
ticks. A two-example CUDA forward and backward pass through the
Qwen 0.5B, DINOv2 and SigLIP architecture produced finite loss and gradients
using locally initialized weights. It performed zero optimizer steps.

The source recordings cover 4.54 simulated hours on Alex's calibrated Archer
B2 plant. All 20 task families have 15 flights each. The worst recorded PhysX
tracking error was 0.01532 m and minimum modeled clearance was 0.09686 m.
32.6% of the training targets move less than 1 cm and turn less than 1 degree
over the horizon. Upstream percentile normalization clips at least one axis
in 7.56% of training examples. The raw metric targets remain available in TFDS.

Open `outputs/datasets/controller_waypoints_300_label_review/index.html` to
inspect the video, mission, executed events, and editable instruction for each
flight. The accompanying catalog preserves the mapping to all 300 episode IDs.
To use your decisions, mark accepted instructions reviewed, enter your reviewer
name and download the annotations from the page. Then run from this checkout:

```bash
review=outputs/datasets/controller_waypoints_300_label_review
scripts/run_vla_cpu.sh -m drone_vla.episode_catalog merge \
  --catalog "$review/episodes.jsonl" --annotations "$HOME/Downloads/flight_annotations.json" \
  --output "$review/reviewed.jsonl"
CUDA_VISIBLE_DEVICES='' uv run --no-project --python /tmp/isaac-vla-release-env/bin/python \
  -m drone_vla.waypoint_dataset "$VLA_WAYPOINT_CAMPAIGN" outputs/datasets/controller_waypoints_reviewed \
  --reviewed-catalog "$review/reviewed.jsonl"
```

The reviewed export includes only episodes with a reviewed instruction and a
named reviewer. It preserves original batch splits and fits fresh training
statistics. Include at least one accepted training flight to fit those statistics.

### Convert the pushed drone-vln format

The `convert-isaac` command on `drone-vln/main` at `fa36c41` writes a sealed
v1 world-ENU displacement dataset from a `manual_betaflight_episode_v2`
recording. Pair that release with its original Isaac episode. The converter
checks both provenance hashes, the original XYZ labels, their 0.5 s horizon,
image identity, exact telemetry ticks and body orientation. It writes the
same four-action TFDS schema, with each tick expressed in that release's
source physics clock. Supply one `--pair` per flight to combine v1 exports.
The original split, group and instruction are preserved. The release's
`format_converted_only` provenance keeps manual recordings separate from
controller-qualified demonstrations.

```bash
PYTHONPATH="$PWD/../drone-vln/src" CUDA_VISIBLE_DEVICES='' uv run --no-project \
  --python /tmp/isaac-vla-release-env/bin/python -m drone_vla.migrate_vln_waypoints \
  outputs/datasets/migrated_vln_release --pair /path/to/sealed_v1 /path/to/original_manual_episode
```

The local `outputs/datasets/vln_v1_migration_example/` is a five-example
conversion from a retained Betaflight simulator control check. Its text is a
smoke-test instruction. World-XYZ labels alone omit yaw at the target time.
Recovering the new action requires synchronized heading at both endpoints.
Kinematic camera recordings also lack motor-driven qualification. Their
mission definitions can be flown through the existing collector for that evidence.

To reproduce the all-flight check and the migration check, set
`VLA_WAYPOINT_RELEASE` to the 300-flight release, `VLA_WAYPOINT_CAMPAIGN`
to its source and `VLA_LEGACY_RAW` to
`outputs/vla_validation/pilot_compatibility/sustained_warm/run/episode_000000`.
Run the following from the Isaac checkout:

```bash
PYTHONPATH="$PWD/../drone-vln/src" CUDA_VISIBLE_DEVICES='' uv run --no-project \
  --python /tmp/isaac-vla-release-env/bin/python -m pytest -q tests/vla/test_waypoint_release.py \
  -k 'not openvla_training_batch'
```

For the additional model check, set `VLA_CHECK_MODEL=1` and choose a free GPU
when running `test_openvla_training_batch` above. It exercises the model input,
loss and backward pass without creating an optimizer or updating weights.
