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

New RGB PNG sequences are encoded as `physx/rgb.mkv` using lossless H.264 RGB.
Every decoded frame is compared byte-for-byte with its source pixels before
removing that new episode's PNG intermediates. `media.json` retains per-frame
pixel hashes, source PNG hashes, source integrity hash and archive hash; the
completion inventory is updated to the checked archive. State and physics
traces are unchanged. The first measured conversion reduced 47 MB to 11 MB.
Old recordings are never converted by the campaign.

`review.mp4` is a separate browser-compatible review encoding. Its frame rate
and simulation clock match the lossless source. The lossless recording remains
the RGB training source, and the existing recorder/auditor can read either
retained PNG recordings or new archives.

For frame-level training access, `drone_vla.flight_media.recorded_images`
iterates the checked pixels alongside `physx/frames.jsonl`. It yields OpenCV
BGR arrays; convert with `pixels[:, :, ::-1]` for RGB. The `image` field retains
the original logical frame name; when `media.json` exists, use this reader
instead of opening the removed PNG path. Segment labels use simulation seconds;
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
