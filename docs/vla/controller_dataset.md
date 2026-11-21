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
