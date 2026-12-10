# Astra and the Ben-3ep OpenVLA checkpoint

[Watch the 30 fps DroneVLN and Astra replays, including all nine world-view comparisons and the individual camera feeds.](replays-30fps/README.md)

[Side-by-side video](paired.mp4) · [Astra only](astra.mp4) · [OpenVLA only](openvla.mp4) · [Astra report](astra.md) · [OpenVLA report](openvla.md)

## Results

GPT-6.2 Astra completed **6 of 9** matched simulator starts. OpenVLA Ben 3ep completed **2 of 9**. The recorded expert trajectories passed all nine, and holding the starting pose failed all nine. Both policies passed the original Gate 1 lower and turn-to-find-the-dog starts. Astra also completed the held-out Gate 1 upper → dinosaur sequence. OpenVLA reached a clearance stop before crossing on that start. Four original Astra recordings were reused and the other 14 flights were newly flown. These are nine selected starts in one scene.

| Measure | GPT-6.2 Astra | OpenVLA Ben 3ep |
|---|---:|---:|
| Original starts | 4/4 | 2/4 |
| Newer validation starts | 1/4 | 0/4 |
| Held-out composition | 1/1 | 0/1 |
| Accepted waypoint sets | 154/176 (87.5%) | 147/411 (35.8%) |
| Median inference request | 7.98 s | 0.20 s |
| Median per-flight RMS tracking error | 1.77 cm | 1.76 cm |
| Flights stopped for contact or clearance | 2 | 2 |

The single-gate and compound starts exposed different failures. OpenVLA flew through the wrong numbered gate twice, each time selecting the requested height. Astra completed both phases on Gate 2 upper → dinosaur, but an extra gate crossing invalidated the route. Similar controller tracking errors and different mission outcomes point to waypoint selection and task progress as priorities. The two backend reports describe each miss and link the corresponding solo clips.

| Matched start · paired clip | Split | Astra | OpenVLA Ben 3ep |
|---|---|---|---|
| [Approach and observe the dog](clips/paired/approach_dog.mp4) | Original | Pass | Miss |
| [Observe the dog from above](clips/paired/observe_above.mp4) | Original | Pass | Miss |
| [Gate 1 lower](clips/paired/gate_pass.mp4) | Original | Pass | Pass |
| [Turn and find the dog](clips/paired/find_dog.mp4) | Original | Pass | Pass |
| [Gate 2 upper](clips/paired/single_g2_upper_gate_val_00.mp4) | Ben validation | Pass | Miss |
| [Gate 1 lower → dog, offset start](clips/paired/recovery_g1_lower_dog_val_00.mp4) | Ben validation | Clearance stop | Miss |
| [Gate 1 lower → dog](clips/paired/transit_g1_lower_dog_val_00.mp4) | Ben validation | Clearance stop | Miss |
| [Gate 2 upper → dinosaur](clips/paired/transit_g2_upper_dino_val_00.mp4) | Ben validation | Miss | Clearance stop |
| [Gate 1 upper → dinosaur](clips/paired/composition_g1_upper_dino_test_00.mp4) | Ben test | Pass | Clearance stop |

## What the videos show

### Fixed-rate flight replays

The 30 fps collection uses the archived 50 Hz body poses. It interpolates position linearly and orientation with quaternion SLERP. The first-person camera uses the original 640 × 360 optics, mission-specific pitch and full scene. The world camera stays at the same elevated diagonal for every flight. It shows the measured airframe pose, both original landmark splats and both gate sets on a half-meter floor grid. The world view omits the room splat. Playback is at simulated real time, with no inference wall-clock delays.

Each task has four labeled source MP4s and three side-by-side MP4s. The world comparison holds the last pose of a shorter flight and labels the hold. The world feed in the single-model comparison and the corresponding lane in the two-model comparison come from the same source file.

To rebuild the display feeds from the evidence ZIP, use the configured Isaac and splat-export environments. Run the two rendering passes in sequence on the same GPU. Each pass skips finalized source files and writes new encodes through temporary files. The final command decodes and checks every source and comparison, including the panel positions and the shorter flight’s final pose.

```bash
study=docs/vla/evidence/ben_checkpoint_comparison
scripts/prepare_vla.sh --objects-only --output outputs/waypoint_validation/ben3ep-display-assets/landmarks.usdz
REPO_DIR="$PWD"
source scripts/isaac_python.sh
for view in first-person world; do
  PYTHONPATH="$PWD" UV_CACHE_DIR=/tmp/uv-cache uv run --no-project --python "$ISAAC_PYTHON" \
    python -u -m docs.vla.evidence.ben_checkpoint_comparison.render_views "$view"
done
scripts/run_vla_cpu.sh "$study/combine_views.py"
```

### Inference-observation reels

Each reel has nine chapters. The left camera in a comparison is GPT-6.2 Astra and the right camera is OpenVLA-Mini Ben 3ep. Each panel shows its actual 224 × 224 inference image upscaled for viewing. Its bottom-right scene map contains the fixed dog, dinosaur and gate locations, achieved XY path, current heading and altitude. Corresponding standalone and paired clips use the same map bounds. The overlay is added after inference. The models saw the original camera pixels.

The Astra reel runs 2:16, the OpenVLA reel 2:31 and the paired reel 3:01. Playback targets 4× simulation time. Each real observation gets at least one video frame. Camera timestamps indicate when the image and overlaid pose were captured. Each lane holds its last observation between requests. If a flight ends early, its comparison lane holds with the outcome and end time while the other lane continues.

The MP4s play at 12 frames per second, but the camera was saved only when the policy requested an image. On the 28-second dog approach, each backend saved nine images, from 1.0 to 26.6 s at 3.2-second intervals. At 4× playback that yields about 1.25 new images per second. Rejected plans could trigger another image after 0.2 simulated seconds, so some sections update more frequently. Inference wall time is excluded from the simulation clock. Smooth footage of the same flights would require rendering intermediate camera views from the saved pose traces, or recording a fixed-rate camera stream during flight.

## What was tested

- The four original seed-79 missions reuse the saved **calibrated Astra** runs. The new OpenVLA checkpoint flew each matched start. On the newer release, both backends flew four validation starts and one compositional test start. The two lower-gate-to-dog validation missions have identical spoken instructions and different starts. One is an offset recovery approach.
- The newer test split reserves the Gate 1 upper → dinosaur composition. One of these starts was flown live. Separately, each backend predicted actions for 24 saved expert exposures from six episodes of that composition, four per episode. One camera-replay episode is also the live test episode. We also evaluated the parent OpenVLA checkpoint on the identical exposures. All three sets matched on camera PNG bytes, instruction, pose, episode, tick and expected actions.
- Each live controller received the same course graph, exposure-aligned global pose, mission instruction and onboard image. Astra used the calibrated text prompt on subscription Codex. OpenVLA used its trained prompt and its checkpoint-specific normalization. Both returned forward, left, up and heading offsets for 0.5, 1.0 and 1.5 seconds. In pause mode these targets are executed over 1, 2 and 3 simulated seconds. Isaac paused during inference. The embedded geometric controller, Betaflight SITL, gentle drift, camera pitch, execution timing and mission scorer were shared.
- Mission success requires the ordered passages and views, terminal stop, full flight budget and clearance. The archived expert and a stationary trajectory were separately scored on every start. Camera-replay position error is the Euclidean distance to the expert's achieved future position. It answers a different question from closed-loop completion.

## Checkpoint and prompt comparisons

### Does shortening the compound instruction help?

On six validation images we ran each backend twice, once with the full instruction and once with only its current clause. We chose the clause using the expert gate-crossing time. Each of the three compound validation starts contributed one pre-crossing and one post-exit image. The models received no expert waypoint.

Astra's mean 1.5-second position error increased from 21.90 to 25.79 cm. On the post-exit Gate 2 → dinosaur image alone, shortening the instruction increased its error from 14.03 to 42.31 cm. Ben 3ep increased from 11.39 to 12.67 cm overall. Its post-exit mean improved slightly, from 20.07 to 19.62 cm, and its approach mean worsened. We kept the full mission instruction in the flights. A phase-aware prompt that **retains** the full goal would need its own closed-loop comparison. [Paired diagnostic results](clauses.csv)

### What changed in the waypoint predictions

Each row below uses the same 24 expert exposures. Errors are measured against the future **achieved** pose in the synthetic recording. A hold means predicting zero displacement from the current exposure.

| Predictor | Position at 0.5 s | Position at 1.0 s | Position at 1.5 s | Heading at 1.5 s |
|---|---:|---:|---:|---:|
| GPT-6.2 Astra | 7.53 cm | 14.22 cm | 20.59 cm | 10.97° |
| OpenVLA Ben 3ep | 6.87 cm | 13.41 cm | 19.68 cm | 10.26° |
| OpenVLA parent | 8.82 cm | 17.86 cm | 26.96 cm | 13.35° |

The new checkpoint reduced mean endpoint error by 7.28 cm (27%) relative to its parent and improved the four-frame average in all six sampled episodes. Holding position would have averaged 30.10 cm error. Astra and Ben 3ep were within 0.91 cm of each other on average, but made different errors.

Splitting the frames in half by expert displacement explains the difference. In the 12 larger movements, the expert travelled a mean 48.3 cm over 1.5 seconds. Astra predicted 44.7 cm, Ben 3ep predicted 30.5 cm, and its parent predicted 17.0 cm. Their respective position errors were 20.5, 26.7 and 42.5 cm. On the 12 smaller movements (expert mean 11.9 cm), their errors were 20.7, 12.7 and 11.4 cm. The new training recovered substantial travel on moving frames, while the parent was slightly more accurate on smaller movements. These measurements are endpoint displacements and include both direction and distance in the error. [Per-frame errors](frame-errors.csv)

### Model archive

The supplied ZIP contained a full native checkpoint at step 2,208, epoch three. Its config identifies step 11,926 of the earlier scene model as the initialization. Its new statistics record 23,532 transitions across 192 training trajectories. The release also contains 40 validation and 24 compositional test trajectories. The imported weights include the vision backbone, language backbone and projector. The ZIP SHA-256 is `3d8f0b06ce19530678faaabf74cfea61bb28e6911b245238699323dbd175eeda`. The restored native weights hash to `20ac8088d3225bf09da83aaff34b74fa4c65c4ef4bf2f38e89e742404fd7addd`. [Weights and restoration instructions](../../../../checkpoints/ben-3ep/README.md)

## Reproduce or inspect the runs

The evidence archive contains the exact policy images, requests, replies, simulator traces, decisions, scores and scene graph for the scored flights and frame replays. To regenerate the reports and videos from these records, use the configured project environment with FFmpeg installed. Run from the repository root.

```bash
study=docs/vla/evidence/ben_checkpoint_comparison
raw=outputs/waypoint_validation/ben3ep-evidence-replay
git lfs pull --include='docs/vla/evidence/ben_checkpoint_comparison/**'
unzip -q "$study/flight-evidence.zip" -d "$raw"
for backend in codex openvla; do
  for cohort in original validation composition; do
    scripts/run_vla_cpu.sh docs/vla/evidence/controller_robustness/score.py "$raw/$backend/$cohort" \
      --backend "$backend" --completed-only --expert-root "$raw/expert"
  done
done
scripts/run_vla_cpu.sh "$study/report.py" "$raw" "$raw/rendered" --media
```

To run fresh simulator and offline trials, restore the checkpoint and both source recording campaigns first. The signed-in Codex CLI and the local OpenVLA inference environment are described in the [inference runbook](../../waypoint_inference.md). The flight script uses the original four archived Astra runs when available. Use a new result directory for a new benchmark.

```bash
study=docs/vla/evidence/ben_checkpoint_comparison
root=outputs/waypoint_validation/ben3ep-astra-repeat
for backend in codex openvla; do
  bash "$study/fly.sh" "$backend" "$root"
done
for backend in codex openvla parent; do
  bash "$study/offline.sh" "$backend" "$root"
done
release=outputs/datasets/ben_continuous_256_scene
scripts/run_vla_cpu.sh "$study/clauses.py" "$root" --backend codex --release "$release" \
  --model gpt-6.2-astra --codex-prompt calibrated --timeout 60
VLA_CPU_VISIBLE_DEVICES=0 scripts/run_vla_cpu.sh "$study/clauses.py" "$root" --backend openvla \
  --release "$release" --checkpoint "$PWD/outputs/models/drone-scene-ft-ben-3ep/checkpoints/step-002208.pt" --timeout 60
scripts/run_vla_cpu.sh "$study/report.py" "$root" "$root/results" --media --bundle
```

[Flight-level results](flights.csv) · [Frame-level errors](frame-errors.csv) · [Active-clause results](clauses.csv) · [Raw evidence ZIP](flight-evidence.zip)
