# Visual evidence and video edit plan

[Website plan](README.md) · [Technical dossier](project-dossier.md) · [Run index](matched-runs.csv) · [Full video library](../videos.md)

This is an edit brief. The source clips already exist. The narrated film, captions, new illustrations and public hosting are future work. Use the opening seconds to show a task that viewers can judge themselves. Then explain what information and equipment made the flight possible.

## Proposed 90-second purpose-and-action film

Target times are **positions in the future edit**. The source windows below are suggestions based on the scored events. Check the actual in and out frames during editing. Label a cut, speed change or pause explicitly. Leave readers a full-length version that preserves both clocks' interpretation.

| Edit time | Picture and source | Suggested narration or text |
|---|---|---|
| 00–08 s | Start on the [populated second warehouse](../evidence/warehouse_flythroughs/warehouse-night-2-placed-360.mp4). Cut to [M11 cockpit](../evidence/warehouse_blue_mat/videos-30fps/gate_2_right_to_dinosaur/3-Astra.mp4) at the start. Tag the first shot “free camera” and the next “simulated flight”. | “Can a drone follow a sentence through a warehouse? Here the job is to fly through the right opening, then stop with the dinosaur in view.” |
| 08–19 s | Show the [launch map](../evidence/warehouse_blue_mat/verification/launch-map.png), one actual M11 exposure, a sentence and a portal marker. Introduce the model names. | “Both models receive a camera image, their position and orientation, the instruction and a map. Each proposes three short moves to the same controller.” |
| 19–30 s | Show [Ben's control analysis](../evidence/ben_flights/flight-controls.png) and brief approved human and synthetic clips from the list below. If clips cannot be released, use a credited diagram of the paired timing change. | “We studied how an expert pilot turned while moving. Our revised synthetic flights spent less time nearly stationary on the way to a gate.” |
| 30–43 s | Show O03 with the [two world views](../evidence/ben_checkpoint_comparison/replays-30fps/gate_pass/2-worlds.mp4). Use a labeled cut from about 5–11 s to 34–41 s. Preserve the two panels' common clock within each cut. | “On this original course, both policies cleared the lower opening. Astra cleared in about ten simulated seconds. DroneVLN took about forty.” |
| 43–59 s | Return to [M11 worlds](../evidence/warehouse_blue_mat/videos-30fps/gate_2_right_to_dinosaur/2-worlds.mp4), approximately 5–18 s, then show the [Astra final view](../evidence/warehouse_blue_mat/videos-30fps/gate_2_right_to_dinosaur/3-Astra.mp4) near 49–52 s. | “Both had all sixteen waypoint plans accepted. Only Astra cleared the requested opening and settled with the dinosaur in view. DroneVLN stayed short of the gate.” |
| 59–73 s | Show [F04 Astra](../evidence/warehouse_photo_layout/videos-30fps/gate_1_lower/3-Astra.mp4) around its 9.4 s center crossing and [M04 Astra](../evidence/warehouse_blue_mat/videos-30fps/gate_1_lower/3-Astra.mp4) with the mat start labeled. Place the two launch markers on the same map. | “Then we changed only the launch positions. On this mission the same controller rejected all eleven of Astra's plans from the mat. A reference flight confirmed the route was possible.” |
| 73–84 s | Show the F and M scorecards with counts. Move from mission success to per-request latency in a separate graphic. | “Across eleven missions, Astra dropped from ten completions to five. DroneVLN finished one from each set of starts and replied much faster. We paused the simulator during inference.” |
| 84–90 s | End on the dog approach [M01](../evidence/warehouse_blue_mat/videos-30fps/approach_dog/2-worlds.mp4), credits and short link to results. | “Our next challenge is choosing the right path and knowing when to stop.” |

Treat the wording as a script draft pending contribution and time-boundary review. Keep “known map · simulated state · inference paused” visible during comparisons. On a small screen, follow each wide pair with a larger single-camera detail where useful. Avoid cropping away the model labels or the relevant gate.

### Alternative short excerpts

| Story | Source | Caption to accompany it |
|---|---|---|
| A success for both | [Original lower gate, DroneVLN](../evidence/ben_checkpoint_comparison/replays-30fps/gate_pass/1-DroneVLN.mp4) and [Astra](../evidence/ben_checkpoint_comparison/replays-30fps/gate_pass/3-Astra.mp4) | “Both policies pass. The same simulated gate takes different amounts of time to clear.” |
| Correct height, wrong gate | [O05 worlds](../evidence/ben_checkpoint_comparison/replays-30fps/single_g2_upper_gate_val_00/2-worlds.mp4) | “The command specifies Gate 2 upper. DroneVLN crosses Gate 1 upper.” |
| An enticing near miss | [F08 Astra](../evidence/warehouse_photo_layout/videos-30fps/gate_1_upper_to_dinosaur/3-Astra.mp4) | “Astra clears the upper opening, then stops for contact or clearance before the final view is complete.” |
| Correct view, too fast | [P01 DroneVLN](../evidence/warehouse_prisms/videos-30fps/approach_dog/1-DroneVLN.mp4) | “The dog is visible. Peak speed in the final second reaches 0.25 m/s against a limit of 0.12 m/s.” |
| Successful two-part instruction | [O09 Astra](../evidence/ben_checkpoint_comparison/replays-30fps/composition_g1_upper_dino_test_00/3-Astra.mp4) | “One held-out combination. The gate is clear at 14.74 s and the requested view is achieved by 43.9 s.” |
| Both fail from the mat | [M04 worlds](../evidence/warehouse_blue_mat/videos-30fps/gate_1_lower/2-worlds.mp4) | “Neither completes the lower opening. Astra's plans are repeatedly blocked. DroneVLN reaches a clearance stop.” |
| What a model actually saw | [Original observation reel](../evidence/ben_checkpoint_comparison/paired.mp4) | “Captured observations held between decisions with the map added for viewers. Astra appears on the left in this older reel.” |
| Evolution of motion | [Calm-flight gate comparison](../evidence/calm_flights/gate-motion.mp4) | “Longer tracking and mild feedback drift reduced abrupt movement at the cost of a slower traverse.” |

For the main page use the narrated film and two or three case files. Link the rest. The evidence gallery should remain available even if the film host fails.

## Three demonstration sources for the training section

These paths are relative to the project root on the workstation. The files are in generated outputs. Do not publish a broken link to one of these paths. All three are 640 × 360 at 15 fps. Verify rights and pilot consent, then use approved excerpts. The 30 fps matched replays form a separate collection.

| Label | Local file | Length | Story |
|---|---|---:|---|
| Human pilot · Ben | `outputs/waypoint_validation/ben-reference-review/videos/18_gate_1_lower_forward_upper_reverse.mp4` | 29.3 s | Out through the lower opening and back through the upper opening of Gate 1. A human-operated simulator flight. |
| Synthetic controller · lower to dog | `outputs/synthetic/ben_continuous_256_v1/batch_000/episode_000001/review.mp4` | 40.6 s | Gate 1 lower followed by a dog view. Show how a passage transitions into a stop. |
| Synthetic controller · upper to dinosaur | `outputs/synthetic/ben_continuous_256_v1/batch_030/episode_000001/review.mp4` | 39.9 s | Gate 2 upper followed by the dinosaur. Show a different opening height and destination. |

These illustrate different tasks. Do not synchronize them as if they started from the same pose or use their clip lengths to estimate the controlled speed improvement. Use the matched 16-pair data in T09 for that claim. If a later edit uses a 30 fps timeline, note the 15 fps acquisition. The review files are not the original lossless training data.

## Still images and figure briefs

Every diagram should have a one-sentence takeaway, legible units, text alternatives and a link to its evidence. Use a consistent legend for DroneVLN and Astra and retain text labels alongside colors. No fabricated hardware photographs.

| Figure | Ready source or construction brief | Claim or suggested alternative text |
|---|---|---|
| 1 · Scene layers | Pair the [first-person tall gate](../evidence/warehouse_blue_mat/verification/first-person-gate_1_lower.jpg) with the [overhead course](../evidence/warehouse_blue_mat/verification/world-approach_dog.jpg). These stills are different task starts. Use corresponding frames from the same replay for a synchronized pair. | “The camera sees the warehouse. The overview removes the background so the two gates and landmarks remain visible.” |
| 2 · Maps and registration | [Original plan](../pvc_layout.svg), [photo placement](../evidence/warehouse_photo_layout/verification/placement-plan.png), [launch map](../evidence/warehouse_blue_mat/verification/launch-map.png). Draw the estimated and adopted locations separately. | “The photographed arrangement was moved inward to leave room within the simulated net. The blue-mat variant changes launch XY.” |
| 3 · Visual details | [Gate finish](../evidence/gate_shading/stacked_01_detail.png), [dog orientation](../evidence/dog_face_front.png), [dinosaur orientation](../evidence/dino_face_front.png) | “Openings depend on collision geometry. A landmark's semantic front depends on an annotated viewing direction.” |
| 4 · System architecture | Build from T02 and T06. Show the model and low-level paths on different time scales. | “The policy issues three waypoints. Controller feedback and firmware update between decisions.” |
| 5 · Frames and aperture | Draw a top view with world XY, body forward-left, camera axis, heading and portal normal. Add a side section of the deep frame. Use M11 graph values from T05. | “The drone crosses the center plane before its entire envelope clears the frame.” |
| 6 · Timing | Two axes for simulated time and wall time. Mark capture at 1.0 s, the pause, targets 1, 2 and 3 s after exposure and earliest next ordinary warehouse request 3.2 s later. | “During a request wall time advances while the simulated pose and controller state remain fixed.” |
| 7 · Training lineage | Show 1,000 controller flights feeding the parent, then 256 continuous flights for the second stage, with separate split counts. Draw a dotted arrow from pilot analysis to the generator. | “The pilot informed the generator. The training labels came from achieved synthetic motion.” |
| 8 · Flight behavior | [Expert control plot](../evidence/ben_flights/flight-controls.png) and the paired medians in T09. Use two separate axes for time and speed. | “Revised demonstrations cut median near-stationary transit time from 31.4 to 1.9 s across 16 matched starts.” |
| 9 · Historical diagnostic | [Initial-image sensitivity](../evidence/controller_robustness/starting-images.png), [per-family errors](../evidence/controller_robustness/position-by-family.png), [earlier paired outcomes](../evidence/controller_robustness/codex/paired-outcomes.png) | “Fixed expert-view agreement and full-flight completion tell different stories.” Label the older checkpoints. |
| 10 · Main result | Plot the T13 table as paired counts with visible denominators. Add one row per start to the gallery. No trend line across unrelated protocols. | “Astra completed more tasks in every final setup. Its largest matched launch change was from ten of eleven to five of eleven.” |
| 11 · Failure mechanism | Plot signed depth vs simulated time for both M11 traces using T13. Mark the center plane and indicate that full passage includes body clearance. | “All 16 proposals were accepted for each policy. Only Astra's body center reached the plane.” |
| 12 · Real setup | Still needed from the team. Use a labeled photograph of the actual transmitter, host, display, connections and other approved hardware. | Identify each physical component, describe its role and indicate which parts of the displayed scene are simulated. |

### Architecture drawing to give the illustrator

```text
                 mission text + metric graph
                              |
measured exposure pose + RGB  |
                    |         |
                    v         v
            DroneVLN OR Astra worker          wall-clock request
                         |
              three local waypoint rows
                         v
       transform, interpolate and check clearance
          | accepted                    | rejected
          v                             v
       new reference              prior plan or hold
                   \                 /
                    v               v
                 geometric control + RC mapping  <---- measured feedback
                                |                            ^
                      Betaflight SITL                        |
                                |                            |
                  motor response and PhysX ------------------+
                                |
                     achieved motion and camera
                         |                |
                 next observation    logs and scorer ---> viewer replay
```

Give the model a single arrow from onboard RGB and pose. Add the recorded trace to a separate analysis branch. The human operator, controller-based demonstration generator and trained policy supply different modes of operation. Do not put three pilots in series. Draw the ROS path separately if included.

## Inventory and playback rules

The [CSV](matched-runs.csv) is an editorial join of the four source tables. Each row has a short pair ID, experiment directory, original task key, source CSV, media directory and each policy's success, accepted proposals, request count, simulated duration and logged failure text. Paths start at the repository root. They are not public URLs. Use a CSV reader because quoted failure reasons can contain commas. For the original cohort, `_continuous` is retained in some score keys and omitted from the corresponding media directory name. Join on the supplied media path.

| Gallery | Matched starts | Individual feeds | Side by sides |
|---|---:|---:|---:|
| [O · Original](../evidence/ben_checkpoint_comparison/replays-30fps/README.md) | 9 | 36 | 27 |
| [P · New prisms](../evidence/warehouse_prisms/videos-30fps/README.md) | 11 | 44 | 33 |
| [F · Photo positions](../evidence/warehouse_photo_layout/videos-30fps/README.md) | 11 | 44 | 33 |
| [M · Mat starts](../evidence/warehouse_blue_mat/videos-30fps/README.md) | 11 | 44 | 33 |
| **Total** | **42** | **168** | **126** |

Each directory contains the seven files below. During planning, all 294 files were matched to the score rows and probed for a 30 fps average video rate. The collection has 640 × 396 singles and 1280 × 438 composites including labels. Probing metadata is distinct from viewing or decoding every frame.

| File under `media_dir` | Presentation role |
|---|---|
| `sources/DroneVLN-first-person.mp4` | Full onboard scene replay |
| `sources/DroneVLN-world.mp4` | Fixed diagonal overview with a soft grid, both gates, dog, dinosaur and aircraft |
| `sources/Astra-first-person.mp4` | Full onboard scene replay |
| `sources/Astra-world.mp4` | Matched world camera |
| `1-DroneVLN.mp4` | DroneVLN cockpit left and DroneVLN world right |
| `2-worlds.mp4` | DroneVLN world left and Astra world right |
| `3-Astra.mp4` | Astra cockpit left and Astra world right |

Each combination reuses the same source feeds. The shorter lane holds its labeled final pose. Replays interpolate the achieved 50 Hz trace using linear position interpolation and quaternion SLERP, displaying 30 fps at simulated speed. The [earlier camera reels](../evidence/ben_checkpoint_comparison/README.md) instead hold each actual inference frame until the next decision and add a map for viewers. The [40-start reel](../evidence/controller_robustness/matched-starts.mp4) belongs to the historical comparison. Do not carry labels, frame rates, playback speeds or lane order across formats without checking them.

### Free-camera tours

- Original Warehouse Night — [bare](../evidence/warehouse_flythroughs/warehouse-night-bare-360.mp4) and [placed](../evidence/warehouse_flythroughs/warehouse-night-placed-360.mp4).
- Warehouse Night 2 — [bare](../evidence/warehouse_flythroughs/warehouse-night-2-bare-360.mp4) and [photo layout](../evidence/warehouse_flythroughs/warehouse-night-2-placed-360.mp4).
- Each of these four tours is 15 seconds at 1920 × 1080 and 30 fps. Five seconds of travel down the aisle precede ten seconds of rotation. The same camera poses within a pair make a useful before-and-after cut.
- The [36-second aisle](../evidence/warehouse_flythroughs/aisle.mp4) and [30-second exterior cutaway](../evidence/warehouse_flythroughs/cutaway.mp4) offer longer establishing shots. The cutaway crops the original reconstruction for display. These paths were designed for viewing and carry no success or dynamics claim.

## Publishing and review

1. Keep the originals as masters. The repository's [LFS rules](../../../.gitattributes) apply to MP4, JPG, weights and selected evidence ZIPs. Check that the local asset is a playable file and the public destination serves video bytes. A link that only works inside a signed-in checkout is insufficient.
2. Publish an approved subset through a video host or reviewed static media output. Avoid copying all binaries to the Pages source tree. Give the remaining gallery entries direct links only when permission and visitor access are verified. Check attribution and licensing for the warehouse reconstruction, assets, pilot frames, code, dependencies and any music.
3. Add public manifest fields for pair ID, visible title, instruction, source revision, model IDs, condition, outcomes, reason, playback speed, left and right camera roles, duration, poster, caption and transcript URLs, public video URL, credit and rights status. Preserve the source CSV key. Use stable filenames for future revisions.
4. Prefer poster images and click-to-play, preload only what the reader requests, and include a text alternative to each comparison. Caption the narration and relevant nonverbal events. Label the end of shorter clips. Provide a keyboard-accessible player, a transcript, visible controls and a fallback link. Never rely only on red and green to encode pass and miss.
5. Inspect the first, decisive and last frames of every selected edit. Compare the labels against the source run and show true outcomes after early stops. Check browser playback and seeking on mobile and desktop, including an unauthenticated session. Retain original case files for audit.
