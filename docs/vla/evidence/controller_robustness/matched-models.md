# Codex and OpenVLA-Mini on the original controller missions

**Codex completed 2/40 matched flights (5%) and OpenVLA-Mini completed 12/40 (30%).** Both Codex successes were the facing-away dog search, which OpenVLA also completed twice. OpenVLA passed ten additional starts. Both missed the other 28. This is a 25 percentage point gap across an equally weighted catalog of 20 families on one simulated course.

| Instruction type | Starts | Codex | OpenVLA |
| --- | ---: | ---: | ---: |
| Object approaches and viewpoints | 18 | 0/18 | 10/18 |
| Search, orbit and changes of viewpoint or target | 10 | 2/10 | 2/10 |
| Gate navigation and mixed sequences | 12 | 0/12 | 0/12 |

The same scorer passed all 40 original controller demonstrations and rejected all 40 stationary controls. An earlier four-instruction comparison on hover, sidestep, descending turn, and gate-then-stop gave Codex 4/4 and OpenVLA 0/4. The change in relative performance across these suites shows why both the instruction mix and the scoring window matter. [Four matched missions and video](../calm_flights/README.md)

![Paired Codex and OpenVLA outcomes by family and start seed](codex/paired-outcomes.png)

### Watch the matched flights

Each of the 40 chapters pairs Codex and OpenVLA on one mission and start seed. The replay uses all 4,309 saved inference images. The map overlays the achieved path, heading and altitude at the time printed beside each camera. Both maps use the same scale, with world +Y up. The upper and lower openings of a stacked gate coincide in this top-down view. [Watch the chaptered MP4](matched-starts.mp4)

The models requested observations at different times. Each camera holds its last image until its next request, including after that flight ends. The shared simulation clock advances at roughly 8× speed, with at least one video frame per observation. The overlays are added during video encoding.

To rebuild the replay and the 40 individual clips from the saved benchmark, run this from the repository root with FFmpeg installed. Supply a fresh output directory.

```bash
scripts/run_vla_cpu.sh docs/vla/evidence/controller_robustness/map_videos.py \
  outputs/waypoint_validation/matched-map-replay
```

## Results by task

The first four result columns score live flights. **Miss** means time expired with a requirement unmet. **Contact** includes clearance stops. The final two columns give mean 1.5-second position error in centimeters on 20 recorded frames per family. [Codex flight scores](codex/flights.json) · [OpenVLA flight scores](all-flights.json)

| Original mission | Codex 43 | OpenVLA 43 | Codex 79 | OpenVLA 79 | Codex (cm) | OpenVLA (cm) |
| --- | --- | --- | --- | --- | ---: | ---: |
| Approach the dog | Contact | Miss | Contact | Pass | 27.01 | 0.42 |
| Approach the dinosaur | Contact | Pass | Contact | Pass | 14.91 | 0.15 |
| Approach from the front | Miss | Miss | Miss | Pass | 37.27 | 1.69 |
| Approach from behind | Contact | Miss | Miss | Miss | 29.80 | 0.88 |
| Approach from the side | Miss | Pass | Miss | Miss | 30.56 | 0.93 |
| Observe from above | Miss | Pass | Miss | Pass | 37.31 | 0.99 |
| Observe from behind | Miss | Miss | Miss | Pass | 22.67 | 0.61 |
| Observe from the side | Contact | Miss | Contact | Miss | 34.04 | 0.52 |
| Observe with a distractor | Miss | Pass | Miss | Pass | 37.87 | 1.46 |
| Turn and find the dog | Pass | Pass | Pass | Pass | 0.00 | 0.02 |
| Orbit the dinosaur | Miss | Miss | Miss | Miss | 38.95 | 0.72 |
| Inspect, then take a side view | Contact | Miss | Contact | Miss | 35.85 | 1.10 |
| Leave and return to the dog | Contact | Miss | Contact | Contact | 7.45 | 1.27 |
| Visit the dog, then the dinosaur | Contact | Contact | Contact | Contact | 28.80 | 0.35 |
| Pass gate 1 lower | Miss | Miss | Miss | Miss | 37.95 | 0.20 |
| Abort, realign and pass | Miss | Miss | Miss | Miss | 39.08 | 1.25 |
| Gate 1 lower, then gate 2 upper | Miss | Contact | Miss | Miss | 34.60 | 0.59 |
| Gate 2 upper, then gate 1 lower | Miss | Contact | Contact | Contact | 39.84 | 0.81 |
| Gate 2 lower, then the dog | Miss | Contact | Miss | Contact | 40.14 | 0.68 |
| Dog, gate 1 upper, then stop | Contact | Contact | Miss | Miss | 32.89 | 0.34 |

## Which parts of the missions worked

**Crossing a gate and choosing the next action.** On the eight starts that called for an immediate gate passage, Codex fully cleared the first requested opening in all eight. OpenVLA cleared it on three. On the two standalone lower-gate instructions, both models had all 55 proposed plans accepted across the pair. Codex crossed the gate, then made an extra crossing and finished above the stop-speed limit. OpenVLA never fully cleared it. In all four ordered two-gate trials, Codex cleared the first gate, then reversed through the same opening while the next required opening was on the other gate. Neither model completed a gate-containing mission.

**Reaching and holding a view.** Codex reached the plain dog and dinosaur viewpoints on all four approach starts, then lost the view before a contact or clearance stop. OpenVLA passed three of those four starts. Across the full suite, 13 Codex flights and seven OpenVLA flights reached their final observation condition and later left it. Each model completed at least one scored phase on 27/40 starts. Across 72 ordered phases in the original controller traces, Codex completed 32 and OpenVLA 35. Each phase is counted once per flight, and a completed phase remains credited after a later failure.

**Orbit and changes of target.** Neither model completed the dinosaur orbit. Its closest approaches to the orbit center were 1.17 m and 1.35 m, outside the specified 0.95 ± 0.06 m radius throughout both Codex flights. Even with the radius and visibility constraints removed, its longest sweeps in the specified direction were 59° and 45° against a 355° minimum. OpenVLA acquired the initial view twice and swept 8° and 22° while within radius tolerance. On dog-then-dinosaur, Codex reached the dog twice and reached both targets in order once before contact. OpenVLA missed the first dog dwell on both starts. On inspect-then-side, OpenVLA reached both views in order twice and subsequently lost the final view. Codex reached the first view on one start and the second on neither.

**Execution and latency.** Codex ended 15 flights on contact or a clearance violation, compared with nine for OpenVLA. Every flight disarmed. The executor accepted 1,282 of 1,558 Codex plans (82%) and 1,194 of 2,751 OpenVLA plans (43%). All rejected references were marked obstructed. A rejection can trigger another prediction after 0.2 simulated seconds, so a single repeatedly rejected flight can dominate these fractions. One OpenVLA orbit accounted for 1,002 rejections. The per-flight median RMS distance to the active reference was 2.15 cm for Codex and 1.43 cm for OpenVLA.

On this host, median request-to-reply time was 8.23 s for subscription Codex and 0.20 s for local GPU OpenVLA. The 90th percentiles were 10.28 s and 0.22 s. The pause kept those wall-clock waits outside simulated flight time. Codex episodes shared the host across up to three parallel simulators, while the earlier OpenVLA flights ran sequentially. These measurements include the worker and CLI overhead. One Isaac launch failed during PyTorch initialization before its first observation. We retained its log and retried the same start. All 40 scored Codex flights produced model replies and a flight trace. [Per-flight request and timing counts](codex/request-timing.csv)

## Waypoint accuracy on 400 matched camera frames

Both models returned predictions for every frame. The 400 image files and their pose and instruction records matched byte for byte or field for field. Each of the 20 families contributed four frames from each of five held-out episodes. The table gives mean errors against the controller's achieved future pose. [Codex per-frame results](codex/exposures.csv) · [OpenVLA per-frame results](exposures.csv)

| Horizon | Codex position | OpenVLA position | Hold position | Codex heading | OpenVLA heading | Hold heading |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 s | 10.48 cm | 0.27 cm | 2.63 cm | 3.78° | 0.14° | 1.56° |
| 1.0 s | 20.97 cm | 0.52 cm | 5.23 cm | 7.33° | 0.29° | 3.12° |
| 1.5 s | 30.35 cm | 0.75 cm | 7.78 cm | 10.72° | 0.42° | 4.66° |

At 1.5 seconds, OpenVLA was closer in position on 370/400 frames and closer in heading on 303/400. For the 122 examples where the expert moved more than 10 cm, OpenVLA was closer in position on all 122. Mean errors on those moving examples were 1.57 cm for OpenVLA, 32.55 cm for Codex and 20.39 cm for holding still. Codex beat the stationary position baseline on 27 of the 400 frames, all in that moving subset.

OpenVLA had the lower mean position error in 19 of the 20 families. The remaining family was the facing-away dog search, which the expert performs by rotating in place. Codex matched its zero translation on all 20 sampled frames. Mean heading error there was 10.78° for Codex and 0.41° for OpenVLA. [Codex family, motion and horizon breakdown](codex/waypoint-errors.json) · [OpenVLA breakdown](waypoint-errors.json)

## How to read the comparison

Each seed column refers to a distinct held-out demonstration and starting pose. Both policies used that episode's instruction, starting XYZ and heading, native camera pitch, the same scene map, fresh Isaac camera images, Betaflight SITL and the embedded geometric controller. The runs used calm air and a 12 mm horizontal estimator-bias amplitude. Isaac paused for each prediction. Both policies used the same 60-second response deadline and the same simulated flight budget. A 1.5-second prediction was tracked over three simulated seconds. The test contains two starts per family on one known course.

The Codex CLI ran `gpt-6.2-sol` through the signed-in subscription with an independent session for each observation. OpenVLA used the local scene-finetuned checkpoint at step 11926. Each received the whole instruction on every call, without the expert's next waypoint or current mission phase. Codex used the same waypoint prompt as in the previous four-mission comparison. The [scoring rules](all-tasks.md#how-the-trials-were-scored) include authored viewing angles and distances, ordered passages, visibility, contact, terminal speed, and disarm. Some authored distances are more specific than the language instruction. Both the original demonstration and a stationary control were scored on every start.

The recorded-frame benchmark sampled four time-stratified frames per held-out episode and five episodes per family. Its means measure agreement with the controller's achieved future pose in the original demonstration. Each closed-loop flight instead generates new observations as the policy flies. The two tests use different input distributions and answer different questions.

## Reproduce

Run from the repository root with the original release, local Isaac/Betaflight environment, and signed-in Codex CLI. These commands use fresh directories. Both models' closed-loop runs must be scored from the same protocol.

```bash
E=docs/vla/evidence/controller_robustness
LIVE=outputs/waypoint_validation/codex-live-repeat
FRAMES=outputs/waypoint_validation/codex-frames-repeat
VLA_CPU_VISIBLE_DEVICES=0 scripts/run_vla_cpu.sh "$E/fly.py" "$LIVE" --backend codex
scripts/run_vla_cpu.sh "$E/score.py" "$LIVE" --backend codex
scripts/run_vla_cpu.sh "$E/compare.py" "$LIVE/scores.json" "$E/all-flights.json" "$LIVE/paired-outcomes.png"
scripts/run_vla_inference.sh offline --backend codex --model gpt-6.2-sol --count 100 --frames-per-flight 4 --seed 73 --timeout 60 --output "$FRAMES"
scripts/run_vla_cpu.sh "$E/summarize.py" "$FRAMES/offline.json" outputs/waypoint_validation/controller-robustness-hold/offline.json "$FRAMES/summary"
```

The [OpenVLA protocol and shard options](all-tasks.md#reproduce) describe how to run the flights concurrently. The [recorded benchmark instructions](README.md#reproduce) recreate the stationary control and local model runs.
