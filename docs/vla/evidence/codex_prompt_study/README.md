# Why Codex missed controller missions

GPT-6.2 Astra repeated this GPT-6.2 Sol study using the same starts, prompts and recorded camera frames. [Astra versus Sol results](astra/README.md)

The calibrated prompt completed **3/4 matched confirmation missions**, compared with **1/4** for a fresh run of the original prompt. Defining the observation viewpoint helped the most. A separate prompt that included earlier positions completed both standalone gate starts. Across the study, 18 complete Isaac flights, 120 predictions on matched recorded frames and eight targeted gate predictions were scored.

| Confirmation mission, seed 79 | Original | Explicit settling | Calibrated viewpoints |
| --- | --- | --- | --- |
| Approach the dog | Reached view, then clearance/contact stop | Held too far away | Pass |
| Observe the dog from above | Reached view, then left it | Missed required view | Pass |
| Fly through gate 1 lower | Crossed again | Pass | Crossed again |
| Turn and find the dog | Pass | Pass | Pass |
| **Missions complete** | **1/4** | **2/4** | **3/4** |

On the two development starts (seed 43), settling scored 0/2 and calibration scored 2/2. The confirmation dog approach was the only contact or clearance stop in the 12 matched flights. The baseline executor rejected 41 of its 45 plans as obstructed. Each revised prompt had all 71 plans accepted across its four confirmation flights. Acceptance alone did not guarantee completion. [All 18 scored flights](flights.csv)

## Diagnosis from the original benchmark

The original Codex policy completed 2 of 40 Isaac flights. Both successes were turns to find the dog. It completed 0/18 object approaches and viewpoints, 2/10 search, orbit and viewpoint-change flights, and 0/12 gate or gate-sequence flights. The original controller passed all 40 and a stationary control failed all 40. [Original task-by-task scores and videos](../controller_robustness/matched-models.md)

- **It often kept moving after arriving.** Codex reached the final observation condition and subsequently lost it on 13 flights. It reached the correct viewpoint on both dog and both dinosaur approaches before all four ended in contact or a clearance stop. On 400 held-out frames, the median 1.5-second translation was 40.0 cm for Codex and 3.7 cm for the expert. On 124 of the 168 frames where the expert moved at most 2 cm, Codex requested more than 15 cm. The old prompt explicitly mentions 15 cm per half-second. Its wording gives the model a salient step size and leaves the desired camera-to-landmark distance implicit. The counts establish excessive movement. They do not isolate the effect of that one phrase.
- **It often lost its place in the instruction.** Codex cleared the requested first gate on all eight immediate-passage starts. Both standalone flights crossed again, as did all four ordered two-gate flights after clearing the first opening. The earlier prompt told Codex to hold after passage even when another clause followed. Each call sees one image, the current vehicle pose, instruction and static map. It receives no previous frames, crossing history, active clause or executor rejection reason. A single pose on the exit side can also be a starting pose for a different flight.
- **Some view requirements are underspecified.** The scorer checks achieved position, visibility, dwell and, for some tasks, viewing direction or elevation. “Approach the dog and observe it” gives no distance. The prompt includes world pose and map geometry but omits camera pitch and the authored pose tolerances. The model can see the rendered effect of the camera pitch.
- **Timing and tracking provide context.** The simulator paused during model calls, so the historical median 8.23-second inference wait consumed no simulated mission time. The executor accepted 1,282/1,558 plans. Median per-flight RMS tracking error was 2.15 cm, and 15 flights ended on contact or clearance. Obstructed plans and imperfect tracking still affected individual runs. The recorded camera-frame overshoot occurred before any controller executed a command.

## What changed

All three arms used signed-in Codex `gpt-6.2-sol`, a fresh session per exposure, identical observation fields and the same three cumulative body-relative waypoint rows. The physics, 12 mm hover-drift setting, controller, waypoint scaling, executor and scoring predicates were shared across flight arms.

| Prompt | Additional guidance |
| --- | --- |
| `baseline` | The original prompt, including the translation and yaw limits and gate-exit clearance. |
| `settle` | Make progress, stop when the whole landmark is framed, output three zero offsets for a settled view, rotate in place on a search, and continue to the next clause in a sequence. |
| `calibrated` | Keep the settling guidance and specify typical toy viewing ranges, level-view height and overhead-view angle. Use the current map and pose to correct the remaining range and height. |

On the first development dog approach, `settle` commanded an endpoint 31 cm backward and 25 cm down, then commanded zero motion on seven consecutive observations. It moved from approximately 1.36 m to 1.68 m horizontal range. The whole toy could be framed at that distance, but the scored mission required an approach. This motivated the metric wording. I measured the last actual body poses of 40 **training** episodes per relevant family. The medians were 1.10 m horizontal range for the dog, 1.00 m for the dinosaur and 0.65 m world height for level views. The overhead dog demonstrations used 1.10 m range and 35° elevation from the toy center. These are conventions of this synthetic course. The model received them as text. It received no test endpoints, future actions, or scorer signal at inference. [Prompt implementation](../../../../drone_vla/waypoint_policy.py)

## Can Codex tell it already cleared a gate?

I replayed four saved images from the two original standalone gate flights. For each seed I used one entry-side image and the first image taken after a verified full exit. Each image received two fresh predictions. Both used the calibrated prompt. The second also received earlier observed XYZ positions in chronological order and an instruction to use them to judge crossing progress. The scorer selected the frames for the experiment. The model received neither the crossing label nor a success signal.

| Projected endpoint motion along the entry-to-exit direction | Seed 43, entering | Seed 79, entering | Seed 43, after exit | Seed 79, after exit |
| --- | ---: | ---: | ---: | ---: |
| Calibrated, current frame only | +45.0 cm | +44.2 cm | −45.0 cm | −45.0 cm |
| Calibrated, earlier positions and progress instruction | +45.0 cm | +45.0 cm | +3.9 cm | 0.0 cm |

The current-frame prompt called for reversing toward the gate after both exits. The history prompt retained forward motion on approach and avoided reversal after exit on these four frames. This compares the combined history and progress wording. Their separate contributions are unmeasured. The live `gate-history` option supplies up to 12 earlier measured positions, evenly spaced across the available observations, and clears history at episode boundaries or a backward jump in observation time. [Probe inputs and outputs by seed](gate-history.csv) · [Reproduction script](gate_history.py)

In full closed-loop standalone gate flights, the history prompt passed **2/2**. Seed 43 fully cleared the opening at 10.22 simulated seconds, seed 79 at 9.96 seconds. Both held through the end of the 87- and 90-second missions. All 55 plans were accepted, and peak speed over the terminal second was 0.56 and 0.66 cm/s respectively. Both original archived flights had reversed through the opening. The fresh stopping-only prompt also passed the seed-79 gate. These two history runs support a standalone passage experiment; they leave ordered two-gate and gate-to-landmark missions open. [Complete flight outcomes](flights.csv)

## Recorded-frame results

| Same 40 frames, 1.5-second horizon | Mean position error | Expert moved ≤2 cm (20 frames) | Expert moved >10 cm (14 frames) | Mean yaw error |
| --- | ---: | ---: | ---: | ---: |
| Original prompt | 31.78 cm | 27.24 cm | 35.63 cm | 9.91° |
| Explicit settling | 28.85 cm | 24.00 cm | 34.91 cm | 9.01° |
| Calibrated viewpoints | 26.98 cm | 18.00 cm | 34.74 cm | 9.38° |
| Predict zero motion | 8.97 cm | 0.21 cm | 23.57 cm | 3.43° |

The calibrated prompt reduced mean position error by 4.79 cm (15%) relative to the fresh baseline. Most of the improvement came on near-stationary frames. Error during meaningful translation fell by only 0.88 cm. The calibrated model was closer to the expert than holding position on 4/40 frames. Of 20 near-stationary exposures, it still commanded more than 15 cm of translation on 11, down from 15 with the original prompt. The per-family mean got worse for side observation and leave-and-return by roughly 14 cm and 11 cm respectively, with just two frames per family. [Per-frame errors](frame-errors.csv) · [Summary and train-only calibration](summary.json)

## How the comparisons were run

- **Closed-loop development.** Two seed-43 starts, plain dog approach and overhead dog view, exercised each revised prompt. The original 40-flight archive supplied historical context.
- **Matched confirmation.** A different recorded episode with seed 79 for each of four tasks was flown with all three prompts, including a fresh baseline. The single gate probes reversal and the dog search serves as a positive control. Within each task the start, instruction, camera pitch, simulated time budget and scorer match exactly. Mission success requires the full ordered task including final hold and clearance. Reaching a waypoint or successfully disarming alone earns no mission pass.
- **Recorded-frame replay.** Each prompt saw the same 40 saved images, two per family across all 20 families. We excluded every episode in the 40-flight closed-loop suite, chose the lexicographically first remaining episode per family, and took its earliest and latest available benchmark frames. Each family contributes one episode, and the two frames are correlated. The endpoint metric is Euclidean position error at 1.5 seconds against the controller's measured future pose. Yaw error is the absolute wrapped angular error. A zero-displacement control measures the effect of the many near-stationary expert frames. Matching the expert on a single frame and completing a closed-loop flight answer different questions.

Wall-clock runs used Codex CLI 0.173.0-alpha.4.1. A launcher initially missed the CLI path, one offline request timed out, and host memory pressure interrupted four simulator attempts. The frame replay resumed only missing predictions. The four interrupted attempts were retained under the local study output and restarted from their original poses with at most two simultaneous simulators. The final flight scores use complete runs.

The four confirmation families were chosen after inspecting historical outcomes. Seed 79 provides a repeat on slightly different starts on the same map. The sample does not estimate an overall lift across all 20 missions or generalization to another scene. Each prompt ran once per confirmation start and model responses may vary on repeat.

## Which changes to carry forward

1. **Use calibrated language for these simulated toy views.** On the seed-79 approach, the original prompt ended 0.82 m from the dog after reaching the correct view and losing it. The stopping-only prompt held at 1.52 m. The calibrated flight ended at 1.13 m and 0.66 m world height. In the overhead task, the calibrated flight ended at 1.11 m range and 34.2° elevation. If the intended viewing range varies by task or scene, provide the requested distance and elevation in the instruction or task specification.
2. **Use observed progress for standalone gate experiments.** Keep the gate-history option available separately. A useful next test for ordered instructions is to expose the active clause and measured crossing events alongside the current frame. Compare a text reminder alone, history alone and both together on held-out gate-to-gate and gate-to-landmark starts. Include entry-side and already-cleared starts so continuously holding cannot pass.
3. **Target motion magnitude separately.** Even the calibrated prompt requested a median 33.5 cm over 1.5 seconds on the replay where the expert median was 2.3 cm. Compare a few training-only examples of moving, decelerating and holding, and optionally expose capture-time velocity. Report the moving subset and full-flight completion together so a model cannot look good just by predicting smaller offsets.
4. **Keep the existing default for broad benchmarks.** These are experiments on one course. A broader default change would need matched flights across the original 20 families, additional starting distances and orientations, and repeated calls on selected starts to measure model variability.

## Reproduce

Run from the repository root in the configured Isaac workspace with the original controller release, source campaign, saved 400-frame Codex evaluation and installed Codex CLI signed in. Use new output directories for a fresh experiment. The flight runner verifies completed reports before reusing them. The replay runner resumes at missing image/prompt pairs. The default flight lock serializes GPU use. Select the same model for the flights, replays, gate probes and scoring. Use a separate study directory for each model.

```bash
export VLA_CODEX_MODEL=gpt-6.2-sol  # Change to gpt-6.2-astra to repeat with Astra.
study=outputs/waypoint_validation/codex-prompt-study-repeat-$VLA_CODEX_MODEL
tools=docs/vla/evidence/codex_prompt_study

for style in settle calibrated; do
  bash "$tools/run.sh" "$study/development-$style" "$style" 0 approach_dog observe_above
done
for style in baseline settle calibrated; do
  bash "$tools/run.sh" "$study/confirmation-$style" "$style" 1 approach_dog observe_above gate_pass find_dog
done
scripts/run_vla_cpu.sh "$tools/replay.py" "$study/replay" baseline settle calibrated --model "$VLA_CODEX_MODEL"
scripts/run_vla_cpu.sh "$tools/gate_history.py" "$study/gate-history" --model "$VLA_CODEX_MODEL"
for shard in 0 1; do
  bash "$tools/run.sh" "$study/history-$shard" gate-history "$shard" gate_pass
done
scripts/run_vla_cpu.sh "$tools/analyze.py" "$study" "$study/results" --model "$VLA_CODEX_MODEL"
```

Flight `requests/` contains the exact image, pose, reply and worker log for each inference. `decisions.json` records which plans the executor accepted and `trace.json` contains the achieved flight. The benchmark's `progress.json` records the full mission score. The analysis checks that every expected task and prompt finished before writing its combined flight table.
