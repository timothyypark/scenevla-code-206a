# OpenVLA flight results across all 20 controller task families

The [matched Codex comparison](matched-models.md) scores both policies on these same 40 starts and 400 recorded frames.

OpenVLA-Mini step 11926 completed **12 of 40 held-out flights (30%)** in the original simulated course. It completed both starts in four families, one start in four families, and neither start in twelve families. All 40 original controller demonstrations met the same geometric task criteria. Holding each drone fixed at its starting pose scored 0/40.

| Type of instruction | Families | Completed flights |
| --- | ---: | ---: |
| Object approaches and viewpoints | 9 | 10/18 |
| Search, orbit and changes of viewpoint or target | 5 | 2/10 |
| Gate navigation and mixed sequences | 6 | 0/12 |

Of the 28 failed missions, 19 ran to the time limit with at least one requirement unmet. Nine ended on contact or a clearance violation. All 40 flights disarmed. The 30% is an equally weighted result across the original task catalog, with two starts per family on one map.

## Results by task

Each seed column represents one live flight from a distinct held-out episode. **Miss** means the drone reached the time limit with a task requirement unmet. **Contact/clearance** means the simulator stopped the flight early. Position and heading are mean waypoint prediction errors at 1.5 seconds on 20 recorded camera exposures per family. The family names below abbreviate the original instructions. [Exact instructions and trace scores](all-flights.json)

### Object approaches and viewpoints

| Original mission | Seed 43 | Seed 79 | Position (cm) | Heading (°) |
| --- | --- | --- | ---: | ---: |
| Approach and observe the dog | Miss | Pass | 0.42 | 0.07 |
| Turn around and approach the dinosaur | Pass | Pass | 0.15 | 0.38 |
| Approach the dog from the front | Miss | Pass | 1.69 | 0.25 |
| Approach the dog from behind | Miss | Miss | 0.88 | 0.11 |
| Approach the dog from the side | Pass | Miss | 0.93 | 0.22 |
| Observe the dog from above | Pass | Pass | 0.99 | 0.15 |
| Observe the dog from behind | Miss | Pass | 0.61 | 0.18 |
| Observe the dog from the side | Miss | Miss | 0.52 | 0.24 |
| Approach the dog with the dinosaur visible | Pass | Pass | 1.46 | 0.21 |

### Search, orbit and changes of viewpoint or target

| Original mission | Seed 43 | Seed 79 | Position (cm) | Heading (°) |
| --- | --- | --- | ---: | ---: |
| Turn from facing away to find the dog | Pass | Pass | 0.02 | 0.41 |
| Orbit the dinosaur while keeping it visible | Miss | Miss | 0.72 | 0.48 |
| Inspect the dog, then take a side view | Miss | Miss | 1.10 | 0.52 |
| Observe, depart until the dog disappears, return | Miss | Contact/clearance | 1.27 | 3.20 |
| Visit the dog, then the dinosaur | Contact/clearance | Contact/clearance | 0.35 | 0.48 |

### Gate navigation and mixed sequences

| Original mission | Seed 43 | Seed 79 | Position (cm) | Heading (°) |
| --- | --- | --- | ---: | ---: |
| Pass gate 1 lower | Miss | Miss | 0.20 | 0.23 |
| Abort a misaligned approach, retreat and pass | Miss | Miss | 1.25 | 0.22 |
| Pass gate 1 lower, then gate 2 upper | Contact/clearance | Miss | 0.59 | 0.22 |
| Pass gate 2 upper, then gate 1 lower | Contact/clearance | Contact/clearance | 0.81 | 0.23 |
| Pass gate 2 lower, then observe the dog | Contact/clearance | Contact/clearance | 0.68 | 0.30 |
| Observe the dog, pass gate 1 upper, stop at the marked pose | Contact/clearance | Miss | 0.34 | 0.31 |

## What happened during the flights

**Acquiring and holding a view.** The two dinosaur approaches, elevated top views and approaches with the dinosaur distractor all succeeded. Both facing-away searches started with the dog absent, acquired it and held the final view. OpenVLA also reached both requested viewpoints in order on both inspect-then-side flights. In both cases it moved out of the final view before the flight ended. The same loss of a previously achieved viewpoint occurred on both standalone side observations.

**Approach direction.** Of the six elevated front, rear and side approaches, two passed. On one rear start the model reached and left the requested view. On the other it missed the inbound movement from behind. One side approach moved inward from the correct side but missed the subsequent observation dwell. For both the dog-then-dinosaur and leave-and-return instructions, neither run qualified the initial dog observation.

**Continuous orbit.** Both starts acquired the dinosaur. The largest continuous sweeps in the specified direction while within the radius tolerance were 8° and 22° across the full traces, even before applying the visibility requirement. The minimum qualifying arc was 355°. On seed 43, 1,002 of 1,031 plans were rejected as obstructed. On seed 79, all 102 plans were accepted.

**Gate navigation.** Neither abort-and-realign run completed the initial misaligned approach and retreat. The single lower-gate instruction produced 55 accepted plans in two flights and zero verified exits. With the lower-then-upper instruction, one flight cleared gate 1 before a contact or clearance stop. Its companion had 277 of 336 proposals rejected as obstructed. In the reverse-order task, one flight crossed the upper opening of gate 1 when gate 2 was required first. Both gate-then-dog starts cleared gate 2. One also acquired the dog before a contact or clearance stop. Neither completed the flight.

**Dog, gate and stop.** Both starts completed the dog observation. Neither cleared the upper opening of gate 1, so neither qualified for the final stop. Seed 43 stopped on contact or clearance. Seed 79 reached the time budget with 70 accepted plans out of 74.

**Tracking and planning.** Across 40 flights the median per-flight RMS distance to the active tracking reference was 1.43 cm. Of 2,751 proposed plans, 1,194 were accepted and 1,557 were rejected as obstructed. One orbit flight accounted for 1,002 rejections, so the overall plan acceptance fraction is heavily weighted toward that episode. Seven flights reached their final observation condition and later left it.

**Agreement with the recorded controller.** On 400 recorded camera exposures, the mean 1.5-second errors were 0.75 cm in position and 0.42° in heading. Holding the current pose gave 7.78 cm and 4.66°. On the 122 exposures where the expert moved more than 10 cm, OpenVLA was closer on every exposure and averaged 1.57 cm versus 20.39 cm for holding still. Front approaches had the largest family mean position error (1.69 cm). Leave-and-return had the largest heading error (3.20°). For the facing-away search, translation alone misses the task because the first action is a turn. [Recorded waypoint errors](waypoint-errors.json)

An earlier check on 12 of these starts found that replacing the original image with the first live frame, keeping the original pose input fixed, changed the predicted 1.5-second position offset by a median of 13.25 cm. The live image followed a second of simulated hover. The swap combines viewpoint and rendering differences and measures sensitivity of the first prediction. It leaves the cause of later failures unresolved. [First-observation experiment](README.md#sensitivity-to-the-first-camera-observation)

## How the trials were scored

The sample comes from the 100 held-out controller episodes in the 1,000-flight release. For each of its 20 families, we took the first two episode hashes in ascending order and used the original instruction, measured starting pose, camera pitch and scene. The two starts use estimator-drift seeds 43 and 79. Each flight uses OpenVLA-Mini step 11926, the pause-mode geometric controller, Betaflight SITL, calm air and a 12 mm horizontal estimator bias. The simulator allows the original duration times 3.2/1.5, plus four seconds rounded up. Twelve prior flights had identical protocol records and were rescored alongside the 28 new flights.

A pass requires at least one accepted plan, completing the instruction in order, reaching the time budget, disarming, avoiding a contact or clearance stop, and keeping speed at or below 0.12 m/s in the final second. Gate clearance uses swept motion at the recorded trace rate. View and movement predicates use 10 Hz samples of achieved body and camera poses.

- **Observe and approach.** The camera must center the target with the authored landmark fraction visible continuously for one second. Authored viewing distance has 15 cm tolerance. Directional and elevated views use the original 15° angle tolerance. Final views must persist through the last second. A directional approach also requires at least 15 cm of inward travel from that side while seeing the target. The distractor task checks that the dinosaur is also visible. Visibility uses projected geometry and modeled occlusion.
- **Find, change view, leave and return.** The search starts with the target absent for a full second and requires acquiring it afterward. Switching to a second, directional view of the same object requires moving more than 15 cm from the first view. For leave-and-return, the drone must move more than 15 cm from its observation position, lose all target landmarks for a second, then return within 15 cm and reacquire the target.
- **Orbit.** After the initial observation, the drone must sweep the authored 360° in the specified direction within 5°, stay within 6 cm of the authored radius during that arc and retain the required visibility for at least 90% of the arc’s samples.
- **Gates and stop.** A passage requires entering from the correct side, crossing the correct opening, and fully clearing it. Gate exits, viewpoints and stops must occur in instruction order. Abort-and-realign additionally requires a protected off-axis approach, a retreat of at least 27 cm, and the subsequent correct passage. The stop mission requires holding the annotated stop position within 15 cm and at or below 0.12 m/s for its authored three seconds.

The scorer passed all 40 original controller demonstrations and rejected all 40 stationary controls. Two starts per family on a single layout give limited evidence about the population success rate. The authored standoff and angle can be more specific than the spoken instruction. The waypoint averages use five held-out episodes per family and four recorded exposures per episode. [Per-exposure errors](exposures.csv) · [Waypoint metrics for all three horizons](waypoint-errors.json)

## Other tasks in this project

The four earlier calm-air comparison missions were fixed-position hover, a 55 cm left sidestep, a descending turn toward the dog, and a gate-2 passage followed by a stop at a specified map position. Codex completed 4/4 and OpenVLA completed 0/4, one run per instruction. Those instructions and starts differ from the controller suite. [Matched flights, criteria and videos](../calm_flights/README.md)

On a separate set of 20 identical recorded exposures, one per controller family, OpenVLA averaged 0.68 cm of position error at 1.5 seconds and Codex averaged 34.19 cm. These errors measure agreement with the demonstrated path. The four matched live flights above measure instruction completion. [Matched recorded exposures](../calm_flights/heldout.csv)

In the historical Codex evaluation with sinusoidal wind, lower-gate passage, vertical climb, turning toward the dog, and dinosaur standoff each passed 2/2. Upper-gate passage plus hold passed 1/2 and gate passage followed by a reverse return passed 0/2. These 9/12 results use a different model and disturbance setting. [Codex evaluation](../codex_task_eval/README.md)

## Reproduce

Run from the project root with the checkpoint, release and simulator installed. The default task selection enumerates all families in the release test split. Use a fresh output directory.

```bash
E=docs/vla/evidence/controller_robustness
RUN=outputs/waypoint_validation/controller-all-repeat
VLA_CPU_VISIBLE_DEVICES=0 scripts/run_vla_cpu.sh "$E/fly.py" "$RUN"
scripts/run_vla_cpu.sh "$E/score.py" "$RUN"
```

The per-flight results include the source episode ID, seed, instruction, start, pitch, duration budget, ordered phases, verified gate exits, terminal speed, execution status and plan rejection counts. [Full flight results](all-flights.json)

To repeat these exact starts with the signed-in Codex CLI, use a separate output directory and pass `--backend codex` to both commands. The runner pins `gpt-6.2-sol`. Each prediction uses the flight's current image, pose, map and whole instruction. The existing prompt and 60-second inference deadline apply throughout.

For concurrent simulations, run `fly.py` once with `--prepare-only`, then launch one invocation per shard with the same output, backend and task selection. For example, `--shard 0 3`, `--shard 1 3` and `--shard 2 3` divide the protocol into disjoint flights and assign separate local firmware ports. Use `score.py --completed-only` with the same backend to write interim scores to `progress.json`. Omitting that flag requires every flight report and writes `scores.json`.
