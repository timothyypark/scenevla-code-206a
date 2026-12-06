# Codex waypoint evaluation

## Flight results

[Watch all 12 flights in the 73-second chaptered replay](videos/all-tasks.mp4). Each task shows wind seeds 43 and 79 side by side. Isaac reconstructed the onboard view from the original 50 Hz pose traces, using the evaluated scene and camera optics. Playback runs at 25 fps in simulation time, omitting inference waits. The overhead trace, altitude, speed and task-specific measurements come from the executed flight.

Codex completed 9 of the 10 original single-goal trials. The upper-gate failure crossed the correct plane but reached a maximum of 47.2 cm beyond it. Full exit required 63.8 cm. Eight of its nine requests produced accepted plans. The controller then followed a reference back toward the opening. Both runs that faced the dog finished within 2.3° of the dog bearing. Both dinosaur approaches held the commanded 1 m standoff within 4 mm throughout the final half second.

| Instruction | Seed 43 | Seed 79 |
| --- | --- | --- |
| [Fly through the lower gate](videos/lower_gate.mp4) | Pass | Pass |
| [Climb to the upper gate, pass and hold beyond it](videos/upper_gate.mp4) | Pass | Incomplete exit |
| [Climb to 1.05 m and hold](videos/climb.mp4) | Pass | Pass |
| [Hold position and turn to face the dog](videos/face_dog.mp4) | Pass | Pass |
| [Approach the dinosaur and hold a 1 m standoff](videos/approach_dino.mp4) | Pass | Pass |
| [Pass the lower gate and return through it](videos/return_gate.mp4) | Missed return | Missed return |

The additional outbound-and-return mission scored **0/2**. Both trials cleared the gate on the outbound leg. Each received 13 accepted plans but alternated forward and backward movements on the far side, and neither completed the reverse passage. All 12 episodes ended disarmed without collision. Across this particular mix of tasks, 84 of 85 plans were accepted and 9 of 12 missions were completed. The two seeds per instruction and single known layout limit how broadly these rates apply. [Per-flight scores and observed crossings](flights.json)

## Flight protocol

Each trial starts a fresh Isaac episode with a body-mounted camera, nominal simulated mocap, embedded geometric control, Betaflight SITL, the nighttime course and 0.075 m/s² disturbance amplitude. Every Codex request uses a new session with the same model (`gpt-6.2-sol`), pose, RGB and map interface as the production worker. The simulator pauses during inference. The waypoint prompt was fixed at commit `6461cd7` for every trial. The instructions, initial poses, flight durations and tolerances are in [protocol.json](protocol.json).

Seeds 43 and 79 change the disturbance phases. Both runs of each task share its starting pose. The lower-gate task uses the same gate and approach as the earlier prompt-development run. The upper-gate task starts at the lower opening's height. The dinosaur approach begins facing the dinosaur. All ten scheduled attempts enter the denominator. The gate flight used to tune the prompt is excluded.

A flight must run for the allotted simulated time, accept at least one plan, avoid collision, and disarm. The scorer then checks the measured pose trace against the instruction. Both gate tasks require a directed crossing and full exit through the specified opening. The upper-gate task also requires holding beyond the exit. The climb must reach 1.05 m within 10 cm, preserve horizontal position within 15 cm and finish within 15° of its starting heading. The turn must face the dog within 15° while staying within 15 cm of its starting position. The dinosaur approach must finish 1.0 ± 0.15 m horizontally from its center, face it within 15°, and maintain initial altitude within 10 cm. Terminal hold conditions apply throughout the last 0.5 simulated seconds with speed at most 0.12 m/s. A rejected plan can be followed by a valid one in the same flight.

After the first seed's five single-goal trials, a separate two-seed sequence probe was specified. It requires a full forward passage through the lower opening, a full reverse passage through the same opening, then a hold within 15 cm of the starting position. The flight budget is 22 simulated seconds with a 260-second wall limit. Its score is reported separately. Codex receives the same whole instruction on each request and the current observation. The interface supplies no previous decisions or completion flags.

## Held-out camera exposures

One flight was drawn from each of the 20 task families in the held-out split with seed 43. One eligible image tick was sampled per flight. The stationary predictor and Codex received the same selections, and all 20 Codex requests returned three waypoints. The source release includes automatically drafted language instructions. Position error is Euclidean distance from the achieved demonstration waypoint. Yaw error is absolute wrapped heading difference. [Per-exposure results](heldout.csv)

| Horizon | Codex mean position error | Stationary mean position error | Codex mean yaw error | Stationary mean yaw error |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 s | 11.9 cm | 1.9 cm | 5.2° | 2.0° |
| 1.0 s | 23.6 cm | 4.2 cm | 10.2° | 4.1° |
| 1.5 s | 34.2 cm | 7.0 cm | 15.3° | 6.3° |

At 1.5 s, Codex had greater position error on 16 exposures and tied on four. Thirteen reference displacements were at most 10 cm. The stationary baseline is strong for these slow or paused segments. A whole-mission instruction and a single frame can admit multiple feasible next movements. These measurements quantify agreement with the recorded demonstration. Each family contributed only one exposure, so its individual error is one observation.

![Position error by task family on one held-out exposure per family](heldout-position.png)

## Reproduce

Run from the project root with the scene dataset, original source campaign, signed-in Codex CLI and configured Isaac/Betaflight environment. The example uses a fresh output directory. The live episodes run sequentially. The two offline commands use identical selection arguments.

```bash
EVIDENCE=docs/vla/evidence/codex_task_eval
RUN=outputs/waypoint_validation/codex-task-eval-repeat
uv run --no-project --python 3.11 python "$EVIDENCE/fly.py" "$RUN" \
    --tasks lower_gate upper_gate climb face_dog approach_dino
uv run --no-project --python 3.11 python "$EVIDENCE/fly.py" "$RUN" --tasks return_gate
scripts/run_vla_cpu.sh "$EVIDENCE/score.py" "$RUN"
scripts/run_vla_inference.sh offline --backend codex --model gpt-6.2-sol \
    --seed 43 --one-per-task --timeout 60 --output "$RUN/heldout"
scripts/run_vla_inference.sh offline --backend hold \
    --seed 43 --one-per-task --output "$RUN/stationary"
```
