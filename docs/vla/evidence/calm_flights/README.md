# Calm-air flight comparison

[Watch the four matched missions side by side](four-missions.mp4) · [Watch the same gate demonstration before and after the motion change](gate-motion.mp4)

## What caused the camera motion?

The prior force varied sinusoidally with periods of 6.9–12.8 s. To isolate it, we replayed the same recorded world targets on the numerical plant with the embedded geometric controller, real Betaflight SITL, pause mode and seed 43. All three runs cleared the lower gate. Angular speed is the angle between successive **achieved** body orientations divided by 20 ms, after the first second. The camera is rigidly mounted.

| Settings | Executed horizon | Camera angular speed, 95th percentile | Peak |
| --- | ---: | ---: | ---: |
| Original wind, 0.075 m/s² | 1.5 s | 33.8°/s | 54.5°/s |
| Only switch off the wind | 1.5 s | 33.5°/s | 53.7°/s |
| Zero wind, gentle drift and slower tracking | 3.0 s | 6.6°/s | 16.0°/s |

The abrupt movement came primarily from accelerating and braking between waypoints. The new replay took 33.8 simulated seconds versus 18.8 previously. In a separate constant-world-waypoint numerical run, the achieved peak-to-peak excursions from seconds 3 through 11.4 were 2.09 cm in X, 2.39 cm in Y and 1.35 cm in Z. The fixed-point controller and the camera both continued stepping. The gate comparison plays each trajectory at its own original speed.

## Four matched Isaac missions

Each backend received the same four instructions, starting poses, camera, map, seed 43, pause-mode execution and duration budgets. Each mission requires disarm, collision-free completion, one accepted plan and a terminal speed of at most 0.12 m/s over the last 0.5 s. Position tolerance is 15 cm and heading tolerance is 15°. The stationary task enforces pose throughout the flight. The gate task also requires crossing and clearing the correct opening in the requested direction. All eight runs completed without collision and disarmed. [Instructions and starts](tasks.json) · [Scores and crossings](scores.json)

| Mission | Codex | OpenVLA-Mini | Worst distance from target, Codex / OpenVLA |
| --- | --- | --- | ---: |
| Hold at the initial pose | Pass | Miss | 4.6 / 29.4 cm |
| Slide left 55 cm and stop | Pass | Miss | 1.3 / 61.7 cm |
| Descend 60 cm while turning toward the dog | Pass | Miss | 1.5 / 47.4 cm |
| Fly through gate 2 and stop at the far waypoint | Pass | Miss | 1.6 / 95.2 cm |

Distances cover the scoring window for each task. Codex cleared gate 2 at 11.18 simulated seconds. OpenVLA received 15 opportunities there, produced 6 accepted references and did not clear the opening. The video uses the measured positions and orientations at 25 fps in simulation time. Each view comes from the same Isaac scene, original camera optics and rigid mount. No stabilization is applied.

As a separate check, we gave OpenVLA the exact held-out gate-pass instruction and initial camera pose from its source demonstration. We allowed 89 simulated seconds for the 40-second demonstration under the slower execution settings. The aircraft accepted 27 of 36 plans, climbed to 2.57 m and completed zero gate crossings. This additional run is outside the four paired trials. [Gate probe measurements](gate-probe.json)

## Held-out waypoint prediction

The local checkpoint returned all 20 sets of three predictions. We matched the test episode IDs, ticks and expected waypoints against the original Codex and stationary runs. At 1.5 s the checkpoint's mean yaw error was 0.25°. Thirteen of the 20 target displacements were at most 10 cm. This samples one exposure per task family on the known map. The live tasks above also require handling new instructions and recovering from the model's own preceding actions. [Errors by exposure and horizon](heldout.csv)

| Prediction horizon | OpenVLA mean position error | Codex | Stationary |
| --- | ---: | ---: | ---: |
| 0.5 s | 0.18 cm | 11.92 cm | 1.90 cm |
| 1.0 s | 0.40 cm | 23.55 cm | 4.19 cm |
| 1.5 s | 0.68 cm | 34.19 cm | 7.05 cm |

## Reproduce

Follow the [inference setup](../../waypoint_inference.md) and run from the repository root. The checkpoint step was 11926, SHA-256 `ee87184a18fda9d8be877ab6949ed56831aeb0b4fd1fd84b341f7bc609b3ff55`. Codex used `gpt-6.2-sol`. A local GPU serves the model, and the Codex CLI uses the existing ChatGPT login. Run these commands sequentially to share GPU memory.

```bash
EVIDENCE=docs/vla/evidence/calm_flights
RUN=outputs/waypoint_validation/calm-repeat
uv run --no-project --python 3.11 python "$EVIDENCE/fly.py" "$RUN" codex
uv run --no-project --python 3.11 python "$EVIDENCE/fly.py" "$RUN" openvla
scripts/run_vla_cpu.sh "$EVIDENCE/score.py" "$RUN"
scripts/run_vla_inference.sh offline --backend openvla --seed 43 --one-per-task --timeout 60 --output "$RUN/heldout"
```
