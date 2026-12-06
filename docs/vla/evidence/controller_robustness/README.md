# Robustness on the original controller missions

The [full benchmark](all-tasks.md) covers all 20 families in closed loop. This initial six-family study also measures sensitivity to the first camera observation.

## Closed-loop results

OpenVLA completed 6 of 12 held-out Isaac missions. It reached the specified viewing condition in all eight single-object trials and retained it through the final hold in six. Neither directed gate passage nor either two-object mission succeeded. All 12 flights disarmed. One of the gate source episodes also appeared in the earlier gate probe, with a different drift seed. [Per-flight starts, budgets, dwell times, crossings and failures](flights.json)

| Original instruction family | OpenVLA | What happened |
| --- | ---: | --- |
| Approach the dog and observe it | 1/2 | Both reached the required view. One moved away before the final hold. |
| Observe the dog from above | 2/2 | Both held the elevated view. |
| Approach the dog with the dinosaur visible | 2/2 | Both held the dog view with the distractor visible. |
| Observe the dog from behind at elevation | 1/2 | Both reached the viewpoint. One left it and finished above the terminal speed limit. |
| Fly through the lower opening of gate 1 | 0/2 | All 55 plans were accepted. Neither trace completed the required crossing and exit. |
| Visit the dog, then the dinosaur | 0/2 | Both stopped on contact or a clearance violation before satisfying the first dog dwell. |

This is a test of robustness across original instructions and small natural variations in the known course. Each live family has only two starts. The results leave open performance under different lighting, new layouts or paraphrased instructions.

## Waypoint prediction across 20 task families

We evaluated OpenVLA-Mini step 11926 on the complete test split of the 1,000-flight controller release. Each of the 20 families contributed five held-out flights and four exposures per flight. We sampled one eligible tick from each quarter of a flight with seed 73. For each prediction, the evaluator provided the original camera image, mocap pose, instruction and static scene map. The reference was the controller’s achieved future position and heading at the same three horizons. The stationary baseline received the same 400 exposures.

| Horizon | OpenVLA mean position error | Stationary mean position error | OpenVLA mean yaw error |
| --- | ---: | ---: | ---: |
| 0.5 s | 0.27 cm | 2.63 cm | 0.14° |
| 1.0 s | 0.52 cm | 5.23 cm | 0.29° |
| 1.5 s | 0.75 cm | 7.78 cm | 0.42° |

At 1.5 s the median position error was 0.22 cm and the 90th percentile was 1.83 cm. On all 122 exposures with more than 10 cm of reference translation, OpenVLA was closer than holding still. Its mean error on those exposures was 1.57 cm against 20.39 cm for the stationary baseline. The largest family mean was 1.69 cm on front approaches. The test covers the original simulated layout and its automatically drafted language. [Family and motion breakdown](waypoint-errors.json) · [Individual errors with episode IDs and ticks](exposures.csv)

![Mean 1.5-second position error by controller task family](position-by-family.png)

## Sensitivity to the first camera observation

For each of the 12 starts, we ran the exact same instruction and scene map four times, crossing the original camera image and pose with the first live camera image and pose. Replaying both live inputs reproduced all 12 logged first plans. The original image is at 0 simulated seconds. The first live image follows one second of simulated hover. The measured poses differed by a median of 4.32 cm and 0.07°.

With the original pose fixed, substituting the live image changed the predicted 1.5-second position offset by a median of **13.25 cm** (range 0–18.12 cm). With the original image fixed, substituting the live pose changed it by a median of **0.00 cm** (maximum 0.36 cm). These are differences between predicted offsets. They measure sensitivity in the first plan. The comparison combines viewpoint and rendering differences and does not establish the cause of later mission failures. [Per-start input swaps](sensitivity.json)

![Original and first live frames from the dog approach and gate passage](starting-images.png)

## Closed-loop protocol

The live suite selects the first two distinct test episodes per family in ascending episode-hash order for six families. It copies the authored instruction, measured starting XYZ and heading, and original camera pitch from each episode. Camera pitches are 0°, −30° and −40°. The two episodes use hover-drift seeds 43 and 79. Changes in start and drift are paired, so this experiment measures their combined variation. Isaac supplies new body-mounted RGB after every plan. OpenVLA receives no expert future state or task-phase label.

Flights use zero wind, 12 mm horizontal estimator-bias amplitude, pause-mode inference, the geometric controller and Betaflight SITL. We budgeted the original demonstration duration times 3.2/1.5, plus four seconds, rounded up. This allows for the slower waypoint tracking and handoff time. Gate success requires a directed crossing and full clearance of the specified opening. Each observation requires a continuous one-second dwell within 15 cm of the authored horizontal standoff, with the target centered and at least the original minimum landmark fraction visible. Directional viewing angle and minimum elevation use the original 15° angular tolerance where applicable. The distractor must remain visible on its corresponding dwell. The two-object mission requires those dwells in order. Visibility comes from projected authored landmarks and modeled occlusion.

All observation tasks must retain the last viewpoint for the final second. Every task must finish within its flight budget, avoid collision, disarm and keep speed at or below 0.12 m/s in its final second. The exact standoff can be more specific than the natural-language instruction. To check the scoring criteria, we scored both the original controller trace and a synthetic trace held at its starting pose for the original duration. These controls passed 12/12 and 0/12, respectively.

## Reproduce

Use the [local checkpoint and simulator setup](../../waypoint_inference.md) and run from the repository root. The model is the December 5 checkpoint with SHA-256 `ee87184a18fda9d8be877ab6949ed56831aeb0b4fd1fd84b341f7bc609b3ff55`. Give new runs fresh output directories. Run the GPU evaluations sequentially on a 16 GB GPU.

```bash
E=docs/vla/evidence/controller_robustness
RUN=outputs/waypoint_validation/controller-repeat
scripts/run_vla_inference.sh offline --backend openvla --count 100 --frames-per-flight 4 --seed 73 --timeout 60 --output "$RUN/openvla"
scripts/run_vla_inference.sh offline --backend hold --count 100 --frames-per-flight 4 --seed 73 --output "$RUN/hold"
scripts/run_vla_cpu.sh "$E/summarize.py" "$RUN/openvla/offline.json" "$RUN/hold/offline.json" "$RUN/summary"
VLA_CPU_VISIBLE_DEVICES=0 scripts/run_vla_cpu.sh "$E/fly.py" "$RUN/live" --tasks approach_dog observe_above ignore_distractor observe_behind gate_pass visit_dog_then_dino
scripts/run_vla_cpu.sh "$E/score.py" "$RUN/live"
VLA_CPU_VISIBLE_DEVICES=0 scripts/run_vla_cpu.sh "$E/start_sensitivity.py" "$RUN/live" "$RUN/swaps" --timeout 60
```
