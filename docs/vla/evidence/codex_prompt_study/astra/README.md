# GPT-6.2 Astra and Sol on the Codex waypoint benchmark

**With the calibrated viewpoint prompt, Astra passed 4/4 matched confirmation missions and Sol passed 3/4.** The extra success was the single-gate passage. The stopping-only prompt showed the opposite result on that same gate.

| Same seed-79 tasks | Sol completions | Astra completions | Difference |
| --- | ---: | ---: | --- |
| Original prompt | 1/4 | 2/4 | Both found the dog. Astra also passed the gate. Both reached and then lost the two requested dog viewpoints. |
| Explicit stopping | 2/4 | 1/4 | Both found the dog. Sol also passed the gate. Both missed the approach and overhead views. |
| Calibrated viewpoints | 3/4 | 4/4 | Both passed the dog approach, overhead view and search. Astra cleared the gate and held. Sol crossed again. |

On the two seed-43 development viewpoints, each model passed 2/2 with calibration and 0/2 with stopping instructions alone. Each passed both standalone gates with history. Across all 18 flight/prompt pairs, Astra passed 11 and Sol passed 10. Two pairs favored Astra, one favored Sol and the other 15 agreed. All three differences occurred on the same seed-79 gate start with different prompts. Ordered two-gate and gate-to-landmark missions were represented in the frame replay and remain untested in this closed-loop comparison. [All scored Astra flights](flights.csv) · [Paired counts with Sol first and Astra second](paired.json)

On the stopping-only gate flight, Astra came within 30 cm of the opening plane, reversed on the entry side and issued 26 zero-motion plans in its 28 requests. Under calibration it fully cleared the opening at 10.00 simulated seconds and passed the final hold at 90 seconds. These results support using the calibrated prompt on this course. The stopping-only result illustrates the risk of declaring completion too early.

The worker logs confirm Astra on all 304 live calls. Its median request latency was 7.00 seconds (90th percentile 8.46), compared with 8.93 seconds (90th percentile 11.68) across 340 Sol calls. These are observed wall times with different request mixes and CLI versions. Physics paused while the models responded. [Astra timing](summary.json) · [Sol timing](../summary.json)

## How the models were compared

Astra repeated the [Sol prompt study](../README.md) on the same simulated course. Each model flew 18 Isaac trials. Four seed-79 tasks received all three current-frame prompts, two seed-43 viewpoint tasks received the settling and calibrated prompts, and two standalone gates received calibrated text with prior positions. The tasks for the smaller confirmation suite were selected during the Sol investigation. It measures these particular starts. Each model also saw 40 identical archived images under each of three prompts and four targeted gate images with and without history. The 40 recorded frames represent all 20 mission families.

The model input, output schema, geometric scorer, controller, simulation time budgets, 60-second request deadline and pause mode match the Sol runs. Each call starts a fresh signed-in Codex session. The Astra run used the installed Codex CLI 0.174.0-alpha.17. Sol used 0.173.0-alpha.4.1 earlier the same day. Both logged reasoning effort `none`. The installed CLI versions and the timing of the provider calls are additional differences between the runs. Flight outcomes reflect the achieved trajectory through the final hold. Frame errors compare the predicted body-relative endpoint with the expert's measured pose 1.5 seconds later.

## Waypoint accuracy on the 40 recorded images

| Prompt | Mean position error, Sol → Astra | Expert moved >10 cm, Sol → Astra | Mean yaw error, Sol → Astra |
| --- | ---: | ---: | ---: |
| Original | 31.78 → 25.07 cm | 35.63 → 26.77 cm | 9.91° → 10.67° |
| Explicit settling | 28.85 → 28.52 cm | 34.91 → 30.43 cm | 9.01° → 6.29° |
| Calibrated viewpoints | 26.98 → 22.52 cm | 34.74 → 24.14 cm | 9.38° → 5.58° |
| Predict zero motion | 8.97 cm | 23.57 cm | 3.43° |

Calibration gave Astra its lowest mean error. Against calibrated Sol, Astra was closer on 15 frames, farther on four, and tied to the reported precision on 21. The paired mean improvement was 4.47 cm (about 17%) overall and 10.60 cm on the 14 moving examples. Astra beat a zero-translation prediction on 7/40 frames. On the 20 examples where the expert moved at most 2 cm, calibrated Astra's mean position error was still 17.08 cm. A stationary prediction benefits from recorded demonstrations that include long dwells. Mission completion separately measures whether the drone can make progress and hold the final view. [Per-frame scores](frame-errors.csv) · [Metric definitions and summaries](summary.json)

## Gate decisions on identical images

| Model and context | Seed 43, entering | Seed 79, entering | Seed 43, after exit | Seed 79, after exit |
| --- | ---: | ---: | ---: | ---: |
| Sol, current frame | +45.0 cm | +44.2 cm | −45.0 cm | −45.0 cm |
| Astra, current frame | +44.8 cm | +44.2 cm | +3.9 cm | 0.0 cm |
| Sol, with history | +45.0 cm | +45.0 cm | +3.9 cm | 0.0 cm |
| Astra, with history | +45.0 cm | +44.2 cm | +4.2 cm | 0.0 cm |

Positive values are predicted endpoint motion toward the exit. Astra preserved forward progress before the gate and avoided reversal after it on all four probes using the calibrated prompt alone. Adding prior XYZ and a progress reminder changed those Astra predictions by less than 0.3 cm along the gate axis. In complete flights with history, both models passed both starts. [Astra probe measurements](gate-history.csv) · [Sol probe measurements](../gate-history.csv)

## Reproduce

From the repository root, follow the [study commands](../README.md#reproduce) with `VLA_CODEX_MODEL=gpt-6.2-astra` and a fresh output directory. To compare the two sets of scored flights and frame errors, run the following from the repository root.

```bash
study_tools=docs/vla/evidence/codex_prompt_study
scripts/run_vla_cpu.sh "$study_tools/compare.py" "$study_tools" "$study_tools/astra"
```

Raw Astra images, plans, worker logs, flight traces and scorer output are in `outputs/waypoint_validation/codex-prompt-astra/` on the simulator host. The preflight request verified the model on a separate image and is excluded from the study scores.
