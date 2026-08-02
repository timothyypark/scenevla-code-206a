# Isaac-to-AIGP zero-shot policy training

This document is the decision record and runbook for producing a PPO racing
policy in Isaac that transfers zero-shot to the AIGP Q2 simulator. It records
what is measured, what is inferred, which failures have already been ruled
out, and the evidence required to promote a checkpoint. The objective is not
an Isaac-only score: success means stable, repeatable, terminal-horizon AIGP
flight through the ordered course, followed by progress toward an 11-second
lap without sacrificing completion.

## Current status (2026-08-01)

The immutable rollback policy is
`checkpoints/q2_aigp_transfer_baseline_verified.pt` with SHA-256
`ac5a807582c21c40b9089448564acdf03ee591ffb4dc4f72fce3b6aeef4bf35b`.
Its full-horizon deterministic Isaac evaluation is:

| condition | seed 1 | seed 2 | seed 3 | aggregate |
| --- | ---: | ---: | ---: | ---: |
| clean completion | 94.92% | 95.31% | 92.19% | 94.14% |
| clean gates/attempt | 16.703 | 16.727 | 16.594 | 16.674 |
| noisy completion | 68.36% | 74.61% | 66.80% | 69.92% |
| noisy gates/attempt | 14.516 | 15.363 | 14.430 | 14.770 |

Each cell contains 256 attempts. The aggregate therefore covers 768 clean and
768 noisy attempts. Every attempt ran for the complete 30-second horizon or
until a genuine terminal event; an evaluator timeout did not truncate a drone
before it reached the ground. This baseline remains deployable regardless of
later training results.

The active contract-adaptation run is:

```text
logs/rsl_rl/drone_racer_q2_aigp_robust/
  2026-08-01_21-32-55_offline_contract_4x512/
```

It uses 8,192 environments on the RTX A6000, training seed 2, 30-second
episodes, four 512-unit ReLU actor and critic layers, clean observations, and
a narrow measured plant distribution. Checkpoints are retained every 25 PPO
updates. The campaign evaluates seeds 1, 2, and 3 under clean and calibrated
noisy observations before promotion.

At checkpoint 150, the 10-update moving window improved relative to updates
116--125:

| training-window metric | updates 116--125 | updates 141--150 |
| --- | ---: | ---: |
| gates per collected episode/fragment | 0.5224 | 0.6691 |
| track completion | 1.148% | 1.829% |
| floor termination | 46.661% | 43.441% |
| collision termination | 48.512% | 50.830% |
| flyaway termination | 2.087% | 2.235% |
| value loss | 0.8573 | 0.7746 |
| surrogate loss | 0.00015 | -0.00061 |
| mean reward | 0.698 | 2.595 |

Both ordered gates and completion increased, surrogate loss remains healthy,
and floor failures declined. The collision increase appears partly to be a
migration from early floor impacts to later-course contact, but that is an
inference until deterministic trajectories are inspected. The contract stage
therefore continues to checkpoint 175 while model 125 and model 150 are kept
as candidates. Continued training must be reconsidered if completion stops
rising while collision or action saturation continues to rise.

Training rollout metrics are deliberately not compared directly with the
94.14% pad-start baseline. Training mixes randomized positions, exploration
noise, and incomplete rollout fragments. For example, `track_completed=0.02`
in a PPO collection batch is not a 2% deterministic pad-start completion rate.
Only `scripts/eval_pad_start.py` produces promotion evidence.

## Definition of success

A checkpoint has four separate obligations:

1. **Interface correctness:** each observation, action, axis, sign, unit, and
   sample period matches between Isaac and the live AIGP process.
2. **Isaac robustness:** deterministic pad-start evaluation retains course
   completion over several seeds under both clean and transfer-noise models.
3. **AIGP transfer:** repeated AIGP attempts remain stable and advance through
   ordered gates until a real terminal condition. A launch, hover, or one good
   anecdotal attempt is insufficient.
4. **Speed:** after robustness is established, the policy must move toward the
   requested 11-second lap while retaining completion. The 255.0 m gate-center
   route requires at least 23.18 m/s mean route progress over 11 seconds.

The current 22.8-second policy is roughly a factor of two short of the target
effective route speed. Speed therefore needs a gated curriculum, not a single
large reward change.

## End-to-end policy contract

### Observation vector

The deployed actor accepts exactly 33 normalized values in this order:

```text
gravity_body_flu[3]
gyro_body_flu[3]
velocity_body_flu[3]
current_gate_corners[(u, v, visible) x 4]
next_gate_corners[(u, v, visible) x 4]
```

The actor must use the checkpoint's mature observation-normalizer moments and
count. The count is 629,352,208 samples. Resetting it is not benign: a single
8,192-environment rollout is large enough to move low-count statistics and
make an otherwise identical policy see a different state distribution.

The current gate is supplied by perception. Its transfer model may contain
pixel jitter, missed corners, missed detections, and rare corner swaps. The
next gate is supplied by the deterministic track map projected through the
estimated pose. It must not receive independent detector failures. Its error
is coherent, temporally correlated pose/VIO drift. Modeling both gates as
independent detections was an interface error because it generated observation
sequences that cannot occur in the deployed stack.

### Coordinate frames and signs

The measured convention is:

```text
AIGP physical gyro (FRD) -> policy gyro (FLU): [gx, -gy, -gz]
policy output: [roll_rate_FLU, pitch_rate_FLU, yaw_rate_FLU, collective]
FLU rate target -> AIGP/MAV rate fields: [-roll, +pitch, +yaw]
```

Attitude estimation integrates the unmodified physical FRD gyro. Converting
the gyro before the estimator and then converting the resulting attitude again
causes a double frame transformation and can manifest as a 180-degree turn,
inversion, or apparently random spin.

The mapping was tested live with positive and negative pulses on all three
axes, repeated four times: 24 trials total. Every measured response sign was
correct, maximum cross-axis peak response was `1.97049e-06` of the commanded
axis, and recovery caused zero collisions. The evidence is stored at:

```text
../q2-bc-live/q2ppo/outputs/aigp_rate_mapping_4x.json
```

Any future interface change invalidates this evidence and requires the same
full pulse matrix again. Visual impressions are not enough to change a sign.

### Timing and control semantics

The policy output is a normalized collective-thrust/body-rate target, not
motor PWM and not Euler attitude. The deployment loop must preserve:

- policy inference period and actual command publication period;
- zero-order hold behavior between inference steps;
- rate-controller gain and axis convention;
- collective scale, hover point, and clipping;
- actuator rise/fall lag and command latency;
- observation timestamp alignment with the action that follows it.

Earlier diagnostics identified a nominal 100 Hz Isaac policy and an AIGP path
that could degrade toward 20 Hz. Merely replaying a 100 Hz policy five times
slower changes closed-loop phase and makes high-rate corrections become large,
late oscillations. The current campaign returns to the optimized 100 Hz
deployment target and randomizes bounded latency/lag around the measured
contract. Before deployment, logs must report both requested and achieved
policy/command rates, including p50, p95, and maximum inter-command interval.

## Why the AIGP policy spun out

The observed rapid, erratic rotations can have several superficially similar
causes. Evidence currently ranks them as follows:

1. **Closed-loop timing and plant mismatch:** strongly supported. Rate-target
   commands that were stable at the training cadence become delayed and
   over-corrected when command delivery, rotor lag, or rate gains differ.
2. **Observation discontinuity:** supported. Detector jitter/dropout and VIO
   error can move gate features abruptly; a memoryless actor can react to each
   jump as if it were physical motion.
3. **Incorrect observation normalization:** previously confirmed as a training
   failure. It is fixed by preserving all moments and the 629M sample count.
4. **Coordinate-sign error:** previously plausible and capable of causing the
   exact symptom, but the current adapter is ruled correct by the 24-trial
   pulse matrix. It should be reopened only after an interface edit or contrary
   quantitative evidence.
5. **Actor depth alone:** not supported. More layers add capacity but cannot
   correct a malformed input or wrong control period. The fourth layer is used
   only because it was inserted function-preservingly and then trained under a
   corrected contract.

Action smoothing is not a universal fix. An exponential moving average lowers
jitter but adds phase delay; live tests did not produce gate passes. Prefer
timestamp-correct observations, coherent perception filtering, and training
against the measured lag. If smoothing is retained, its exact filter must also
exist in Isaac and be included in domain randomization.

## Function-preserving network expansion

The working three-by-512 actor and critic were expanded to four-by-512 ReLU
networks. The inserted layer is identity-initialized after a ReLU, where its
input is non-negative. Actor, critic, action-noise state, normalizer means,
normalizer variances, and normalizer counts are copied. Expansion was checked
on 8,192 random observations three times with zero output error. The baseline
ONNX export was also checked over 24,576 observations at several scales with
zero difference from the original actor.

Training continuation uses `--weights-only`. This intentionally restores the
function and mature normalization state while starting a fresh optimizer and
iteration counter. The corrected PPO configuration is:

| setting | value |
| --- | ---: |
| learning rate | `1e-4`, adaptive |
| desired KL | `0.005` |
| PPO clip | `0.15` |
| epochs | `4` |
| minibatches | `5` |
| entropy coefficient | `0.003` |
| maximum gradient norm | `2.0` |

The broken continuation reset the normalizer count near 100,000 and produced
surrogate losses around 0.24--0.25 immediately. Two independent five-update
smoke tests of the fixed continuation kept surrogate loss near zero. This is a
required preflight whenever checkpoint transformation code changes.

## Reward design

The campaign keeps the reward structure that produced the working policy:

- dense ordered-route progress, staged at weights 40, 44, 46, then 56;
- flat sparse credit for a correct ordered gate crossing;
- living weight `-0.5`;
- crash, inversion, and stall penalties;
- `fast_finish=0.0` in every current stage.

Reward and task metrics are separate. `gates_passed`, `track_completed`, each
individual gate event, terminal cause, and lap time are logged independently
of reward weights. This prevents a high weighted return from being mistaken
for actual race progress.

Two controlled experiments constrain future changes:

- adding a fast-finish bonus reduced deterministic completion from 93.8% to
  42.2%; it rewarded terminal-seeking behavior before robust completion;
- increasing the living penalty reduced completion and did not improve best
  lap time because recovery maneuvers became too costly.

Speed changes must therefore increase attainable progress and nominal velocity
in small promoted rungs. They must not redefine crashing early as success.

## Domain-gap curriculum

### Stage 1: measured control contract

Purpose: adapt the policy while changing as few variables as possible.

- clean observations;
- 0--1 action steps latency;
- rotor rise/fall constants 0.12--0.23 s;
- modest rate-gain, thrust, drag, and inertia spreads;
- fixed mass, center of mass, geometry scale, and zero wind;
- progress weight 40.

This stage should improve or preserve deterministic clean completion before
additional uncertainty is introduced.

### Stage 2: plant envelope

Purpose: cover plausible AIGP dynamics rather than fit one nominal plant.

- 0--3 action steps latency;
- rotor rise/fall constants 0.05--0.35 s;
- rate-gain scale about 0.5--1.35 (yaw lower bound 0.45);
- thrust-to-weight 0.68--1.32;
- drag 0.65--1.35;
- inertia 0.70--1.35;
- mass 0.85--1.15 and center of mass within 2.5 cm;
- progress weight 44.

Randomization bounds should be revised from AIGP system-identification logs,
not widened indefinitely. Excessive randomization can produce a conservative
policy that is stable everywhere and fast nowhere.

### Stage 3: perception and localization

Purpose: expose the actor to sequences produced by the fused live stack.

- keep the widened plant envelope;
- measured current-gate detector jitter/dropout/swap rates;
- deterministic next-gate map projection;
- coherent next-gate pose error with 1.0 s correlation time;
- progress weight 46.

Offline records calibrate distributions but do not make PPO offline. The
preflight inventory contains 754 JSONL records, 52 rollout files, and five
successful control tapes. PPO updates remain on-policy. Offline trajectories
can additionally support supervised representation warm-up or action-prior
regularization, but those experiments must be evaluated independently and may
not silently change the PPO promotion baseline.

### Stage 4: speed curriculum

Purpose: approach 11 seconds after transfer robustness is established.

- retain plant and sensor uncertainty;
- raise progress weight to 56 only after earlier stages promote;
- retain zero fast-finish reward;
- require at least 0.5 s mean-best-lap improvement per promoted rung;
- report the fraction of all finishers and all attempts below 11 seconds;
- retain completion and per-seed regression bounds.

If a large speed jump loses completion, return to the last promoted checkpoint
and use intermediate progress weights/command-speed envelopes. The fastest
checkpoint can occur before the final update, so every 25-update checkpoint is
retained and evaluated.

## Checkpoint monitoring and selection

During training, inspect moving windows rather than one iteration. Track:

- ordered gates and track completions;
- floor, collision, flyaway, stall, reverse-gate, and timeout terminations;
- value loss, surrogate loss, KL/learning-rate behavior, and action noise;
- per-axis action distribution and clipping/saturation;
- actor drift from both the rollback policy and the previous checkpoint.

Increasing gates with completion is favorable. Increasing gates while
completion is flat and later-course collisions/action saturation rise can mean
the actor is becoming more aggressive without becoming more capable. In that
case, stop the stage and evaluate the preceding checkpoints rather than letting
the final iteration overwrite the decision.

Actor drift is measured on at least 65,536 structured observations. Compare
mean and p95 absolute action differences, correlation by axis, non-finite
outputs, and clipped-action saturation. Drift is diagnostic, not a promotion
score: a very similar actor can still cross a threshold in closed-loop flight,
and a different actor can be an improvement if replicated evaluation proves it.

## Promotion gate

For every candidate, run 256 full-horizon pad-start attempts for each of seeds
1, 2, and 3 under both clean and calibrated-noisy conditions. That is 1,536
attempts per candidate. A robustness-stage checkpoint promotes only if:

- mean noisy completion improves by at least 2 percentage points;
- mean clean completion loses no more than 2 percentage points;
- no individual clean or noisy seed loses more than 4 percentage points;
- configured absolute gates/completion floors pass;
- terminal causes and action saturation show no new pathological mode;
- all episodes end only at 30 seconds or a genuine environment terminal.

The speed stage also requires at least a 0.5-second replicated mean-best-lap
improvement and bounded robustness regression. A single fastest lap is an
extreme statistic and cannot promote a checkpoint.

Use:

```bash
vendor/env_isaaclab5/bin/python scripts/eval_pad_start.py \
  --checkpoint CHECKPOINT --num_envs 256 --seed SEED --target-lap-s 11

vendor/env_isaaclab5/bin/python scripts/eval_pad_start.py \
  --checkpoint CHECKPOINT --num_envs 256 --seed SEED --target-lap-s 11 --noise
```

Do not run a second Isaac application concurrently with production training.
Previous concurrent evaluator startup exhausted Isaac/OmniHub watcher
resources. Finish or intentionally pause the trainer, then evaluate candidates
serially while using vectorized environments inside each evaluator.

## AIGP deployment validation

Isaac promotion is necessary but does not prove transfer. Export the selected
actor with the preserved normalizer, verify ONNX/PyTorch equivalence over at
least 24,576 observations, then deploy through the single measured interface
adapter in `q2-bc-live/q2ppo`.

Before autonomous flight:

1. Repeat the 24-trial signed rate pulse matrix if adapter code changed.
2. Verify gravity, gyro, velocity, gate corners, visibility bits, normalizer
   output, raw actor output, clipped action, and final MAV command in one log.
3. Verify achieved policy and command rates and timestamp ages.
4. Confirm collective hover scale and body-rate response with short controlled
   pulses.
5. Confirm launch reaches the Isaac start pose without changing policy-frame
   yaw or applying an implicit 180-degree alignment.

Then run repeated terminal-horizon AIGP attempts. Record for every attempt:

- ordered total gates passed and highest gate reached;
- completion and lap time;
- terminal cause and terminal timestamp;
- pose/attitude/velocity and estimator quality;
- current/next gate features before and after filtering;
- desired versus measured body rates;
- raw, clipped, and transmitted actions;
- control cadence, command age, and inference latency;
- saturation time and oscillation/spin indicators.

Compare complete Isaac and AIGP trajectories in route coordinates, aligned by
gate crossing rather than wall-clock start. Plot route progress, lateral and
vertical gate error, speed, attitude, body rates, actions, and observation age.
The first persistent divergence identifies the next training/interface change.
Do not diagnose the final crash alone; it is usually downstream of an earlier
timing, perception, or control discrepancy.

At least 30 AIGP attempts are useful for diagnosis. A policy should not be
called transferred until repeated batches show stable ordered progress and no
systematic spin/inversion mode. When a change appears to fix a problem, repeat
the relevant test at least twice, and four times for mapping/timing changes,
before confirming it.

## Decision tree after evaluation

| evidence | action |
| --- | --- |
| clean and noisy both improve | promote; widen only the next planned domain |
| clean improves, noisy regresses | keep rollback; train sensor stage from the best clean checkpoint with a smaller corruption ramp |
| noisy improves, clean regresses beyond bound | reduce randomization/corruption severity or mix clean environments in each update |
| gates rise, completion flat, collisions rise | evaluate earlier checkpoints; reduce aggressiveness/progress rung |
| Isaac robust, AIGP spins immediately | stop reward tuning; re-audit timing, normalization, units, frame signs, and estimator inputs |
| AIGP stable but gate aim is biased | compare gate projection/pose frames and train coherent localization bias |
| AIGP stable and robust but slow | begin the gated speed curriculum from the last promoted robust checkpoint |
| one fast lap but poor repeatability | reject; optimize completion-conditioned lap distribution, not the single minimum |

## Reproducible campaign command

```bash
vendor/env_isaaclab5/bin/python -u scripts/campaign_aigp_transfer.py \
  --seed checkpoints/q2_fast8_best.pt \
  --num-envs 8192 --attempts 256 --training-seed 2 \
  --evaluation-seeds 1 2 3
```

Preflight must fail closed unless checkpoint expansion equivalence, normalizer
equality, fresh optimizer state, live mapping evidence, offline-data inventory,
disk capacity, 8,192-environment construction, and three evaluation seeds are
all verified. W&B is for visibility and comparison; local checkpoint files,
evaluation JSON, raw AIGP logs, and trajectory plots are the authoritative
artifacts for promotion.

## Immediate next actions

1. Audit the contract checkpoint at updates 150, 175, 200, 225, and 250, with
   permission to stop early if completion plateaus while collisions and action
   saturation rise.
2. After the contract trainer exits, evaluate viable intermediate checkpoints
   against the immutable baseline over all six deterministic conditions.
3. Promote only under the strict gate above; otherwise select the best earlier
   checkpoint or replan the contract distribution.
4. Continue plant and sensor stages one domain at a time, repeating the same
   evaluation matrix after every stage.
5. Export the best robust actor and run repeated AIGP terminal-horizon trials.
6. Use the first Isaac/AIGP trajectory divergence to choose the next bounded
   interface or training change.
7. Only after stable AIGP completion, run the explicit 11-second speed
   curriculum and promote on replicated lap distributions.
