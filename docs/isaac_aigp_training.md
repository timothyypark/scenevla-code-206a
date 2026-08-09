# Isaac-to-AIGP zero-shot policy training

## Competition-calibrated Q2-v12 continuation (2026-08-09)

The current deployment policy is the unexpanded Q2-v12 lineage, not Fast8:
`model_5330.pt` contains a 3x512 ReLU actor with 33 inputs and four outputs.
Its actor and normalizer match `policy_pitch_aware_best.pt` bit-for-bit and
the corresponding ONNX output to within `9e-7`.

`Isaac-Drone-Racer-Q2-Competition-v1` preserves that policy's 5:1 thrust
ceiling, rewards, network topology, optimizer, and 100 Hz control contract. It
adds only the approved target-domain changes:

- a 50/50 mixture of the existing complete-course rail and 16,387 coherent
  competition window states around 171 passages;
- 4x sampling weight on the outgoing gate-1→gate-2 state;
- synchronized pose, attitude, velocity, body rate, 16-action history, and
  reconstructed collective actuator state at competition resets;
- the held-out-qualified `0.0311687 1/m` drag, disabled airspeed-thrust blend,
  two-step collective delay, and 10 ms collective response;
- a 30 Hz geometry-conditioned detector association/hold/map-fallback process;
- map-only following-gate projections, as in deployment.

The original `Isaac-Drone-Racer-Q2-v12` task remains unchanged and is the
source-domain baseline. The competition rail contains fused-estimator states,
not privileged physical truth. It augments rather than replaces full-course
coverage, and the held-out run is excluded from training.

Validate the assets:

```bash
python scripts/check_q2_competition_assets.py
```

Continue the exact full training checkpoint:

```bash
vendor/env_isaaclab5/bin/python -u scripts/finetune_q2_aigp.py \
  --checkpoint checkpoints/policy_pitch_aware_model_5330.pt \
  --gpu 0 --num-envs 8192 --iterations 75 --seed 1 \
  --run-name q2_competition_calibrated
```

Checkpoints are written under
`logs/rsl_rl/drone_racer_q2_competition/`. Evaluate every saved checkpoint on
seeds 1, 2, and 3. Use `Isaac-Drone-Racer-Q2-Competition-Play-v1 --noise` for
the target-domain measurement and `Isaac-Drone-Racer-Q2-Play-v12` for the
unchanged source-domain measurement.

The remainder of this file is historical context for earlier Fast8/AIGP
transfer experiments. Those checkpoints and runner configurations are not the
lineage used by `policy_pitch_aware_best`.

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

## Gate-credit transition audit (2026-08-02)

Race status is the ground-truth gate tracker available at deployment. For
active index `N`, PPO must receive current gate `N` and map look-ahead gate
`N+1`. A credited crossing must switch both image blocks immediately. The live
adapter previously retained the passed gate's detector cache and blended its
body-frame corner EMA into the new gate. It now clears the cache and both EMA
buffers on credit and rejects asynchronous detections captured under an older
gate index.

A 100 Hz tape-to-PPO handoff after gate 2 verified the corrected indices, but
the baseline still contacted the course 0.75 s later. Tensor comparison against
a completed Isaac lap localized the remaining discrepancy at the same event:

| block | live-vs-Isaac RMSE |
| --- | ---: |
| gravity | 0.089 |
| gyro | 1.177 rad/s |
| body velocity | 1.761 m/s |
| current-gate image block | 0.701 |
| next-gate map block | 0.130 |

The next-gate mapper is therefore not the dominant gate-2 error. Successful
Isaac flight reaches that credit already banked and rotating into gate 3, with
the current gate mostly outside the image. The tape reaches it slower and much
more level, with gate 3 fully visible. The correct gate IDs do not make these
physical states interchangeable; retraining must include coherent AIGP
crossing states (pose, velocity, body rate, and actuator history), not
independent scalar jitter around an Isaac trajectory.

The rejected contract checkpoint also exposed an evaluator trap. Its nominal
score was about 3.0 gates, state-noise-only was 4.84, current-gate detector
corruption was 7.60, and the combined condition previously averaged 10.29.
The saved successful corrupted rollout had every current-gate visibility flag
zero at the gate-2 transition, causing the actor to fall back to the next gate
and make the otherwise-missed turn. This is accidental missing-data
conditioning, not robustness. That checkpoint remains rejected; the replicated
94% clean baseline is the only valid training seed.
# Launch-pad and PPO-handoff curriculum

Live checkpoint sweeps of the verified baseline and contract checkpoints 125,
150, and 175 all failed at gate 0 in the same way. The detector reached
94--95%, but Grant VIO reported 2.0--2.7 m of pad-relative forward displacement
and 3.0--3.7 m/s forward speed during a nominally vertical scripted launch.
The first actor command then saturated pitch. This is checkpoint-independent
evidence that the initial-state and hidden-actuator contracts dominate the
failure.

Isaac previously represented every pad reset as one ideal state: the scene's
exact pad pose, nearly zero velocity, and four rotor lag states initialized at
hover. AIGP hands control to PPO after an ascent/brake transient. The Fast8
training reset now samples a joint launch-handoff envelope:

- pad-relative position: x `[-0.15, 1.25]` m, y `[-0.20, 0.20]` m, and height
  above the Isaac pad `[0.0, 0.85]` m;
- attitude: roll/pitch `+-10 deg` and yaw `+-5 deg`;
- world velocity: forward `[0.0, 4.5]` m/s, lateral `+-0.5` m/s, vertical
  `[-0.8, 1.8]` m/s;
- body rate: roll/pitch `+-0.8` rad/s and yaw `+-0.5` rad/s;
- initial realized rotor collective: `[0.15, 1.8]` thrust-to-weight.

The course and pad origin are not moved. The large live VIO x displacement is
an estimator bias and must be handled by observation corruption or the live
adapter, not baked into physical track geometry. Promotion evaluation must
retain a separate exact seated-pad condition plus held-out handoff envelopes;
otherwise robustness can hide a regression on the actual race start.
## Exact AIGP gate-chain crossing-state rail (2026-08-02)

The authoritative 17-gate map and the successful AIGP tape are now combined in
`drone_racer/tracks/q2_aigp_tape_rail.json`. Positions and velocities are fit
through the exact gate centers while attitude and body rates come from
differential flatness of that same trajectory. The tape has IMU samples but no
absolute attitude; integrating its gyro as if it supplied world heading was a
measured failure described below. `GateTargetingCommand._rail_reset` feeds the corresponding authoritative
current/next gate index to the same PPO observation contract used at deployment.
This trains the policy on coherent post-credit states instead of independently
jittering a level drone near a gate.

`scripts/check_aigp_tape_rail.py` validates position, velocity, quaternion,
body rate, gate index, coverage, and one-step termination. Two independent
128-state runs (seeds 3 and 4) produced zero immediate terminations, 100% gate
index agreement, median position error 0.291/0.295 m, median velocity error
0.461/0.449 m/s, and attitude p99 0.140/0.139 rad. Direct external `env.reset()`
now refreshes the current and lookahead gate poses atomically. Before this fix,
later-course rail resets retained the prior episode's command pose and produced
25--51% false flyaway terminations during actual training. Two post-fix
256-state preflights produced zero immediate terminations without a manual
command update.

### Rejected gyro rail and bounded PPO stages

The first rail incorrectly integrated tape gyro into an absolute attitude. Its
mean normalized body velocity had opposite signs from successful Isaac laps
(forward -0.78 vs +0.70; lateral +0.30 vs -0.24). Although every actor input
was within 3.44 training-normalizer standard deviations, the policy produced
saturated roll/pitch and arbitrary-state recovery was poor. Reconstructing
attitude/rates with differential flatness fixed the body frame and improved the
unchanged baseline on the identical 256-attempt seed:

| rail | gates advanced | normalized recovery | suffix complete | survive 3 s | collision |
|---|---:|---:|---:|---:|---:|
| gyro-integrated (rejected) | 2.367 | 31.1% | 10.2% | 62.9% | 38.3% |
| flatness (accepted interface) | 3.652 | 51.2% | 24.6% | 73.4% | 16.4% |

A second flatness seed gave 3.363 gates, 49.6% recovery, 23.8% suffix
completion, and 67.6% three-second survival. This validates the interface/reset
distribution, not new weights.

Two 25-iteration conservative PPO stages were screened. The gyro-rail stage
was rejected. The corrected-flatness stage was also rejected: on the frozen
seed, model 24 reduced gates 3.652 -> 3.480, recovery 51.2% -> 50.5%, and
three-second survival 73.4% -> 71.9%. Its small suffix-completion increase
(24.6% -> 25.0%) and lower peak spin did not offset broader regression. The
verified `q2_aigp_transfer_best.pt` remains the incumbent. Do not continue from
either rail-stage checkpoint.

The control tape used here is not a fast expert: it reaches gate 16 at about
39.9 s. Available MegaSaM full human runs are about 27--37 s; no recorded
11-second full lap was found. Tape actions therefore must not be used as an
11-second behavior-cloning target. The rail is map/timing evidence and a reset
distribution; speed must come from verified fast Isaac trajectories or a
separately optimized trajectory.

### Live handoff-state rail and repeated turn mismatch (2026-08-02)

The live adapter now preserves the authoritative gate-chain position through
tape-to-PPO handoff. Previously it reset the drone estimate to the launch pad
after gate 2, corrupting both known-map gate blocks. With the reset removed,
the handoff position remained at gate 2 `[26.428, -8.882, 3.167]` and PPO
passed gate 3. A per-leg route-velocity prior derived from the successful tape
crossing schedule reduced median gate-anchor error from 10--14 m to 0.19 m.
Using the previous leg's measured speed was rejected because it advanced the
gate-2-to-3 estimate 20% too quickly and caused an early turn into gate 3.

The remaining failure is a state-distribution mismatch at credits, not a gate
ID error. On corrected Isaac rail states with active index 2, the incumbent's
median raw pitch action is -0.10 and never exceeds unit magnitude. At the live
gate-2 handoff it is +2.98. A gate-3 handoff produced an unsaturated actor but
began with gate 4 entirely outside the policy camera. Allowing tape to finish
0.5 s of the turn passed gate 4, after which the mismatch repeated. A later
per-feature audit corrected an earlier aggregate-z calculation: the clean
live rail is mostly inside the incumbent normalizer's marginal support. The
largest mismatch is body lateral velocity (1.52 RMS normalized units); the
failure is a joint-state/turn distribution issue, not individual features at
6--8 standard deviations.

`scripts/build_live_aigp_handoff_rail.py` converts collision-free live
telemetry into exact Isaac reset states, retaining the live world/body
rotation, body rates, known-map route velocity, gate index, and gate-credit
position anchors. Pad/launch rows are excluded because they used a route-speed
prior while the tape still commanded zero thrust. The clean capture contains
855 states through gate 5;
quaternion reconstruction agrees with telemetry below 3e-15. It is combined
with the full-course flatness rail by `scripts/merge_aigp_rails.py`, yielding
4,820 states through all 17 target indices. This avoids solving the first five
live turns by forgetting the remaining course.

The unchanged incumbent reproduces the transfer weakness on this live-state
rail:

| seed | gates advanced | survive 1 s | survive 3 s | collision |
|---|---:|---:|---:|---:|
| 31 | 0.891 | 89.1% | 59.4% | 35.9% |
| 32 | 0.906 | 84.4% | 57.8% | 31.2% |

The earlier 1,290-state baselines and training stages are invalid for
promotion because they included the contradictory launch rows. A clean
24-iteration constrained PPO stage was also rejected: seed 31 gained 0.016
gates and reduced collisions, but seed 32 lost three-second survival and
increased collisions. Whole-network supervised adaptation and output-only
adaptation to tape actions were rejected on the same two-seed rule. The best
output-only screen raised mean gates to 1.141 on seed 31, but regressed seed 32
three-second survival and collision/floor terminations.

The first clean behavior dataset also contained an action-alignment defect.
Filtering launch rows reset telemetry time to zero, so states were paired with
tape commands from roughly 4.39 seconds earlier. The rail now preserves source
time, and `build_aigp_rail_bc.py --gate-align-tape` additionally aligns each
live gate segment to the same successful-tape gate segment while retaining
within-segment phase. This correction is required for diagnostics, although
aligned imitation was still rejected and is not the route to an 11-second
policy.

Clamping all policy observations to marginal flatness-rail quantiles was
strongly rejected (seed-32 three-second survival fell to 18.8% and floor
terminations rose to 48.4%). Body-frame velocity during a turn can legitimately
leave the marginal range seen by the nominal rail, so generic input clipping
destroys useful state. Interface corrections must be feature- and
frame-specific.

A 200-iteration, 2,048-environment constrained PPO stage (seed 61) now starts
from the untouched incumbent on the corrected 4,820-state combined rail.
Intermediate checkpoints, not final training reward, are screened on both
clean live-rail seeds. Any survivor must also preserve corrected full-course
flatness-rail and seated-pad performance before an AIGP deployment.

### Continuous turn-velocity correction

The preceding live rail still encoded one nonphysical interface assumption:
on each gate credit, `GateRouteVelocity.update()` instantaneously rotated the
reported world velocity from the incoming leg to point at the next gate. Real
momentum cannot rotate discontinuously. The jump appeared in the policy's body
velocity at exactly the turn/handoff boundary and made the rail itself train
the observed failure. Reward-only stages at crash weights -50 and -200 both
retained gate gains by accepting more collision/floor terminations and were
rejected.

The fallback now approaches each new leg velocity with a 0.5 s first-order
transition. Position propagation remains on the known gate-to-gate schedule,
because the smoothed observation prior is not a physical trajectory
integrator. A fresh host-mounted, collision-free AIGP capture passed gates
1--5 in 13 s with median gate-chain anchor error 0.33 m. The earlier two trial
captures accidentally ran the container image's stale `/app` copy; they were
identified by their identical 12.29 m error and are excluded.

The new rail contains 857 states through gate 5 and the combined rail contains
4,822 states. The untouched incumbent improved mean gates on the new rail from
0.891 to 1.172 (seed 31) and 0.906 to 1.016 (seed 32), confirming that the
velocity discontinuity was material. It did not eliminate instability on
seed 32. A live gate-2 handoff with 0.5 s tape turn completion passed gate 3,
then contacted 1.38 s after handoff. Ablating that exact observation showed
the look-ahead gate block dominates the saturated command: the full action was
`[1.10, 2.04, 0.00, -1.86]`, while zeroing only the look-ahead block changed
it to `[0.19, -0.86, 0.01, -1.33]`. Stage 6 therefore trains from the untouched
incumbent on the continuous-velocity combined rail; it is not a continuation
of either rejected reward stage.

### Four-seed interface and adaptation screen

The corrected live rail was evaluated with 64 environments on seeds 31--34.
Attenuating the look-ahead block to 0.6 is a stability trade rather than a
speed setting: mean gates changed 1.195 -> 1.027, one-second survival
89.1% -> 93.8%, three-second survival 66.0% -> 65.6%, peak spin
37.7 -> 26.7 rad/s, and aggregate termination 42.2% -> 40.6%. A PPO stage
trained with the same 0.6 observation contract regressed gates, three-second
survival, and peak spin, so its model 24 and model 0 are rejected.

Axis-specific actuator ablation found that reducing roll authority alone to
0.70 preserves the four-seed mean gate count exactly at 1.195 while improving
one-second survival to 90.2%, three-second survival to 68.0%, peak spin to
32.0 rad/s, and aggregate termination to 41.8%. Uniform rate scales 0.70 and
0.85 were rejected on seed 31. The roll-only setting delayed live gate-2
handoff contact by about 0.45 s but did not pass gate 4, so it is a verified
interface improvement, not a lap solution.

Output-layer tape distillation was rebuilt from the smooth rail. Epoch 5
overfit. Epoch 1 improved seed-32 gates and survival but regressed seed-31
three-second survival and terminations; a half-strength weight interpolation
also regressed seed 31. All remain rejected.

At a live gate-3 handoff 0.5 s after credit, gate 4 projected entirely outside
the camera and body velocity was `[1.18, 5.24, -4.08]` m/s. The actor command
was not severely saturated, but it failed to acquire gate 4. This proves the
remaining transition is an invisible-current-gate recovery problem, not only
action jitter. Stage 8 uses the 0.6 look-ahead contract and triples the 857
smooth live states relative to the nominal flatness rail (6,536 total states),
while still retaining full 17-gate coverage.

Stage 8 completed 25 iterations over 6.55 million environment steps. Its
matched seed-32 screen did not justify promotion. Model 24 tied the incumbent
at 1.094 mean gates but reduced one- and three-second survival from 92.2% and
59.4% to 90.6% and 57.8%, increased peak angular rate from 31.2 to
33.3 rad/s, and increased collision plus floor termination from 42.2% to
45.3%. Model 0 was smoother and raised three-second survival to 60.9%, but
reduced mean gates to 1.063. Both checkpoints are rejected without spending
additional seeds: the predeclared promotion rule forbids meaningful gate-count
or stability regression. The untouched incumbent remains the policy baseline,
with roll action scale 0.70 as the only four-seed interface improvement.

Stage 9 corrected a subtle curriculum mistake: rail reset sampling is uniform
by gate, so repeating the live rail in Stage 8 did not increase the probability
of gate 3 or gate 4. A dedicated gate-0/3/4 rail (2,077 states, including pad
states required by the reset contract) was trained for 12 iterations. On the
matched seed-32 screen its model 11 reduced peak spin from 31.2 to 27.9 rad/s
and raised three-second survival from 59.4% to 60.9%, but mean gates fell from
1.094 to 1.078 and the gate-3-start result remained exactly 0.769 gates. It is
therefore rejected.

This negative result sharpens the next interface change. Both Isaac and live
projection clamp off-screen map-gate coordinates to the image border. Once all
four visibility flags are zero, substantially different gate bearings alias to
the same border pattern; the policy cannot infer the magnitude of the recovery
turn. Current-gate detector coordinates should remain clipped to match the
sensor. Map-projected look-ahead coordinates should instead preserve bounded
off-screen bearing (or add an equivalent body-frame map bearing) in both
training and deployment, followed by a fresh contract-specific adaptation and
the same four-seed promotion screen.

### Off-screen representation campaign

Five bounded projection limits were adapted independently from the untouched
incumbent for six iterations and each evaluated with 64 environments on seeds
31--34. The common comparator is the incumbent under look-ahead scale 0.6:
1.027 mean gates, 93.8% one-second survival, 65.6% three-second survival,
26.7 rad/s peak spin, and 40.6% aggregate termination.

| limit | gates | survival 1 s | survival 3 s | peak spin | termination |
|---:|---:|---:|---:|---:|---:|
| 1.10 | 1.059 | 93.4% | 67.2% | 28.6 | 41.0% |
| 1.25 | 1.035 | 92.6% | 67.2% | 28.3 | 43.0% |
| 1.50 | 0.988 | 91.0% | 63.7% | 34.4 | 48.0% |
| 2.00 | 0.840 | 89.5% | 55.5% | 35.8 | 54.7% |
| 3.00 | 0.777 | 91.0% | 50.0% | 39.3 | 57.0% |

Limit 1.10 is the only gate-count improvement, but its live gate-3 handoff
passed no additional gate in four repeats. First-contact times were 13.09,
10.598, 10.596, and 10.601 s; the first was an outlier. Roll scales 0.70 and
0.85 removed the spin penalty but also erased the gate gain. Telemetry showed
the deeper defect: look-ahead jitter remained exactly zero because the fully
off-screen quad still saturated at the extended bound.

A spherical azimuth/elevation fallback was then implemented identically in
Isaac and q2ppo. It stays inside `[0, 1]` and preserves direction behind the
camera. Four repeated integration suites passed. Full replacement regressed to
0.887 gates and 53.5% termination. A 0.25 blend was far less disruptive but
still failed promotion at 1.016 gates and 41.8% termination. These two stages
used the focused gate-0/3/4 rail; the next experiment must retain full-course
coverage while introducing only a small angular component.

Stage 13 tested that hypothesis with a 0.10 angular blend, the full 17-gate
smooth-transfer rail, 12 iterations, and 3.15 million environment steps. Its
four-seed result was 1.004 gates, 92.2% one-second survival, 67.6%
three-second survival, 25.0 rad/s peak spin, and 42.6% termination. The smoother
long-horizon behavior is real, but both gate count and termination regress and
the gate-3-start subset falls to 0.896 gates. It is rejected. Observation-only
adaptation has now been falsified across hard limits, full angular replacement,
soft focused blending, and soft full-course blending. The next PPO stage should
supervise or reward the recovery action/trajectory itself; another projection
encoding sweep is not justified by these results.

### Recovery-action and live handoff campaign

The recovery target was rebuilt from differential-flatness feedforward rather
than treating an AIGP command tape as an Isaac dynamics expert. Five
output-layer adaptations (anchor weights 2, 5, 10, 20, and 50) were screened on
seeds 31--34. Weight 20 was the best balanced result: 1.063 mean gates, 93.0%
one-second survival, 68.4% three-second survival, 27.5 rad/s peak spin, and
39.1% aggregate termination. A 0.90 interpolation and a six-iteration PPO
continuation both erased its gate-count advantage, so the direct epoch-1 model
is retained as the research candidate. The deployment export is
`q2ppo/checkpoints/aigp_flatdistill_w20_epoch1.onnx`.

At a tape-through-gate-3 handoff with a 1.0-second post-credit delay, this
candidate passed gate 4 in four of four independent live launches. Contact
times were 10.462, 11.277, 11.320, and 11.355 seconds. This is the first
repeated live gate-count improvement from an Isaac-derived actor. It is not a
lap result and does not replace the incumbent.

Command telemetry exposed a separate implementation defect: the handoff blend
froze the tape command sampled at transition while the reference trajectory
continued evolving. The corrected interface samples the tape at every 100 Hz
control tick. With tape through gate 4, 1.5 seconds of post-credit tape, and a
one-second dynamic blend, first contact moved from about 11.8 to 13.2 seconds;
1.5- and 3.0-second blends delayed it further to 14.5 and 15.0 seconds. None
passed gate 5. Pitch-bias sweeps and gate-4/5 flatness and tape-distilled
specialists also failed gate 5. Pure tape does pass gate 5, proving the map and
reference segment are feasible. The remaining problem is therefore the policy
bending away from a valid trajectory as authority increases.

The next live adaptation is constrained residual PPO around this exact verified
setup, not unconstrained actor replacement: frozen weight-20 base, tape through
gate 4 plus 1.5 seconds, dynamic one-second handoff, and a zero-initialized
bounded residual. Promotion requires repeated gate-5 credit without regressing
the four-of-four gate-4 result. Full-lap and 11-second claims remain unverified.

### Tape-relative residual PPO

Absolute residual PPO was rejected after a ten-episode diagnostic. It sampled
two gate-5 passes, but its checkpoint-3 deterministic mean failed gate 4 in
four of four repeats and saturated live thrust. A small adapter cannot recover
an absolute actor after the actor itself is clipped at a CTBR limit.

The controller was therefore reformulated around the feasible tape command.
Zero residual now reproduces the evolving tape exactly; the actor adds bounded
physical body-rate and thrust corrections. The zero point passed gate 5 in
four of four repeats with contact at 14.550, 14.466, 14.570, and 14.538 seconds.
This is the current verified stable live baseline.

The first tape-relative campaign used residual limit 0.08 and exploration
standard deviation 0.01. It sampled one gate-6 pass in ten episodes, but PPO
returns were dominated by post-contact rotation. Full flight capture was
retained while the training rollout was corrected to terminate at first
contact. Returns then became bounded and positive, and checkpoint 2 passed
gate 6 in two of four deterministic repeats (5/6/6/4); checkpoint 8 scored
5/6/5/5. Neither met promotion criteria.

Gate credit was then raised from 25 to 100 because a gate-6 episode had ranked
below several gate-5 failures. With the corrected ordering and a 2e-5 learning
rate continuation, three of ten sampled episodes passed gate 6. Checkpoint 9,
which included consecutive gate-6 samples, scored 6/5/5/5 in deterministic
repeats. It remains a training seed only. The next stage continues at lower
learning rate; promotion still requires four-of-four gate-6 credit before any
gate-7 objective is introduced.

### Stage 3 and seven-gate distillation

A 30-episode continuation at learning rate 1e-5 produced one seven-gate live
trajectory (episode 10, first contact 18.511 seconds), nine six-gate
trajectories, and twenty five-gate trajectories. Checkpoint 11, saved after the
seven-gate sample, scored only 5/5/5/5 in deterministic repeats. Checkpoint 22
scored 5/5/7/5. Checkpoint 28 was the strongest deterministic actor at
5/6/6/6, but still failed the four-of-four gate-6 promotion rule.

Scaling checkpoint 28's final actor layer toward zero residual was rejected:
fractions 0.75, 0.875, and 0.95 scored 5/6/5/5, 6/5/5/5, and 5/6/6/5. The
unscaled checkpoint remained best.

The sampled residual actions from the seven-gate episode were then distilled
into checkpoint 28's output layer with five teacher strengths, each screened
four times under identical live conditions:

| teacher fraction | four-repeat gates |
|---:|:---|
| 0.2 | 5 / 5 / 5 / 5 |
| 0.4 | 5 / 5 / 6 / 6 |
| 0.6 | 6 / 6 / 6 / 5 |
| 0.8 | 6 / 5 / 5 / 5 |
| 1.0 | 5 / 5 / 5 / 5 |

Teacher 0.6 tied the unscaled candidate's three-of-four gate-6 count and once
survived to 15.904 seconds, but had a 12.410-second early failure. It is not a
promotion. Full teacher forcing was actively harmful, showing that the rare
sampled trajectory contains state-conditional exploration actions that should
not be cloned indiscriminately. Checkpoint 28 remains the research candidate;
the stable deployment baseline remains the zero-residual tape at four-of-four
gate 5. No full lap or 11-second result has been achieved.
