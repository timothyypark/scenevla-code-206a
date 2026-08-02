# Q2 AIGP dynamics fine-tuning

`scripts/finetune_q2_aigp.py` adapts `q2_fast8_best.pt` to the control-loop
differences measured in the AIGP simulator while preserving the original
checkpoint.

The live 30-attempt diagnostic established that perception jitter is not the
primary failure: map/IMU-only runs still became unstable, and action EMA added
delay without producing gate passes. The largest known mismatch is timing.
The Isaac policy was trained at 100 Hz, while the synchronous deployed stack
produces commands at about 20 Hz.

The fine-tuning run therefore uses:

- the exact `Isaac-Drone-Racer-Q2-Fast8-v14` 17-gate task;
- a 50 ms policy period (`decimation=20` at 2.5 ms physics);
- 70% stationary pad starts and 30% course-lineup starts;
- 0--100 ms command latency;
- widened rate gain, rotor lag, thrust, drag, and inertia distributions;
- clean policy observations for the first dynamics-adaptation stage.

The checkpoint is re-warmed with modest per-axis exploration and a rewound
observation-normalizer count. Training writes a separate RSL-RL run and never
overwrites `checkpoints/q2_fast8_best.pt`.

```bash
nohup vendor/env_isaaclab5/bin/python -u scripts/finetune_q2_aigp.py \
  --gpu 1 --num-envs 1024 --iterations 600 \
  > logs/runlogs/q2_aigp_20hz_finetune.log 2>&1 &
```

Evaluate produced checkpoints with `scripts/eval_pad_start.py` at the same
20 Hz environment overrides before promoting one. A later stage can introduce
measured VIO and detector corruption after the 20 Hz dynamics policy retains
stable pad-start flight.

## Offline-calibrated transfer campaign

Transfer stages use `--weights-only`: the function-preserving actor, critic,
noise parameters, and mature observation-normalizer moments are restored, but
the stage gets its configured optimizer and begins at iteration zero. The
normalizer counts must remain at their original 629M-sample scale. Resetting
them to 100k caused the first 524k-step rollout to move the input distribution
abruptly and raised floor terminations from 3% to 32% in one iteration.

`scripts/campaign_aigp_transfer.py` supersedes the single 20 Hz experiment. It
uses the optimized deployment target of 100 Hz and profiles every available
successful control tape, live diagnostic JSONL file, and residual PPO rollout.
Those offline records calibrate timing, corruption, action bounds, and campaign
acceptance; PPO updates remain strictly on-policy. Four gated stages adapt the
control contract, widen the plant, introduce coherent sensor corruption, and
finally increase dense progress reward for speed. Every stage must pass clean
and noisy pad-start evaluations before its checkpoint becomes the next seed.

## Policy and observation contract

The source policy is the proven Fast8 asymmetric PPO checkpoint. Its deployed
actor consumes 33 values in this exact order:

```text
gravity_body_flu[3]
gyro_body_flu[3]
velocity_body_flu[3]
current_gate_corners[(u, v, visible) x 4]
next_gate_corners[(u, v, visible) x 4]
```

It emits normalized collective-thrust/body-rate control in the order
`roll_rate, pitch_rate, yaw_rate, collective`. The critic retains the 56-D
privileged observation and is never deployed. The new actor and critic use
four 512-unit ReLU layers instead of three. The extra layer is initialized as
an identity after a ReLU whose output is non-negative, so expansion preserves
the complete source function. This was checked on 8,192 random observations
three independent times with zero numerical error. Actor and critic
normalizer moments and their 629,352,208-sample counts are copied exactly.

Deployment uses the same physical convention end to end: raw AIGP gyro is
FRD, the policy gyro and rate target are FLU, and the MAVLink rate fields use
the identified signs `[-roll, +pitch, +yaw]` relative to the FLU policy
target. A 24-trial live pulse matrix (both signs, all axes, four repeats)
confirmed every commanded/measured sign, a maximum cross-axis peak ratio of
`1.98e-6`, and zero recovery collisions.

## Reward design

The campaign deliberately retains the reward structure that produced the
working 22-second policy. The central signal is dense advancement along the
ordered gate route:

- `progress`: positive change in route progress, weight 40 in the contract
  stage, 44 in plant adaptation, 46 with sensor corruption, and 56 only in
  the final speed stage;
- `gate`: sparse credit for crossing the correct gate in the correct order;
- `living`: `-0.5`, preserving pressure to finish without dominating gate
  acquisition;
- `crash`, `inverted`, and `stall`: retain the proven terminal/attitude
  penalties;
- `fast_finish`: exactly zero in every transfer stage.

The progress increase is staged because it changes the state distribution:
raising it too early rewards locally fast motion before the policy can absorb
the control and perception domain. Conversely, changing the living penalty
or adding a terminal speed bonus confounds speed with survival.

Two controlled failures define what is intentionally absent:

1. Enabling `fast_finish` reduced deterministic pad-start completion from
   93.8% to 42.2%. The policy learned to seek terminal reward at the expense
   of completing the route.
2. Stronger living penalties reduced completion and did not improve the best
   lap. They punish the recovery actions needed under perception and plant
   error, so nominal urgency became transfer brittleness.

Gate metrics are logged as raw events, independently of rewards:
`gates_passed`, `track_completed`, and one scalar for every gate. This is
essential because a weighted reward cannot answer how many physical gates
were crossed, and randomized mid-course training starts cannot be compared
directly with pad-start evaluation.

## Domain randomization and perception model

The contract stage isolates the measured control interface: zero or one step
of action latency, calibrated rotor lag, modest rate-gain/thrust/drag/inertia
spread, fixed mass/COM/scale, no wind, and clean observations. The plant stage
then widens latency to 0--3 policy steps, rotor time constants to
0.05--0.35 s, rate gains to roughly 0.5--1.35, thrust-to-weight to
0.68--1.32, drag to 0.65--1.35, inertia to 0.70--1.35, mass to 0.85--1.15,
and COM to +/-2.5 cm.

Sensor corruption follows the deployed source of each observation instead of
injecting independent noise everywhere. Current-gate corners come from the
detector, so they receive measured corner jitter, dropout, and occasional
corner swaps. Next-gate corners are deterministic known-map geometry projected
through the estimated pose, so they receive coherent, time-correlated pose
error and never independent detector dropout. Treating the next gate as a
second detector was a mapping error: it trained against observations the live
system cannot produce.

Offline AIGP data calibrates these distributions but does not turn PPO into an
offline algorithm. The inventory used for preflight contains 754 diagnostic
JSONL records, 52 rollout files, and five successful control tapes. PPO
rollouts and updates remain on-policy.

## Optimizer failure and corrected continuation

The first deeper-policy attempts failed immediately with surrogate loss
around 0.24--0.25. The expansion script had reduced the observation-normalizer
sample count from approximately 629 million to 100,000. One 524,288-step
rollout then replaced the mature input statistics, moving the policy's input
distribution while PPO was computing its first likelihood ratios.

The corrected continuation preserves all normalizer moments and counts, loads
model weights only, starts a fresh optimizer at iteration zero, uses learning
rate `1e-4`, adaptive KL scheduling with desired KL `0.005`, clip parameter
`0.15`, four learning epochs, five minibatches, entropy coefficient `0.003`,
and gradient norm limit `2.0`. Two independent five-update smoke tests gave
surrogate losses close to zero. At the actual 8,192-environment scale, the
first 26 updates remained between approximately -0.0014 and +0.0108 while
value loss fell from 6.10 to 0.86.

## Verified baseline and promotion criteria

Before training, the untouched expanded seed was evaluated for 256 complete
30-second/terminal episodes on each of three seeds in both conditions:

| condition | seed 1 | seed 2 | seed 3 | mean |
| --- | ---: | ---: | ---: | ---: |
| clean completion | 94.92% | 95.31% | 92.19% | 94.14% |
| calibrated-noise completion | 68.36% | 74.61% | 66.80% | 69.92% |

That is 1,536 baseline episodes. The preserved rollback checkpoint is
`checkpoints/q2_aigp_transfer_baseline_verified.pt`, SHA-256
`ac5a807582c21c40b9089448564acdf03ee591ffb4dc4f72fce3b6aeef4bf35b`.

A non-speed stage may promote only when all absolute completion/gate floors
pass, mean noisy completion improves by at least two percentage points, mean
clean completion loses no more than two points, and no individual clean or
noisy seed loses more than four points. The speed stage additionally requires
at least 0.10 s improvement in mean best clean lap, with bounded clean/noisy
regression. Training rollout terminations are diagnostic only; promotion is
decided from deterministic, full-horizon pad-start episodes.

The production-scale command is:

```bash
vendor/env_isaaclab5/bin/python -u scripts/campaign_aigp_transfer.py \
  --seed checkpoints/q2_fast8_best.pt \
  --num-envs 8192 --attempts 256 --training-seed 2 \
  --evaluation-seeds 1 2 3
```

Preflight fails closed unless actor equivalence, normalizer equality, empty
optimizer state, live mapping evidence, offline inventory, disk space, 8,192
environment capacity, and the three evaluation seeds are all present.

## Eleven-second speed objective

The requested best feasible lap is 11 seconds. The verified gate-center route
is 255.0 m, so an 11-second lap requires at least 23.18 m/s average progress
along the route before turn geometry and launch transients are counted. This
is not a small continuation of the 22.8-second baseline: it requires roughly
doubling effective route speed and sustaining what was previously near peak
speed through the full course.

Robustness stages therefore remain unchanged and are not selected on speed.
The later speed curriculum must report `frac_finishers_under_target` at an
explicit 11-second target, preserve the replicated clean/noisy completion
floors, and improve mean best lap by at least 0.5 seconds per promoted rung.
A 0.1-second extreme-statistic improvement is too small relative to the size
of this objective. Checkpoints from every 25 iterations remain available so
the fastest robust intermediate policy can beat a slower final checkpoint.
