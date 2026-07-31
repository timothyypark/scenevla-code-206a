# Q2 v11 training failure report

## Outcome

The `Isaac-Drone-Racer-Q2-v11` baseline run was stopped at iteration 2581 of
6000 after 10 hours 20 minutes and 5.41 billion simulator steps. It did not
demonstrate a race-ready policy.

The process was PID 379218. It received `SIGTERM` on 2026-07-28 and released
its 18.4 GB A6000 allocation. Isaac printed a Carb mutex assertion while
shutting down; this happened after the requested signal and is not evidence of
the training failure.

Run artifacts remain in:

- `q2_v11_baseline.log`
- `logs/rsl_rl/drone_racer_q2/2026-07-28_00-07-36/`

The last periodic checkpoint is `model_2550.pt`.

## Measured result

The policy learned to pass some gates, but converged to a low-success,
collision-heavy behavior.

| Metric | Early | Iteration 1000 | After iteration 2000 | Final |
| --- | ---: | ---: | ---: | ---: |
| Track-complete termination | ~0.02% | 10.17% | 14.60% average | 14.12% |
| Collision termination | ~10% | 65.28% | 61.78% average | 62.39% |
| Gates passed per episode | ~0 | ~1.66 | 2.14 average | 2.18 |
| Action noise standard deviation | ~1.0 | — | — | 0.09 |

Gate count is recovered from the logged episode gate sum: the reward manager
reports the sum divided by the 60-second episode horizon, and each passage has
weight 5. Thus `Episode_Reward/gate * 60 / 5` is the mean number of credited
passages. This conversion is only used to count gate events, not to judge
reward quality.

The best single logged training batch reached 15.51% `track_complete` at
iteration 2260. From iteration 2400 through shutdown, completion averaged
14.58%, collisions averaged 61.90%, and gate passages averaged 2.14. There was
no late upward trend. More iterations were unlikely to transform this run.

## Why the run failed

### 1. The learned behavior plateaued at roughly two consecutive gates

Completion and gate count improved substantially early, then flattened. The
policy was not merely undertrained at shutdown: more than 500 iterations after
iteration 2000 had almost identical success statistics. PPO's action noise had
also contracted to 0.09 and its recent surrogate loss stayed close to zero,
consistent with convergence to the current behavior rather than active
discovery of a better one.

### 2. Collision was the dominant learned outcome

As the policy began making progress, collision termination climbed above 60%
and remained there. The agent learned an aggressive gate-seeking behavior but
not the control and recovery needed to chain the 17-gate course. Reduced
flyaway and improved gate passage therefore did not become reliable racing.

### 3. The reported completion rate overstates race-start success

Training does not begin at the launch pad. Half of resets come from a replay
buffer; the others begin 1.5 m before a uniformly selected gate. A
`track_complete` event only means that the episode reached gate 17 from that
sampled starting state. An episode starting near gate 17 can complete after
far less than a full lap. Consequently, the observed 14.6% completion rate is
not a 14.6% full-course success rate.

The training process never supplied the metric required for the goal: number
of consecutive gates and full completions from the real pad start.

### 4. Training and deployment distributions differ materially

Training samples a fresh procedural course on reset and uses gate-lineup and
replay-buffer initialization. The play environment uses the reconstructed race
course, pad start, and no training reset scaffolding. Procedural variation can
support robustness, but in this run it was combined with a hard 17-gate task
and no periodic pad-start validation. Improvement on the scaffolded
distribution could not establish improvement on the race distribution.

### 5. Checkpoint selection had no success-based feedback

Checkpoints were saved every 50 iterations, but the run had no periodic
`Isaac-Drone-Racer-Q2-Play-v11` evaluation or early-stopping criterion. It was
therefore allowed to consume billions of steps after the meaningful success
curve had flattened. Selecting the final checkpoint by iteration would also
be unjustified: the best observed training completion occurred earlier at
iteration 2260.

## What is known versus unproven

The logs prove the plateau, low gate-chain length, collision rate, and mismatch
between the logged completion event and full-course success. They do not prove
which single hyperparameter caused convergence. Claims about learning rate,
entropy, network size, reward weights, or observation quality require controlled
ablations. The run also cannot establish the pad-start performance of existing
checkpoints because that evaluation was never performed.

## Requirements for the next run

1. Make pad-start evaluation the primary metric. At every checkpoint interval,
   evaluate deterministic rollouts in `Isaac-Drone-Racer-Q2-Play-v11` and log
   the gate reached, consecutive gates, full-course completion, collision gate,
   and time to failure.
2. Stop on success or stagnation. Retain the checkpoint with the best pad-start
   gate distribution and stop when it does not improve for a fixed evaluation
   window.
3. Make the curriculum measurable. Log results by reset source and starting
   gate. A single aggregate `track_complete` statistic hides how much course
   remained at reset.
4. Advance the start distribution only after competence. Require reliable
   multi-gate chaining before increasing the proportion of difficult replay
   states or broad procedural variation.
5. Diagnose collisions by gate and cause before tuning PPO. The current 62%
   collision aggregate does not reveal whether one geometry transition,
   excessive approach speed, or general control instability dominates.
6. Run short, evaluation-gated experiments first. The next configuration
   should have to improve pad-start gate count within a bounded step budget
   before receiving a multi-billion-step run.

## Verdict

This was a useful learning run but a failed race-training run. It learned an
average of about 2.1 sequential gate passages in its scaffolded training
episodes, plateaued at roughly 14.6% completion of the variable remaining
course, and collided in roughly 62% of episodes. Most importantly, it never
measured or demonstrated success from the real race start.
