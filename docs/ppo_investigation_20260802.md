# PPO investigation ledger — 2026-08-02

The policy must be trained and promoted in this Isaac Sim repository before it
is exported or evaluated in AIGP. AIGP is not an online PPO training target.
Completion means an ordered 17/17 AIGP flight with a finished flag, completion
artifact, exit status 0, frozen checkpoint/config hashes, and two independent
log reviews.

## Preserved baselines

- `checkpoints/q2_aigp_transfer_best.pt`, SHA-256
  `ac5a807582c21c40b9089448564acdf03ee591ffb4dc4f72fce3b6aeef4bf35b`.
  Under its original Isaac contract it completed 92.19--95.31% of 256-attempt
  clean evaluations and averaged about 16.6--16.7 ordered gates.
- That result does not transfer across a discontinuous plant change. Under the
  slow measured-plant/40 Hz contract it averaged approximately zero gates.
- `checkpoints/q2_frequency_robust_50hz_seed.pt` is rejected: its preflight
  produced 0/32 gates and 100% floor termination. It must not seed training.

## Latest log review, pass 1: learning and flight outcome

The newest measured-plant run is
`logs/runlogs/measured_plant_measured_40hz.log`. It attempted 80 iterations and
recorded through iteration 74, with checkpoints 0/25/50. Late mean reward was
about -14 to -17, mean episode length about 90--96 steps, and aggregate gate
progress about 0.03. The fixed-target incumbent evaluation produced only two
gate-1 passages in 512 clean attempts and none under observation noise. The run
did not improve the baseline and is rejected.

## Latest log review, pass 2: independent failure audit

- The run combined several cliffs: the old racing checkpoint was warm-started
  at 40 Hz into 39/34/39 1/s poles, low acceleration caps, T/W 3.6, rotor lag,
  and delay. Prior controlled evidence already showed a hard plant swap can
  destroy a warm start in under one second.
- Per-gate training metrics at gates 10--17 are not ordered-lap evidence. The
  training distribution includes randomized mid-course lineups, so those
  flags identify the sampled target, while ordered gates per episode remained
  about 0.03.
- The documented causal excitation has held-out R-squared 0.989/0.989/0.998
  and separates transport delay from the inner loop. It outranks the slower
  manual-flight affine pole fit, which folds held commands into apparent plant
  response.
- The run ended before iteration 80 and has no recorded successful exit or
  model-75 checkpoint. It cannot be treated as a completed campaign.
- The 50 Hz seed emitted bounded actions but fell through the floor in every
  attempt. Bounded output is therefore not evidence of a useful racing seed.

## Offline validation

- The authoritative human dataset is the `human38/manifest.json` snapshot, not
  an older 11- or 13-run cache. Its six arrays independently match the recorded
  SHA-256 values and contain 38 run IDs and 27,822 finite, aligned frames. Gate
  indices are monotone (zero regressions), span 0--17, and every named run
  reaches gate 17. The action array is physical CTBR supervision (observed
  range about -5.0 to 4.5), not normalized `[-1, 1]` actor output; any auxiliary
  imitation loss must apply the runtime CTBR normalization explicitly.
- Plant-morph endpoint and interpolation invariants pass.
- Dynamics, gate projection, observation math, and gate-randomization tests:
  30 passed using the private Isaac environment.
- The 33-D actor contract remains gravity, gyro, body velocity, current-gate
  image corners, and projected next-gate image corners. Gate credit uses a
  previous-to-current segment in the target gate frame and resets its previous
  position on teleport, preventing reset-time false credit.
- Reward is the working Fast8 structure: routed progress, flat ordered gate
  credit, no upright living bonus, living cost, max-not-sum crash cost, stall
  cost, and action saturation/bounds costs. Training metrics from randomized
  starts must never substitute for deterministic pad-start evaluation.

## Correct next experiment

`scripts/campaign_plant_morph.py` now explicitly reproduces the successful
Fast8 contract at alpha 0, including 122/119.6/42.9 poles and T/W cap 8.0. It
then morphs body-rate limits, acceleration caps, thrust curve/cap, latency,
tanh action mapping, launch attitude, static DR, sensor corruption, and timing
holds in gated stages. Timing holds ramp with alpha instead of appearing as an
untracked extra intervention. Every stage requires a deterministic pad-start
completion floor before the next stage can train.

Resource recheck at 21:10 local: no Isaac trainer or duplicate plant-morph
campaign was active. GPU 0 had about 26.6 GiB free while GPU 1 had only about
2.1 GiB free. Numerous paused FlightSim containers retain GPU allocations, but
their labels do not identify an owner and no `docker-runs` coordination command
is installed; they were therefore preserved. The campaign is sized to 2,048
environments on GPU 0 and begins with the mandatory alpha-0 deterministic
preflight. Only one plant-morph campaign may run.

## Live campaign heartbeat

The single 2,048-environment campaign entered real PPO training at 21:22:32.
Its alpha-0 pad-start gate repeated 92.19% completion (59/64), then created
`2026-08-02_21-22-49_plant_morph_alpha_0.25`. Iteration 0 completed 262,144
steps at 8,501 steps/s and wrote `model_0.pt` (19,529,679 bytes). The measured
stage ETA was 51m23s. At 30.83 seconds/iteration the remaining 575 morph
iterations are about 4h55m, plus four simulator restarts/evaluations.

Pass 2: iteration-0 `track_completed=0.0144` comes from randomized training
starts and is not a pad-start completion estimate. Action-bound and saturation
terms were already material (-0.1384 and -0.2572 episode reward); promotion
must show that these fall without reducing deterministic ordered completion.
The process started while inotify instances were saturated and emitted watch
creation errors, but it instantiated the complete environment, evaluated all
64 episodes, exited the evaluation child, instantiated training, completed an
iteration, and wrote a readable checkpoint. These warnings are not disk
exhaustion and are not presently a failed training heartbeat.

## Transfer laboratory matrix (after the untouched zero-shot evaluation)

The first AIGP evaluation of the frozen Isaac candidate is Stage A and permits
no gradient or residual update. Stage B is separately labeled and uses only
owner-approved retained v3391 containers:

| Cell | Role | Workload | Promotion use |
| --- | --- | --- | --- |
| A | dynamics identification | 1280x720, perception bypass, fixed CTBR hover/step/chirp and raw command/IMU `t_us` | fit bounded Isaac DR only |
| B | observation/timing identification | same build, reset, seed and probes with normal FPV/VIO and 0/1/2-step holds | fit coherent corruption/latency |
| C | held-out evaluator | untouched v3391 container and seeds | strict zero-shot/promotion verification only |

`auditfresh`, `auditmpc-1024`, and `lowres` are excluded because their mounts
are v3388. Active `q2former2`, `q2bc-known-good`, and `local` are preserved.
Paused `q2former`, `q2former3`, `q2former4`, or `q2bc-gpu` require explicit
owner acknowledgement before assignment. Every run gets a UUID directory and
records container image/build, track/checkpoint/probe hashes, seed, reset/auth
handshake, raw gate counter, command and IMU timestamps, frame timestamps/FPS,
and lifecycle/OOM status. No container is launched while Isaac occupies the
A6000 at 85--86 C.

The first probe is matched fixed-seed CTBR excitation: hover baseline, isolated
positive/negative roll/pitch/yaw steps, bounded chirps, collective steps, then
the raw-telemetry-aligned human38 gate-0/1 command prefix. It uses original
`commands.jsonl` and `imu.jsonl` aligned by `t_us`, never `human38_100hz`.
Cell A and B must share the exact command schedule. Cell C is never used for
system identification or updates.

## Actor contract gate

The plant-morph actor is explicitly 33-D: gravity, gyro, body velocity, four
current-gate image corners, and four next-gate image corners. The production
`q2ppo/fly.py` and `isaac_aigp_interface.py` implement that same 33-D contract.
The separate `q2grantvio`/`q2perception` stack exposes a legacy 27-D policy
contract and cannot consume this checkpoint. Export must target the 33-D
adapter and pass elementwise observation/action equivalence; silently routing
the checkpoint through the 27-D builder is forbidden.

## Deferred speed phase

Plant morph optimizes robust completion, not the approximately 11-second
objective: it uses the standard 17-gate environment, a 30-second horizon, and
promotion on completion fraction. Do not interrupt it or mix speed reward into
its evidence. After repeatable deployment-plant completion and the first
untouched zero-shot AIGP test, continue the most robust checkpoint in a separate
speed task. Selection will use uncensored completion plus censored median/p90
lap time, a hard nominal and held-out-DR completion floor, saturation/runtime
limits, and a Pareto rule. Deadline and segment-time shaping must be privileged
reward/critic signals only and must have wiring tests before compute is spent.

## Alpha-0.25 safety rollback — 2026-08-02 21:44

The original stage was stopped after its scheduled iteration-25 checkpoint;
iteration 26 never began. `model_25.pt` is 19,530,289 bytes with SHA-256
`5b806a7895d17e96e6b38ca824e90416f559bf6d5f239441af6e5bd1e75390ba`.
The trainer exited and the campaign parent remains stopped.

Matched deterministic alpha-0.25 evaluations used seed 125, 64 attempts, the
same bounded DR ranges, clean observations, launch attitude, action mapping,
and reward configuration:

| Metric | frozen incumbent | model 25 |
| --- | ---: | ---: |
| full completion | 49/64 (76.56%) | 47/64 (73.44%) |
| mean / median gates | 15.734 / 17 | 15.391 / 17 |
| collision | 9.38% | 14.06% |
| floor / flyaway | 7.81% / 6.25% | 6.25% / 6.25% |
| action pre-clip violations | 18.09% | 18.31% |
| best / mean finishing lap | 23.75 / 24.16 s | 23.71 / 24.07 s |

Pass 1: PPO did not improve the real completion objective and moved the first
substantial loss from gate 14 to gate 6. Model 25 is rejected.

Pass 2: the tiny lap-time gain and reduced floor rate do not offset two fewer
finishers, higher collision, lower mean gates, and slightly worse action
violations. Both evaluators terminated all attempts and their logs and JSON
agree; inotify warnings did not truncate either result. Incumbent JSON/log
SHA-256 are
`625d7efe4ae27f7e1a6c156d9f61880481136d2a9c44506c3638165b223070fc` /
`3253a13c651ea8c5e20c0ddd6be5440c5e2079f591fe4ff4d32177901ffa6bb6`;
model-25 JSON/log are
`bb59d11c8d8fb9a039ae8bc771490bd0869f1276369dc1e94eee0abcb422dc8b` /
`87cbfb2bcb65ad5d7b6526149b131451e8f53a9054e89f43fc38c9746a889a8d`.

The configured plant-morph optimizer was already conservative (one epoch,
learning rate `1e-5`, KL target `0.001`, clip `0.05`, grad norm `1.0`). The
next one-factor arm therefore retains the exact alpha-0.25 plant, reward,
randomization, seed, horizon, and incumbent checkpoint, but reduces only the
learning rate to `3e-6`. It stops after 25 iterations for the same paired
deterministic gate. No later morph stage may start automatically.

The next rebuild should instead start a true lower-shock stage at alpha
`0.125` from the incumbent checkpoint, with a deterministic pre-update
baseline, a 64-attempt safety gate, an exclusive evaluator lock, and rollback
if completion falls below the incumbent or collision/floor/action-violation
rates rise above it. The newly rechecked raw human replay cleanly crosses gate
1 and then regresses/crashes at 7.334 s, which points first to plant/action
latency, body-rate authority, and thrust mismatch rather than perception.

The same conclusion is reinforced by the v3391 raw fast03 exact-command replay:
gate 1 is reached at race 1.901 s, then the environment impacts at 4.481 s
while the human is already through gate 3 and still collision-free. The impact
gyro is approximately `[-33.95, -0.27, -6.14]` and the impact acceleration is
approximately `[-669.6, -1458.2, -194.4]`; the run ends at env 462 / raw 531
with a raw counter reset, exit 1, and no finish. Treat this as a
dynamics/initial-state transfer target, not as perception or completion
evidence.

## Native dynamics audit against the alpha-0.125 bridge

The authoritative native priors for this offline step are the q2-bc-live
artifacts from commits `3033205` and `2d40e84`:

- `docs/HUMAN38_NATIVE_SYSTEM_ID_20260803.json`
- `docs/HUMAN38_NATIVE_DYNAMICS_DIAGNOSTIC_20260803.json`
- `docs/HUMAN38_ISAAC_OVERRIDE_PROPOSAL_20260803.json`
- `docs/PPO_NATIVE_OVERRIDE_MESSAGE_20260803.md`

Pass 1:

- native command-to-gyro correlation delay is 30 ms on both train and holdout
  summaries;
- native absolute rate-gain p95 is roll 2.8001, pitch 2.6833, yaw 2.7242;
- native thrust slope p95 is 54.0666 m/s² per thrust command and the zero-
  acceleration thrust p95 is 0.27549;
- the proposal’s evidence frontier says the corrected fast03 / zero-contact
  fast02 replays are already at gate 5 and fail first at gate 6.

Pass 2:

- the current alpha-0.125 bridge in `scripts/campaign_plant_morph.py` keeps
  the causal poles fixed at 122.0 / 119.6 / 42.9 1/s and interpolates the
  body-rate caps to 2.83125 / 2.83125 / 2.7875, which clears the native rate
  p95s with a small safety margin;
- the bridge’s thrust curve remains the existing q2_16gate deployment family
  `(6.974125, 1.48125, -0.024)` rather than being re-fit from the raw replay;
- the Isaac policy step is 10 ms (`sim.dt=1/400`, `decimation=4`), so
  `alpha=0.125` now maps to one 10 ms latency step per channel and the
  deployment endpoint remains `3/3/2/3` steps, i.e. `30/30/20/30` ms. That is
  the intended bridge, and the 2 ms rotor-blend basis in the proposal is not a
  separate delay term that should be double-counted;
- the current alpha-0.125 stage is subdivided into bounded 16-iteration safety
  chunks, while later stages are capped at 25 iterations per substage. The
  stage-level baseline still runs deterministically before each training block,
  and any rejected candidate rolls back to the prior checkpoint.

Exact stage commands to stage after the auth60 window opens:

```bash
uv run scripts/campaign_plant_morph.py \
  --checkpoint checkpoints/q2_aigp_transfer_best.pt \
  --num-envs 2048 \
  --eval-attempts 64 \
  --start-alpha 0.125 \
  --preflight-only

uv run scripts/campaign_plant_morph.py \
  --checkpoint checkpoints/q2_aigp_transfer_best.pt \
  --num-envs 2048 \
  --eval-attempts 64 \
  --start-alpha 0.125
```

The campaign script injects these exact alpha-0.125 overrides into both the
baseline and candidate evals:

```text
env.actions.control_action.max_body_rates=[2.83125, 2.83125, 2.7875]
env.actions.control_action.rate_poles=[122.0, 119.6, 42.9]
env.actions.control_action.rate_acc_caps=[167.13750000000002, 115.89999999999999, 88.35000000000001]
env.actions.control_action.thrust_curve=[6.974125, 1.48125, -0.024]
env.actions.control_action.thrust_to_weight_max=7.625
env.actions.control_action.action_latency_steps=[1, 1, 1, 1]
env.actions.control_action.action_squash_blend=0.125
env.actions.control_action.command_hold_probability=0.0
env.actions.control_action.command_hold_steps=[1,4]
env.scene.robot.init_state.rot=[0.9998076008501732, -5.422454223183033e-05, -0.01941549217187757, -0.002792311881464008]
env.actions.control_action.dr_action_latency_jitter=[0,0]
env.actions.control_action.dr_rate_gain_scale=[[0.985681706878166, 1.005068281775817], [0.9955594378964986, 1.0057563765914939], [0.9862873802968429, 1.0074408509902448]]
env.actions.control_action.dr_t2w_scale=[0.9893723359449805, 1.014235594229286]
env.actions.control_action.dr_drag_coef_scale=[0.98125, 1.01875]
env.actions.control_action.dr_inertia_scale=[0.9875, 1.0125]
env.actions.control_action.dr_tau_up=[0.89, 0.90375]
env.actions.control_action.dr_tau_down=[0.89, 0.90375]
env.observations.policy.enable_corruption=false
env.rewards.action_bounds.weight=-0.625
```

### Lower-learning-rate arm outcome

The `3e-6` arm entered real training and initially reduced surrogate loss from
0.0024 to 0.0009. It was externally stopped at iteration 13 before a scheduled
candidate checkpoint; only `model_0.pt` exists (SHA-256
`b7760a5b66b9d62de483d8c4b7dee8b917c9c9d0720ff3711ce2675b309fb223`).
Its mature training window still showed roughly 0.53--0.54 collision and
0.40--0.41 floor termination, while randomized-start completion remained
0.006--0.011. Saturation cost was sometimes lower than the original arm but
did not show a reliable safe-completion trend. Because no iteration-25 model
exists, this arm cannot receive the planned deterministic comparison and is
inconclusive, not promoted. The trainer and stopped wrappers were terminated,
the log/checkpoint were preserved, and no later stage started.
