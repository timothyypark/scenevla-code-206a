# Q2 policy runs: the 22-second baseline and speed campaign

## Executive summary

The current validated Q2 policy is `checkpoints/q2_speed_best.pt`. It is a
feed-forward RSL-RL PPO actor trained in Isaac Sim, not a transformer and not a
behavior-cloning checkpoint. A deterministic, clean-sensor evaluation on
`Isaac-Drone-Racer-Q2-Fast8-Play-v14` produced:

| Metric | Result |
| --- | ---: |
| Attempts | 128 |
| Completed laps | 120 |
| Completion rate | **93.75%** |
| Mean gates | **16.5625 / 17** |
| Best lap | **22.85 s** |
| Mean completed lap | **23.288 s** |
| Median gates | 17 |
| Largest survival loss | gate 7, 2.34 percentage points |

These numbers come from `outputs/campaign_speed.json`. That file is runtime
state and is intentionally ignored by Git; the table above is the durable
record of the measured baseline.

The checkpoint is also ignored because trained weights do not belong in the
source repository. Reproducing or deploying this branch therefore requires a
separate checkpoint transfer.

## What the policy is

The deployable actor is a 33-dimensional observation to 4-dimensional CTBR
policy:

```text
33-D observation
  -> Linear(512) + ReLU
  -> Linear(512) + ReLU
  -> Linear(512) + ReLU
  -> Linear(4)
```

The actor receives gravity, body rates, body-frame velocity, target-gate image
corners, and next-gate image corners. The asymmetric critic additionally sees
privileged simulator state and is discarded for deployment. Full architecture,
reward, and lineage details are in [`q2_models_inventory.md`](q2_models_inventory.md).

## Why the campaign targets speed differently

The 22.85 s baseline reliably completes the track, but prior speed mechanisms
were sparse or discontinuous:

- A deadline above the current lap provides no pressure.
- A deadline below the current lap removes completed trajectories entirely.
- `fast_finish` requires a terminal reward to propagate through roughly 2,300
  control steps and reduced completion in controlled testing.

`scripts/campaign_speed.py` instead ladders a dense living penalty. Every saved
step has immediate value, while the gate rewards remain large enough that
finishing still dominates crashing. The ladder is:

```text
-0.005, -0.010, -0.020, -0.035, -0.050 per step
```

The 30 s episode limit is only a safety bound. It is deliberately not used as
the speed signal.

## Selection and rollback contract

A candidate can replace the incumbent only when all of the following hold:

1. It completes at least 80% of the 128 deterministic pad-start attempts.
2. It records a completed lap.
3. Its best lap improves by more than 0.15 s, exceeding timing noise.

Completion is the constraint; lap time is the objective underneath it. If a
rung falls below the completion floor, the campaign eases the living penalty.
If a candidate is not faster, the incumbent remains untouched. Exploration is
re-warmed when an action standard deviation collapses, so a converged policy is
not resumed without a usable PPO gradient.

## Current run

The first dense-speed rung was launched on 2026-07-31 with:

```bash
vendor/env_isaaclab5/bin/python -u scripts/campaign_speed.py \
  --iters 600 --num_envs 8192 --attempts 128
```

It trains at DR 1.0, a 30 s bound, and `living=-0.005/step`. W&B logging is
enabled under project `q2-fast8`, with each ladder rung receiving its own run
name. This document does not claim an improvement from that run until its
post-training 128-attempt evaluation updates the campaign state.

## Reproduce the baseline measurement

```bash
vendor/env_isaaclab5/bin/python scripts/eval_pad_start.py \
  --task Isaac-Drone-Racer-Q2-Fast8-Play-v14 \
  --checkpoint checkpoints/q2_speed_best.pt \
  --num_envs 128
```

Use the nominal deterministic result for checkpoint selection. Run a separate
evaluation with `--noise` to measure the perception robustness gap; do not mix
the two populations in one leaderboard row.

## Files owned by this branch

| File | Responsibility |
| --- | --- |
| `scripts/campaign_fast8.py` | common training, evaluation, DR, re-warm, disk, and checkpoint plumbing; W&B stage logging |
| `scripts/campaign_speed.py` | dense speed ladder, completion floor, rollback, and resume state |
| `docs/q2_models_inventory.md` | authoritative model-family and experiment inventory |
| `docs/q2_policy_runs_22s.md` | measured 22-second baseline and speed-campaign decision record |

## Known limitations

- The headline score uses clean simulated observations and nominal evaluation
  dynamics. It is not a claim of equivalent live Q2 performance.
- The actor depends on next-gate corner observations, which are not directly
  present in the live telemetry contract.
- A best lap is an extreme statistic. Completion and mean completed-lap time
  must accompany it in every comparison.
- Checkpoints and runtime JSON are ignored, so Git alone cannot reproduce the
  exact actor weights.
