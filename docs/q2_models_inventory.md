# Every model tried, what it is, and what it scored

One question this document exists to answer unambiguously, because it is easy
to get wrong given how many lineages this project contains:

> **The 93.8%-completion policy is NOT a transformer, and has no PPO head on a
> transformer.** It is a plain 3 × 512 ReLU MLP trained from scratch by PPO in
> Isaac Sim. The `q2former` causal transformer is a separate lineage in a
> separate repository (`q2-bc-live`), it was not trained in this campaign, and
> nothing from it contributed to the 93.8% result.

---

## 1. Where the code lives

Everything in this campaign is in **one repository**:

```
/home/sim-runner/Q2-Ai-GRAND-PRIX/isaac_drone_racer_private
    remote  git@github.com:airobotics-ucberkeley/isaac_drone_racer_private.git
    branch  q2-fast8-v14
    python  vendor/env_isaaclab5/bin/python   (uv-managed CPython 3.11.15)
```

| what | where |
| --- | --- |
| the task (plant, DR, reward, obs) | `drone_racer/envs/q2_fast8.py` |
| task registration | `drone_racer/envs/__init__.py` |
| PPO hyperparameters | `drone_racer/envs/agents/rsl_rl_ppo_cfg.py` |
| reward terms | `drone_racer/mdp/rewards.py` |
| observation terms + detector model | `drone_racer/mdp/observations.py` |
| spawn / gate-credit logic | `drone_racer/mdp/commands.py` |
| DR event terms | `drone_racer/mdp/events.py` |
| track | `drone_racer/tracks/q2_17gate_official.yaml` |
| trainer entry point | `drone_racer/rl/rsl_rl/train.py` (RSL-RL, upstream) |
| **campaign orchestrator** | `scripts/campaign_fast8.py` |
| **speed campaign** | `scripts/campaign_speed.py` |
| **the measuring instrument** | `scripts/eval_pad_start.py` |
| checkpoint re-warming | `scripts/rewarm_checkpoint.py` |
| ONNX export | `scripts/export_fast8_onnx.py` |
| crash supervisor | `scripts/train_q2_supervised.sh` |

Training is launched by the campaign orchestrator, which shells out to
`train.py` per stage. Nothing was trained by hand.

**Other repositories, none of which produced the 93.8% policy:**

| repo | what is in it | used here? |
| --- | --- | --- |
| `q2-bc-live` | `q2former` causal transformer, BC/DAgger stack, live pilot | **no** — read only, for the recorded telemetry |
| `ai-grand-prix-simulation-qualifier-2` | the DCL deployment sim + `q2pilot` | deployment target, not trained |

---

## 2. The model that got 93.8%

**Architecture — feed-forward MLP, PPO, asymmetric critic.**

```
actor    obs[33] -> Linear 512 -> ReLU -> Linear 512 -> ReLU -> Linear 512 -> ReLU -> Linear 4
         544,772 parameters                                            <- THIS deploys

critic   obs[56] -> Linear 512 -> ReLU -> Linear 512 -> ReLU -> Linear 512 -> ReLU -> Linear 1
                                                                         <- discarded at deploy

exploration   state-independent learned log-std, one per action axis (4)
```

**Observation (33) — what the actor sees**

| slice | dims | source |
| --- | ---: | --- |
| `gravity_b` | 3 | accelerometer / AHRS |
| `gyro_b` | 3 | IMU body rates |
| `vel_b` | 3 | vision-estimated velocity, body frame |
| `gate_uv` | 12 | target gate's 4 inner corners, image plane + visibility |
| `next_gate_uv` | 12 | next gate's 4 corners — **not in real telemetry**, see §6 |

**Critic (56)** = those 33 plus 23 privileged dims — `root_pos_g`, pose in gate
frame, next-gate pose in gate frame, clean world linear and angular velocity.
A symmetric actor-critic measures 0.00% success across this literature (Geles
RSS'24 Table I), which is why the split exists.

**Action (4)** — CTBR at 100 Hz: roll rate, pitch rate, yaw rate, collective.

**PPO** (`Q2Fast8RunnerCfg`): lr 5e-4 adaptive on KL 0.008, γ 0.995, λ 0.95,
clip 0.2, entropy 5e-3, 4 epochs × 5 minibatches, 128-step rollouts, 8192
environments, observation normalization on both actor and critic.

**Why feed-forward and not recurrent:** the "blind through every turn" premise
that motivated the GRU variants was measured false — the detector reports
corners in 99.4% of real in-race frames, longest blind gap 0.13 s over eleven
laps. There was nothing for memory to bridge.

---

## 3. Reward profile

`Fast8RewardsCfg` in `drone_racer/envs/q2_fast8.py`, inheriting the
EECS106B-team1 structure. Weights are per-step (the config multiplies by
`PER_STEP = 1/step_dt` to cancel IsaacLab's `weight × value × dt`).

| term | function | weight | pays |
| --- | --- | ---: | --- |
| `progress` | `progress_side_routed` | 0.4 | distance closed on the gate — or on a **routing waypoint beside it** once past its plane, so an overshoot is not paid to fly back through the frame |
| `gate` | `gate_passed_flat` | 5.0 | **flat ~5 per gate**, not index-scaled; ~85 for a full lap |
| `inverted` | `clamp_max(up_z, 0)` | 0.0007 | penalty only when upside-down; never a standing bonus |
| `living` | `is_alive` | −0.005 | −0.5/s — the time cost the speed campaign ladders |
| `crash` | `worst_crash_penalty` | **−0.1** | **max, not sum**, of floor 40 / flyaway 40 / around-gate 30 / gate-crash 20 / backward 20 |
| `stall` | `is_terminated_term` | −4.0 | stalled termination |
| `fast_finish` | `fast_finish` | **0.0** | disabled — measured harmful, §5 |

**Terminal conditions:** floor (z < 0.3), flyaway, collision, stalled, reverse
gate crossing, track complete. A *missed* gate is deliberately **not** terminal
— both student teams converged on that independently, because terminating on
misses means gates 2+ never receive a gradient.

### Gate accounting in training logs

Training now records gate events directly through the target command term.
RSL-RL and W&B receive these episode-level scalars without deriving counts
from reward weights:

| metric | meaning |
| --- | --- |
| `Metrics/target/gates_passed` | mean raw gate passages per finished episode |
| `Metrics/target/track_completed` | fraction of finished episodes that passed the final gate |
| `Metrics/target/gate_01_passed` … `gate_17_passed` | fraction of finished episodes credited for each numbered gate |

These are event metrics, not reward terms. They remain comparable if reward
weights or the episode duration change. On training tasks with randomized
mid-course starts, per-gate values describe the training distribution and must
not be presented as pad-start survival. Policy selection still uses the
one-attempt-per-environment pad-start evaluation.

**The two reward numbers that mattered most, both arithmetic rather than
tuning:**

* crash **−40 not −200**: at −200, hovering for 30 s (−15) beats flying two
  gates and crashing (−102), so PPO froze. At −40 the same comparison is +57.5
  against −15 and trying wins.
* living **−0.5/s** is too weak to buy speed (17 gates ≈ 85 against ~11 for a
  whole lap of dawdling), which is what the speed campaign is now laddering.

---

## 4. Every model trained or evaluated, with scores

All scores are **128 pad-start attempts**, one attempt per environment, clean
sensors, nominal airframe, deterministic policy, on `-Play-v14`.

### 4.1 The v14 lineage — this campaign

| checkpoint | how it was made | mean gates | complete | best lap |
| --- | --- | ---: | ---: | ---: |
| `q2_fast8_seed.pt` | v11 → v12 lineage, re-warmed to T/W 8 | 1.85–2.09 | 0% | — |
| stage 1–2 | crash penalty fixed | 1.99 / 2.16 | 0% | — |
| stage 3 | **cliff-focused lineup** | 4.53 | 9.4% | 21.44 s |
| stage 4 | DR 0.30 | 9.97 | 11.7% | 22.09 s |
| stage 5 | DR 0.60 | 16.91 | **98.4%** | 22.82 s |
| stage 6 | DR 1.00 | 15.38 | 81.2% | 25.45 s |
| **`q2_fast8_fullDR.pt`** | consolidated at full DR | **16.66** | **93.8%** | **22.89 s** |
| `q2_fast8_best.onnx` | ONNX export of the above | — | — | — |

### 4.2 Inherited ancestry (trained before this campaign)

| checkpoint | plant | mean gates | complete |
| --- | --- | ---: | ---: |
| `q2_v11_2550_rewarmed.pt` | T/W 4.5, MegaSaM map | 2.03 | 0% |
| `q2_v12_..._fixedpad_crash200_std0001.pt` | T/W 4.5 | 2.21 | 0% |
| `q2_v12_..._gate7to17_crash200_std0001.pt` | T/W 4.5 | 2.38 (best 10) | 0% |
| `q2_v13_deployobs_warmtransferred...pt` | v13 observation | **0.00** | 0% |

The v13 transfer is the deployable-observation attempt and it does not work —
zero gates over 128 attempts.

### 4.3 Other lineages in the project — **not** part of this result

| model | where | what it is | status |
| --- | --- | --- | --- |
| `q2former` | `q2-bc-live/q2former/` | causal transformer, BC from human tapes, optional residual/full CTBR heads | separate lineage; **not trained here**; its live teacher reproduced 4 gates |
| `q2bc` FF / GRU | `q2-bc-live/q2bc/` | CNN+MLP and GRU behaviour cloning from FPV | earlier pivot; best passed gate 0 only |
| `q2replay` | `q2-bc-live/q2replay/` | open-loop command replay | ruled out — cannot reproduce a trajectory |

**So: no transformer, no PPO head on a transformer, no BC initialization.** The
93.8% policy is PPO from an MLP, warm-started from an earlier MLP of the same
shape.

---

## 5. What was tried, and what worked

Ranked by measured effect on the pad-start score.

| rank | change | effect | commit |
| ---: | --- | --- | --- |
| 1 | **cliff-focused lineup** — aim spawns at the gate that is actually ending races, re-derived each stage | 2.16 → 16.91 gates; 0% → 98.4% | `7a657b3` |
| 2 | **crash penalty −200 → −40** | unfroze a policy that had learned to drift; progress −0.027 → +0.34 | `02a4b80` |
| 3 | **pad starts in the training distribution** | 0.00 → 0.45 gates; made the race start learnable at all | `23d8bfc` |
| 4 | **DR ramped, not switched on** | made every later regression attributable | `353c33d` |
| 5 | official track replaces the reconstruction | removed a ~1 m map error inside a 1.5 m opening | `f52f6a8` |

**Tried and rejected, with the measurement that rejected it:**

| approach | result |
| --- | --- |
| fixed deadline ladder for speed | binary: 98.4% at 30 s → 0.0% at 22 s, nothing between |
| lap-tracking clock | same cliff, reached more gently |
| `fast_finish` terminal bonus | **harmful**: 93.8% → 42.2% at DR 1.0, 0% at DR 1.5 |
| switching DR on at full width | 2.09 → 0.45 gates |
| perception noise introduced at DR 1.0 | 93.8% → 3.9% — see §6 |
| v12 → v13 observation transfer | 0.00 gates |

**Infrastructure fixes that prevented losses rather than producing gains:**
entropy floor 5e-3 (PPO cannot train a deterministic policy — at std ≈ 0 the
likelihood ratio leaves the clip range every step); a 0.30-gate margin on the
incumbent (repeated evals of one policy gave 2.09/2.03/2.04/1.85, so ±0.15 is
noise); checking the **minimum** action-std axis, not the mean (a checkpoint
reading 0.15 mean had one axis at 0.022).

---

## 6. Two measured limitations

**Perception.** Adding realistic per-corner detector error — independent
jitter, corner dropout, missed detections, corner-identity permutation —
collapsed completion **93.8% → 3.9%**. The policy reads the quad's *shape*
precisely, which is exactly what an inaccurate detector gets wrong. The 93.8%
figure is a **clean-perception** number and should not be quoted as
deployment-ready.

**The observation is not deployable.** 12 of the 33 dims are the *next* gate's
image corners and the race never sends them: across all 17,906 recorded frames
of the eleven human laps, `corners` is always exactly four points — one gate,
never two. The fix is reconstruction, not retraining — project the known map's
next gate through the camera model at the estimated pose — and it is unwritten.

---

## 7. Logging

Every stage from this point logs to **Weights & Biases**, project `q2-fast8`,
one run per stage named for the ladder rung it was trained at (`l0.02_r3`),
so a regression is readable against the setting that caused it. Checkpoints are
written every 25 iterations to
`logs/rsl_rl/drone_racer_q2_fast8/<timestamp>/model_*.pt`, and each campaign
keeps its own incumbent (`checkpoints/q2_fast8_best.pt`,
`checkpoints/q2_speed_best.pt`) plus a JSON history in `outputs/`.
