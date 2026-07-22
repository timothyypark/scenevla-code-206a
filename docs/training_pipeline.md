# Training pipeline — end-to-end runbook

The principled order for producing race policies from this repo, from a cold
(post-reboot) box to the Q2 vision policy. Rationale and evidence live in
[`repo_audit_2026-07-21.md`](repo_audit_2026-07-21.md) (cited as "audit") and
[`q2_vision_plan.md`](q2_vision_plan.md) (cited as "plan"); this file is only
the *how* and the *in what order*.

All commands run from the repo root. `make train` / `make play` wrap
`drone_racer/rl/skrl/train.py` / `play.py` with the venv, run-dir, and PYTHONPATH set up
(defaults: `TASK=Isaac-Drone-Racer-Q1-106B-v7`, `NUM_ENVS=4096`).

---

## Post-reboot checklist (do this before any stage)

The box was left with a 570/580 driver mismatch that prevents Isaac Sim from
launching (plan §2 has the full diagnosis). After `sudo reboot`:

```bash
# Both must report 580.159.03
nvidia-smi --query-gpu=name,driver_version --format=csv
cat /proc/driver/nvidia/version

# Stop apt from breaking it again mid-project
sudo apt-mark hold nvidia-driver-580 nvidia-dkms-580 nvidia-utils-580
```

Then verify gate spawning before trusting any training signal
(plan §A4 — gate anchoring was wrong once already):

```bash
OMNI_KIT_ACCEPT_EULA=YES ./vendor/env_isaaclab5/bin/python scratchpad/verify_gates.py
```

It asserts gate centres, keypoint extents, and pad↔gate-1 alignment
(gate 1 centre z = 28.392 m = `robot_init_pos[2]`).

---

## Stage 0 — identify the plant, then re-center the CTBR config

**Why first:** the training plant is wrong by ~3x on both authority axes
(T/W 1.61 vs ~4.6 delivered; body-rate scale ~2.4x) — audit §2. Every policy
trained before this lands under-commands systematically, and no DR range
centered on the wrong nominal can rescue it. **Do not tune rewards before
this.**

1. Run the `system-id` pipeline (sibling repo) against a live Q1 sim:

   ```bash
   cd ../system-id
   uv run python scripts/collect.py --campaign full --out runs/$(date +%F)/full.jsonl
   uv run python scripts/fit_all.py runs/$(date +%F)/*.jsonl --out runs/$(date +%F)
   # -> plant.yaml + quality.json + isaac_ratecontrol.json
   ```

2. Write the identified numbers into `RateControlActionCfg`
   (`drone_racer/mdp/ctbr_actions.py`: `max_body_rates`,
   `thrust_to_weight_max`, thrust affine terms) and re-center every `dr_*`
   range on them.

3. Expect the per-gate `z_trim` aim-trims in `mdp/observations.py` to become
   unnecessary (audit §2.2) — remove them once a corrected-plant policy flies
   the descent without them.

**Signal:** `isaac_ratecontrol.json` values inside the fit gates
(`fit_all.py` refuses to emit `plant.yaml` otherwise).

---

## Stage 1 — validate the port: 13-gate loop from scratch

**Why:** `q1_policy.npz` was trained on the 13-gate flat loop, never the
descent, so this is the only from-scratch experiment with a known-good
reference (plan §A1).

```bash
make train TASK=Isaac-Drone-Racer-13gate-v7
# equivalently:
# ./vendor/env_isaaclab5/bin/python drone_racer/rl/skrl/train.py --task Isaac-Drone-Racer-13gate-v7 --headless --num_envs 4096
```

**Signals:**

* TensorBoard scalar `Info / Episode_Reward/gate_passed` (logs under
  `logs/skrl/drone_racer_106b/`) must rise from ~0 and keep rising — this is
  the curve every later stage is promoted on.
* Completion check on the best checkpoint:

  ```bash
  ./vendor/env_isaaclab5/bin/python drone_racer/rl/skrl/eval_gates.py \
      --task Isaac-Drone-Racer-13gate-Play-v7 --num_envs 64 \
      --checkpoint logs/skrl/drone_racer_106b/<run>/checkpoints/best_agent.pt
  ```

**Branch:** loop completed → port validated end-to-end; the Q1-descent failure
is a *task* problem, go to stage 2. Loop not learned → the bug is in the port;
bisect against `aigp-isaacsim-training-code-q1` before proceeding.

---

## Stage 2 — Q1 descent with restored 106B rewards + reverse start-gate curriculum

The 6-gate descent previously learned nothing from scratch (~0 gates at 130k
steps). Two fixes go in together (plan §A2–A3): restore the four reward scales
that diverged from the recipe that worked (alignment, upright, crash, pass
window), and start episodes at a sampled gate *k* whose distribution anneals
toward the pad as completion rises — short horizons early, coherent
pad-to-finish line late.

```bash
make train TASK=Isaac-Drone-Racer-Q1-106B-v7
```

Warm-starting from the ported Q1 policy instead of from scratch:

```bash
./vendor/env_isaaclab5/bin/python drone_racer/rl/skrl/import_q1_npz.py \
    checkpoints/q1_policy.npz -o checkpoints/q1_policy_skrl.pt
make train TASK=Isaac-Drone-Racer-Q1-106B-v7 CHECKPOINT=checkpoints/q1_policy_skrl.pt
```

The warm start is protected by `critic_warmup_updates: 60`
(`drone_racer/envs/agents/skrl_106b_cfg.yaml`): `DecoupledActorCriticPPO`
trains only the value net for the first 60 updates so the fresh critic cannot
wreck the pretrained actor.

**Signals:** `gate_passed` climbing past ~0.30 (the level the 4/6-gate runs
reached); watch for the progress-farming failure signature — return rising
while `gate_passed` stays flat means the policy is diving straight down the
−y corridor (plan §A3).

---

## Stage 3 — DR-on fine-tune (curriculum)

Once the frozen-plant policy flies, widen randomization in stages
("freeze → randomize", the 106B-lineage recipe):

```bash
PYTHONPATH=. ./vendor/env_isaaclab5/bin/python drone_racer/rl/skrl/train_curriculum.py \
    --num_envs 4096 [--start_stage N] [--checkpoint <warm_start.pt>]
```

`drone_racer/rl/skrl/train_curriculum.py` runs isolated `train.py` processes, each
warm-started from the previous stage's `best_agent.pt`:

| Stage | DR | Promotes at |
|---|---|---|
| `s1_fly` | frozen 7" plant (`scale_range=[1.45,1.45]`), Layer-A CTBR DR only | `gate_passed` ≥ 0.30 after 600 iter |
| `s2a_plant_dr_narrow` | body scale `[1.30,1.60]` | ≥ 0.30 after 300 iter |
| `s2b_plant_dr_wide` | body scale `[1.00,1.86]` | ≥ 0.25 after 400 iter |
| `s3_track_dr` | procedural gate layouts (`track_generator`) | terminal |

**Checkpoint flow out:** export the finished policy to the flightstack format
for deployment (inverse of the import above):

```bash
./vendor/env_isaaclab5/bin/python drone_racer/rl/skrl/export_policy_npz.py <best_agent.pt> -o <policy.npz>
```

---

## Stage 4 — A2RL v6 line

The A2RL vehicle (7" racing quad) and the AIGP/Neros vehicle are separate
plants that tune independently. The A2RL line runs the same 106B MDP on the
rohan-`f1203e0` 13-gate layout with the rebuilt gate asset
(`drone_racer/envs/a2rl_13gate.py`, `drone_racer/tracks/a2rl_v6_13gate.yaml`,
`drone_racer/assets/gate/gate_a2rl_rebuilt.usd`):

```bash
make train TASK=Isaac-Drone-Racer-A2RL-13gate-v8
make play  PLAY_TASK=Isaac-Drone-Racer-A2RL-13gate-Play-v8
```

Perception dataset capture (feeds `perception-model-training`) defaults to
this line's camera-enabled play env:

```bash
./vendor/env_isaaclab5/bin/python drone_racer/tools/record_gate_detection_data.py \
    --num_frames 5000 --format yolo --output_dir data/gate_detection_yolo
```

Stages 0–3 apply to this line unchanged — rerun system-id per vehicle and keep
per-vehicle plant values in `drone_racer/assets/drone_params/`.

---

## Stage 5 — Q2 vision policy

Design: plan §4. Track: `drone_racer/envs/q2_16gate.py` / `drone_racer/tracks/q2_16gate.yaml`
(the COLMAP-reconstructed Q2 hangar course) is the *state-teacher* env —
identical 106B MDP, reconstructed geometry — and the base the vision layers
stack onto. In order:

1. **State teacher on the reconstructed track** — train exactly as stage 2/3
   on the Q2 track env; this is the privileged policy the critic keeps.
2. **Virtual keypoints** — `target_gate_keypoints_2d_virtual(tilt_deg, fx, fy,
   cx, cy, w, h)`: analytic pinhole projection at the Q2 intrinsics
   (640×360, fx=fy=320, 20° up-tilt), no sensor, no renderer (plan §4.2).
3. **Two observation groups** — deployable `policy` (keypoints + IMU + action
   + gate index) and privileged `critic`; `DecoupledActorCriticPPO` already
   supports asymmetric AC, the env just has to offer the second group.
4. **Perception-error DR** — GatePoseNet's measured error distribution
   (median 0.56 m visible / 0.91 m blind-frame), block dropout at the observed
   miss rate, 30 Hz vision vs 100 Hz control, 1–3 step latency; camera-tilt
   DR ±2–3° (plan §4.4, audit §4.3).
5. **`GaussianPolicy106B_GRU`** — recurrent actor (GRU-128) + skrl memory
   plumbing; non-negotiable for the blind final metres (plan §4.1, §4.3).
6. **Q2 reward terms** — `gate_in_view` and impulse-shaped collision on top of
   the untouched 106B scheme (plan §4.7).

**Signals:** the vision policy's `gate_passed` should approach the state
teacher's on the same track; the gap is the price of partial observability,
and perception-DR width is the lever that trades it against sim2real
robustness.
