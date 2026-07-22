# Repo audit — `isaac_drone_racer_private` @ `61358b4` (2026-07-21)

Scope: full read of `tasks/`, `model/`, `utils/`, `dynamics/`, `scripts/`,
`assets/`, `tests/`, `Makefile`, plus cross-checks against
`isaac_drone_racer_public`, `perception-model-training`, `isaac-gsplat-map`,
`system-id`, and `aigp-isaacsim-training-code-q1`.

Brief asked three questions: (1) vision training scripts, (2) domain
randomization, (3) a principled control-policy pipeline — plus whether to
integrate `isaac_drone_racer_public`.

---

## Verdict up front

* **Vision: nothing exists yet.** Every registered environment nulls
  `tiled_camera`. No env has a keypoint observation term wired. No recurrent
  policy. No perception-noise model. The Q2 plan (`docs/q2_vision_plan.md` §4)
  is written but zero of it is code.
* **Domain randomization: one of two layers is live; the other is dead code**,
  and the layer that matters most for Q2 (perception/observation DR) doesn't
  exist.
* **Control pipeline: the machinery is good, the plant it trains against is
  wrong by ~3x on both authority axes.** This is the single highest-severity
  finding and it invalidates policy-level tuning until fixed.
* **`isaac_drone_racer_public`: nothing worth integrating.** Details in §5.
* **Cross-repo: three sibling repos have finished artifacts this repo should be
  consuming and isn't.** Details in §6.

---

## 1. Inventory (what is actually here)

~9.7k LOC of first-party Python.

| Area | Files | State |
|---|---|---|
| Env/MDP | `tasks/drone_racer/mdp/{observations,rewards,commands,ctbr_actions,events,terminations,actions}.py` | Mature; 106B port is faithful and well-documented |
| Env configs | 9 in `env_cfgs/`, 14 gym registrations | Only `qualifier1_106b` + `dronerace_13gate` are current; the 5 `a2rl_v*` configs are legacy |
| Tracks | 9 YAMLs in `tasks/drone_racer/tracks/` | Q1 6-gate + 13-gate loop are the live ones |
| RL | `model/skrl/` — `train.py`, `runner_106b.py`, `models_106b.py`, `decoupled_ppo.py`, `train_curriculum.py`, `import_q1_npz.py`, `export_policy_npz.py`, `eval_gates.py` | Best-engineered part of the repo |
| Alt learners | `model/rsl_rl/`, `model/dreamer_v3/` | Present, unused by the Q1/Q2 line |
| Perception tooling | `utils/gate_keypoint_projector.py`, `scripts/record_gate_detection_data.py` | Offline dataset generation only — not in any training loop |
| Assets | 5"/7"/9" drone family (`assets/drone_physics.py`, `generate_drone_family_usd.py`), 8 gate USDs, hangar floor textures | Good |
| Tests | 10 files, all `utils/` + `dynamics/` + Makefile smoke | See §4.5 |

---

## 2. P0 — the training plant does not match the deployment plant

`tasks/drone_racer/mdp/ctbr_actions.py:343-345`:

```python
max_body_rates: tuple = (3.0, 3.0, 3.0)   # 172 deg/s
thrust_to_weight_max: float = 1.61
```

These are inherited from the PX4 Iris quadrotor via the 106B port. The
`system-id` repo (`c13f5b7`, README) documents what the DCL simulator actually
does, established from Q1 flight logs:

* the sim realizes **~2.4x** the commanded body rate — the CTBR setpoint is not
  in the units the training plant assumes;
* delivered thrust is **affine**, `T/W ≈ 4.88·cmd − 0.25`, envelope reaching
  **T/W ≈ 4.6** against the training plant's 1.61;
* at 12–14 m/s, minimum throttle still delivered ~0.83 T/W where the static fit
  predicted 0.48 — **2x more lift than the policy expected**, and the
  documented cause of the policy flying high over the steep descent gates.

Consequences that follow directly:

1. Every policy trained today learns to command against an actuator ~3x weaker
   than the one it will fly. It will systematically under-command.
2. The per-gate `z_trim` aim-trims added in `1f5973d`
   (`observations.py:220-267`) are compensating for a plant error, not a
   perception or reward error. They are a patch over §2's root cause and should
   be expected to disappear once the plant is corrected.
3. The Q1-descent "doesn't learn" symptom analysed in
   `q2_vision_plan.md` §A3 as a *reward-farming* problem has a competing
   explanation that was not considered: with T/W 1.61 and 172 °/s, the
   descending track may be near the edge of what the modelled vehicle can fly
   at all. Fix the plant before spending more runs on reward surgery.

`RateControlActionCfg`'s DR ranges are also centered on the wrong nominal —
`dr_t2w_scale=(0.9, 1.1)` around 1.61 never touches 4.6, so no amount of DR
rescues this.

**Action:** run `system-id`'s `fit_all.py` against a live Q1 sim, emit
`plant.yaml`, and re-center `RateControlActionCfg` + every `dr_*` range on the
identified values. This is the prerequisite for everything else.

---

## 3. P0 — there is no vision path

The Q2 policy design in `docs/q2_vision_plan.md` §4 is sound and detailed. None
of it is implemented. Specifically:

| Plan item | Code state |
|---|---|
| Virtual pinhole camera at Q2 intrinsics, no renderer (§4.2) | **absent.** `target_gate_keypoints_2d` (`observations.py:428`) requires a live `tiled_camera`, which `_post_init_106b` sets to `None` (`qualifier1_106b.py:332`). No `*_virtual` variant exists. |
| Keypoint observation block in the policy group | **absent.** `ObservationsCfg.PolicyCfg` is the 27-dim state vector only. |
| Privileged `critic` observation group (§4.2) | **absent from every env cfg.** `DecoupledActorCriticPPO` runs separate actor/critic optimizers, so the asymmetric-AC plumbing is half-built: the algorithm supports it, the environment never offers a second obs group. |
| `GaussianPolicy106B_GRU` + skrl recurrent memory (§4.3) | **absent.** `models_106b.py` has exactly two classes, both feed-forward MLPs. |
| GatePoseNet-shaped observation noise / dropout / 30 Hz-vs-100 Hz latency (§4.4) | **absent.** Only `Gnoise(std=0.05/0.02)` on state terms. |
| `gate_in_view` reward, impulse-shaped collision (§4.7) | **absent** from `mdp/rewards.py`. |

What *does* exist for vision is offline-only:
`utils/gate_keypoint_projector.py` (pure NumPy, COCO/YOLO export) and
`scripts/record_gate_detection_data.py` (renders frames, projects keypoints,
writes datasets). Both feed `perception-model-training`, neither is reachable
from an RL rollout.

Note the recorder's default task is `Isaac-Drone-Racer-A2RL-full-Play-v5` — a
legacy A2RL config with the old sensor, not the Q2 camera model.

---

## 4. Domain randomization

### 4.1 Layer-B rigid-body DR is dead code

`qualifier1_106b.py:168-199` defines `randomize_mass`, `randomize_com`, and
`wind_push` with a 25-line docstring justifying them. Then:

* the **training** branch (`_post_init_106b:389-392`) sets all three to `None`;
* the **play/noDR** branch (`_disable_dynamics_dr:317-319`) sets all three to
  `None`.

There is no third branch. **Mass, CoM and wind randomization are inactive in
every registered environment.** They were disabled by `0f40529`'s "winning
recipe used Layer-A CTBR plant DR only" decision, and the config was left in
place. Either delete them or add a variant that uses them — as written they
read as active DR to anyone skimming the config, which is exactly the kind of
false confidence an audit should catch.

### 4.2 `randomize_body` is a no-op at its default

`randomize_drone_body_physics` with `scale_range=(1.45, 1.45)`
(`qualifier1_106b.py:156`) re-asserts the same seven-inch plant every reset.
It only becomes real DR when `train_curriculum.py` overrides it per stage
(`(1.30,1.60)` → `(1.00,1.86)`). So on a bare `make train`, the *only* live DR
is Layer-A CTBR — 8 parameters, all centered on the wrong plant (§2).

### 4.3 What Q2 actually needs and has none of

Ranked by expected value for the Q2 policy:

1. **Perception-error DR.** GatePoseNet's measured error distribution (median
   0.56 m visible / 0.91 m blind-frame per the plan doc) injected as
   observation noise, plus whole-block dropout at the observed miss rate, plus
   30 Hz vision against a 100 Hz control loop, plus 1–3 step latency. The plan
   correctly calls this "the single highest-leverage sim2real lever." Not
   started.
2. **Camera-extrinsic DR.** Tilt was just corrected 30° → 20°
   (`perception-model-training@819dbd5`); it should be randomized ±2–3°, not
   fixed, since it was wrong once already.
3. **Track-geometry DR.** `track_generator.generate_procedural_track` exists
   and `train_curriculum.py` stage 3 uses it — this one is genuinely in place.
4. **Visual DR** (lighting, HDRI backgrounds, gate texture/albedo). Only
   relevant to the perception model, which is trained in a different repo. Not
   needed here given the "never train RL on pixels" decision (plan §4.2) —
   correctly out of scope.

---

## 5. `isaac_drone_racer_public` — nothing to integrate

Fetched all branches (2026-07-21). Newest work is `origin/rohan/build` @
`f1203e0` (2026-07-16), *"updated track, included a2rl specific gate usd,
updated drone camera using spec, projecting gate keypoints onto image plane,
and random backgrounds"*. Contents, checked file by file against this repo:

| Public change | Superseded here by |
|---|---|
| Keypoint reprojection in `scripts/rl/play.py` (inline, debug-grade, single-env, hardcoded 4 midplane corners) | `utils/gate_keypoint_projector.py` (395 LOC, 8 keypoints, batched, COCO/YOLO export) and `mdp/observations.py::target_gate_keypoints_2d` |
| `assets/gate/gate_a2rl.usd`, `gate_rebuilt*.usd` | `assets/gate/gate_a2rl.usd` already present; `assets/gate/grand_prix_gate.usda` is the current gate |
| `build_gate.py`, `change_gate_dims.py`, `fix_usd.py`, `analyze_usd.py` (repo-root scratch scripts) | `scripts/make_grand_prix_gate.py` |
| `drone_racer_a2rl_cfg_v6.py` (13-gate A2RL, five-inch drone, old obs) | `env_cfgs/dronerace_13gate.py` on the 106B MDP |
| "Random backgrounds" | Actually a single hardcoded `bg_file = "park_music_stage_4k.exr"` dome light, not randomization |
| Camera spec fix | Public uses `fu=286.1, fv=379.7, cu=298.7, cv=259.95` @ 640×480 — the **old A2RL fisheye**, not Q2's `fx=fy=320, cx=320, cy=180` @ 640×360 |

The public tree also still uses the pre-restructure layout (`scripts/rl/`,
flat `tasks/drone_racer/*_cfg.py`), so merging would mean un-doing this repo's
reorganization. **Recommendation: do not merge. Close the loop by noting the
private repo supersedes `rohan/build`.**

The one non-code item worth lifting is the *idea* of an HDRI dome-light
background asset — and only for perception dataset generation, where
`sam3-autolabeler-private` already covers it.

### 2026-07-21 addendum — verdict revised: rohan's work IS being integrated

By user direction the "nothing to integrate" call above was reversed for four
items, ported onto this repo's structure (not merged from the public tree):

* **A2RL gate asset** — `assets/gate/gate_a2rl_rebuilt.usd` +
  `assets/gate/textures/a2rl_gate.png`, rebuilt from `rohan/build`'s gate work.
* **v6 13-gate A2RL track** — `tracks/a2rl_v6_13gate.yaml` +
  `env_cfgs/a2rl_13gate.py`, registered as
  `Isaac-Drone-Racer-A2RL-13gate-v8` / `-Play-v8` on the 106B MDP.
* **Camera calibration** — `assets/cameras.py` carries rohan's A2RL fisheye
  calibration verbatim (`A2RL_CAMERA`) alongside the Q2 spec (`AIGP_CAMERA`);
  `scripts/record_gate_detection_data.py` now projects with explicit
  intrinsics from it.
* **A2RL/AIGP vehicle split** — A2RL (7" racing quad) and AIGP (Neros
  hardware) are treated as separate, independently tunable vehicles: separate
  camera specs, separate track lines, per-vehicle plant data under
  `assets/drone_params/`.

The layout judgment stands: the public tree itself was not merged, and its
pre-restructure layout remains superseded.

---

## 6. Sibling repos have finished artifacts this repo isn't consuming

Three things are done elsewhere and are blocked only on a wire-up here:

1. **`isaac-gsplat-map` @ `dc6c324` has a validated metric Q2 gate map.**
   `perception-model-training@8b196e1` records **16 Q2 gates (idx 0–16, 13
   unrecovered)** and 12 Q1 gates from the authoritative COLMAP reconstruction,
   with artifacts at `gsplat-maps/recon_q2/*_gates_*.json` and
   `recon_q2/q2_gates.usd`. `q2_vision_plan.md` §4.5 lists track reconstruction
   as future work — **it is largely complete.** What's missing is the last
   step: emit `tasks/drone_racer/tracks/q2_16gate.yaml` in this repo's schema
   and register an env. `gsplat_map/usd/assemble.py:32` already anticipates
   this ("generators (e.g. isaac_drone_racer track YAMLs)").
2. **`system-id` @ `c13f5b7`** is a complete identification pipeline (35 tests,
   synthetic validation, `plant.yaml` output) whose stated deliverable is "a
   small set of numbers … written into `isaac_drone_racer_private`'s
   `RateControlActionCfg` and its domain-randomization ranges." See §2.
3. **`perception-model-training` @ `8b196e1`** has GatePoseNet v7 validated with
   published error statistics — the numbers needed to build §4.3.1's
   perception-noise DR.

---

## 7. Correctness defects

| # | Location | Issue |
|---|---|---|
| 1 | `utils/gate_keypoint_projector.py:359`, `tasks/drone_racer/mdp/observations.py:499` | `v = height − (fy·Y/Z + cy)`. Correct for a Y-up camera is `v = cy − fy·Y/Z`. These agree **only when `cy == height/2`**. Harmless for Q2 (`cy=180=360/2`) but silently wrong for any off-centre principal point — and the *public* repo's camera has `cv=259.95 ≠ 240`, so the bug is not hypothetical in this lineage. |
| 2 | `utils/gate_keypoint_projector.py:76-82` | `_pinhole_K` hardcodes `cx=w/2, cy=h/2`, so the fallback intrinsics can never express an off-centre principal point at all. Same root cause as #1. |
| 3 | `utils/gate_keypoint_projector.py:99-101` | Defaults are 1000×1000 / 90° HFoV — the retired fisheye sensor. Q2 is 640×360 / `fx=fy=320`. Any caller that forgets to override gets silently wrong pixels. |
| 4 | `scripts/record_gate_detection_data.py:71` | Default `--task` is the legacy `A2RL-full-Play-v5`, not a Q2-spec camera config. |
| 5 | `AGENTS.md` (untracked) | Header reads **"Agent guidelines — isaac-gsplat-map"**. Wrong repo's file, copied in. |

---

## 8. Hygiene

* **`AGENTS.md` is untracked and belongs to another repo** (§7.5). Either retitle
  it for this repo and commit it, or delete it.
* **gsplat coupling to extract** (per 2026-07-21 direction): `model/skrl/viser_publish.py`
  is a `gymnasium.Wrapper` that writes drone poses to a shared-memory bus read
  by `gsplat_map.viser_viz`. It imports `gsplat_map.live_bus` and documents a
  `PYTHONPATH=…/isaac-gsplat-map` requirement. The writer side belongs in
  `isaac-gsplat-map` next to `live_bus.py`; this repo should be left with, at
  most, the two-line opt-in call site in `model/skrl/train.py:186`.
  These are the only two gsplat touchpoints in the tree — no other file
  references gsplat/splat/nerfstudio.
* **Legacy surface.** 5 of 9 env configs (`a2rl_v1`–`v5`) and 10 of 14 gym
  registrations are pre-106B and unreachable from the Q1/Q2 line. `model/rsl_rl/`
  and `model/dreamer_v3/` likewise. Per `AGENTS.md` principle 8 ("there is
  always one version of the code"), these should go.
* **Test coverage is inverted.** All 10 test files cover `utils/`, `dynamics/`
  and Makefile smoke. **Zero tests cover `tasks/drone_racer/` or `model/skrl/`**
  — the 9.7k LOC where the actual bugs live. `gate_keypoint_projector.py` is
  pure NumPy with no Isaac dependency and would have caught defects #1–#3 with
  a ten-line test. The frame conventions in `observations.py`
  (column-major rotmat, gate-frame transforms, keypoint→body) are all pure
  tensor math and testable against hand-computed cases without launching Isaac Sim.

---

## 9. Stale claims in `docs/q2_vision_plan.md`

The plan was written 2026-07-21 and is already out of date on three points:

* **§1 "Open discrepancy — camera tilt" is settled.** `perception-model-training@819dbd5`
  set `tilt_deg_sim: 20.0` ("CORRECTED 2026-07-21 from 30") per VADR-TS-003.
  Remove the caveat; 20° is the number.
* **§4.5 track reconstruction is mostly done.** See §6.1 above — 16 Q2 gates are
  reconstructed and metric.
* **§4.3 "Plant limits are a top-priority unknown"** understates it. They are
  not unknown; they are known-wrong by ~3x and quantified in `system-id`. See §2.

---

## 10. Recommended work order

**Now — unblock and correct the foundation**
1. Reboot to clear the 570/580 driver mismatch (`q2_vision_plan.md` §2); run
   `scratchpad/verify_gates.py`.
2. Run `system-id` against a live Q1 sim; write the identified plant into
   `RateControlActionCfg` and re-center every `dr_*` range on it. **Do not tune
   rewards before this lands.**
3. Fix the `v`-sign and intrinsics defaults (§7.1–7.3); add unit tests for them.
4. Repo hygiene: fix/commit `AGENTS.md`, move `viser_publish.py` to
   `isaac-gsplat-map`, delete the `a2rl_v1`–`v5` configs and their registrations.

**Next — Q2 environment**
5. `target_gate_keypoints_2d_virtual(tilt_deg, fx, fy, cx, cy, w, h)` — no
   sensor, no renderer.
6. Emit `tracks/q2_16gate.yaml` from `isaac-gsplat-map`'s reconstruction; register
   `Isaac-Drone-Racer-Q2-v8`.
7. Two-group observation config: deployable `policy` (keypoints + IMU + action +
   gate index) and privileged `critic` — this finally uses the decoupled PPO
   that's already built.
8. Perception-error DR term parameterized from GatePoseNet's measured
   distribution; camera-tilt DR ±3°.
9. `GaussianPolicy106B_GRU` + skrl recurrent memory plumbing.
10. `gate_in_view` and impulse-shaped collision rewards.

**Then — decide the Layer-B DR question**
11. Either delete `randomize_mass`/`randomize_com`/`wind_push` or add an env
    variant that actually enables them and A/B it. Do not leave dead config.

---

## Addendum — 2026-07-21 (post-audit restructure)

The flat layout audited above was restructured the same day (branch
`q2-stack-rebuild`):

* **Single package.** `tasks/`, `model/`, `utils/`, `dynamics/`, `assets/`,
  `scripts/`, and `ros_bridge/` were merged into one importable `drone_racer`
  package: `drone_racer/{envs,mdp,tracks,dynamics,assets,rl,ros,tools,utils}`.
  `tasks/drone_racer/env_cfgs/*` flattened into `drone_racer/envs/`;
  `model/skrl/` is now `drone_racer/rl/skrl/`.
* **rsl-rl re-added** (`rsl-rl-lib` in `setup.sh`) as the Q2 GRU/recurrent
  training path alongside the skrl 106B stack.
* **`checkpoints/` at top level** (was `model/checkpoints/`): tracked `.npz`
  warm starts; local `.pt` weights kept out by its own `.gitignore`.
* **`vendor/` toolchain**: `setup.sh` builds Isaac Sim 5.1.0 + IsaacLab v2.3.1
  (editable checkout at `vendor/IsaacLab/`) + the `vendor/env_isaaclab5/` venv;
  everything under `vendor/` is gitignored and rebuildable.

Paths named earlier in this document refer to the pre-restructure layout.
