# Q2 — Racing an Unknown Track Without State Telemetry

Design + training plan for AI Grand Prix **Virtual Qualifier Round 2**.
Sources read for this document:

* `VADR-TS-003` Issue 00.03 (2026-06-24) — the Q2 technical spec.
* `ai-grand-prix-simulation-qualifier-2/PyAIPilotExample/` — the reference client
  (`mavlink_rx.py`, `vision_rx.py`, `controller.py`, `main.py`, `timesync.py`).
* `aigp-isaacsim-training-code-q1` — the 106B/omni_drones stack whose reward
  produced the working Q1 policy.
* This repo's `drone_racer/` (106B port) and
  `perception-model-training/` (GateNet / GatePoseNet).

---

## 1. What Q2 actually gives us

`mavlink_rx.py` is the authority — the spec's message table is stale. Q2
**nulls** what Q1 relied on.

| Channel | Q2 status | Content |
|---|---|---|
| `ATTITUDE` | **disabled** | — |
| `LOCAL_POSITION_NED` | **disabled** | — |
| `ODOMETRY` | **disabled** | — |
| Track data / `GATE_INFO` | **nulled** | only `num_gates` survives; poses/sizes zeroed |
| `HIGHRES_IMU` | available | body accel (specific force) + gyro |
| `ACTUATOR_OUTPUT_STATUS` | available | 4 motor outputs (action echo) |
| `COLLISION` | available | id 1001 gate / 1002 environment, threat level, impulse (kg·m/s) |
| `ENCAPSULATED_DATA` id 1 | available | `sim_boot_time_ms`, `race_start_*`, **`active_gate_index`**, `last_gate_race_time` |
| `HEARTBEAT` / `TIMESYNC` | available | arming, clock sync |
| FPV vision, UDP :5600 | available | JPEG, 640×360, 30 Hz, `sim_time_ns` per frame |

**Control (client → sim):** `SET_ATTITUDE_TARGET` (body rates rad/s +
normalized collective thrust 0–1), `SET_POSITION_TARGET_LOCAL_NED`,
`SET_ACTUATOR_CONTROL_TARGET`. Command rate < 100 Hz. Physics 120 Hz.

**Camera model** (spec §3.8): 640×360, `fx=fy=320`, `cx,cy=(320,180)`, pinhole,
no distortion, boresight tilted **20° up** from body +x. Body↔IMU is identity.

> The spec's "VFoV = 90°" is **mislabeled**. `fx=320` over 640 px gives
> **HFoV = 90°**; the true **VFoV is 58.7°**. Use the intrinsics.

> **Open discrepancy — camera tilt.** `perception-model-training/configs/gate_aigp.yaml`
> sets `tilt_deg_sim: 30.0` ("team decision 2026-07-11; the document's reference
> lists 20"), citing VADR-TS-**002** 00.02. The newer VADR-TS-**003** 00.03
> (2026-06-24) says **20°**. 10° is a large error at 58.7° VFoV — it must be
> settled empirically from a training flight before any dataset or policy is
> committed. Everything below assumes 20° and is parameterized on it.

### Two facts that shape the whole strategy

1. **Unlimited attempts + a Training-flight mode** (spec §9.2/§9.4). The track
   is *unknown*, not *unknowable*. It is deterministic and identical for all
   teams (§3.5). We fly it, reconstruct it, then overfit to it.
2. **`active_gate_index` is still published.** We always know which gate is the
   target — a free, exact index into a reconstructed map. No visual place
   recognition needed.

---

## 2. Blockers (as of 2026-07-21)

* **Isaac Sim cannot start on this box — needs a reboot, nothing more.**
  Root cause: an `apt upgrade` on **2026-07-21** installed
  `nvidia-driver-580` (580.159.03) *and* kernel `6.8.0-134` while the machine
  was running kernel `6.8.0-124` with the **570.211.01** module already loaded
  (refcount 221 — the display stack holds it, so it cannot be swapped live).
  Userspace is now 580, the loaded module is still 570 →
  `NVML_ERROR_LIB_RM_VERSION_MISMATCH`, and Vulkan device creation fails with
  `gpu.foundation.plugin: No device could be created`, so `kit` exits before the
  scene builds. CUDA *compute* still works (torch allocates on `cuda:0`), which
  is why this looks like a partial failure. This is why the box ran Isaac fine
  on 2026-07-18 and does not today — no repo change is involved.

  `dkms status` shows nvidia **580.159.03 built for both 6.8.0-124 and
  6.8.0-134**, and 570 is built for neither, so a reboot lands on a consistent
  580/580 stack either way:

  ```bash
  sudo reboot
  # after: both must read 580.159.03
  nvidia-smi --query-gpu=name,driver_version --format=csv
  cat /proc/driver/nvidia/version
  ```

  To stop a future `apt upgrade` doing this mid-project:

  ```bash
  sudo apt-mark hold nvidia-driver-580 nvidia-dkms-580 nvidia-utils-580
  ```

  Until the reboot, gate spawning cannot be verified in-sim.
* Non-interactive runs need `OMNI_KIT_ACCEPT_EULA=YES`.
* `ai-grand-prix-simulation-qualifier-2/STATUS.md` item 10: the Q2 interface has
  **never been probed against a live sim** on this box. Every claim in §1 is
  read from the client source, not observed. The `AIGP_3379` payload here is a
  symlink to the **Q1** build (3364).

Verification script staged (runs as soon as the driver is fixed):
`scratchpad/verify_gates.py` — dumps gate link poses/centres/yaw, keypoint
extents, drone spawn pose, and projects gate 1 through the Q2 camera model.

---

## 3. Part A — stabilize the Q1 approach first

Current honest state (commit `0f40529`): the port is verified correct enough
that `q1_policy` threads gate 1 at 100 % from the pad, but **from-scratch
training on the 6-gate descent still learns nothing** (~0 gates at 130k steps).

### A1. Reproduce the known-good result before touching anything else

`q1_policy.npz` was trained on the **13-gate flat loop**, never on the descent.
So there is no evidence the port can learn *anything* from scratch. Train
`Isaac-Drone-Racer-13gate-v7` from scratch. If it completes the loop, the port
is validated end-to-end and the descent failure is a task problem. If it
doesn't, the bug is in the port and you now have a reference to bisect against.
This is the cheapest high-information experiment available.

### A2. Reward divergences from the recipe that worked

Compared `drone_racer/envs/qualifier1_106b.py::RewardsCfg` against
`aigp-isaacsim-training-code-q1/omni_drones/envs/drone_race/drone_race.py`
(lines 1460–1590) + `cfg/task/DroneRace.yaml`:

| term | 106B (worked) | port | verdict |
|---|---|---|---|
| alignment | `scale * cos.clamp_min(0)`, **no speed gate**, scale 0.1 | `alignment_speed_gated(speed_gate=2.0)`, scale 0.05 | **divergent** — an invented term at half scale |
| upright | 0.02 | 0.01 | divergent (2×) |
| crash | 1.5 | 2.0 | divergent |
| gate bonus | `(gate_idx + track_completed).clamp_min(1)` | `gates_passed_count.clamp_min(1)` | **equivalent** (verified: count reaches 6 on the final gate) |
| pass window | `0.85 × half_opening` = 0.638 m | full `0.75` m | port is more permissive |
| pass validity | requires clearing `exit_margin` 0.5 m, cancellable | credited on the plane-cross step | port has no exit/cancel logic |
| progress / spin / effort / backtrack / stall | — | — | match |

Recommendation: restore the four divergent scales to the 106B values as the
baseline (the speed gate is a plausible *improvement*, but you cannot debug a
non-learning port while also A/B-ing an invention). Keep it as a flag.

### A3. Why the descent doesn't learn — and the fix

Track geometry (`tracks/qualifier1_6gate.yaml`): all six gates at yaw −π, legs
23–39 m long, lateral jinks of only 2–6 m, descending 26 m total. **Flying
straight down −y collects nearly all of the progress reward while threading
almost nothing.** That is the progress-farming optimum, and it is a property of
the track, not of the code.

Three levers, in order of expected value:

1. **Reverse curriculum on the start gate.** The port swung from
   `randomise_start=True` (spawn at a random gate — "never teaches the coherent
   descent line") to a fixed pad (doesn't learn at all). The standard middle
   ground: sample start gate *k*, require completing **the rest of the track**,
   and anneal the distribution of *k* toward 0 as gate-completion rate rises.
   The final policy is trained almost entirely from the pad, so the coherent
   line is preserved, but early learning gets short horizons.
2. **Gate the progress reward on the corridor.** Only pay `progress` while the
   drone is inside a cone toward the gate opening (or scale it by the
   alignment). Removes the farming path without the exploration cliff that
   re-enabling `gate_missed` caused (documented in `1f5973d`: −10 made near-gate
   flight expected-negative under σ≈0.44 exploration noise).
3. **Re-enable `gate_missed` late**, once gate-passage rate is non-zero — as a
   fine-tune term, not a from-scratch term.

### A4. Gate spawning — verify, don't assume

`_gate_center_w` anchors at the prim **link origin + `gate_center_z_offset`**
(1.36 m for the grand-prix asset), which `1f5973d` introduced to replace COM
anchoring after the a2rl COM was found ~1.25 m below its opening. The Q1 YAML
stores `pos` as the frame bottom-middle and gate 1's centre should land at
z = 27.032 + 1.36 = **28.392 m** — the same as `robot_init_pos[2]`, i.e. the pad
is exactly level with gate 1. `verify_gates.py` asserts this. **Unverified in
sim until the driver is fixed.**

---

## 4. Part B — the Q2 policy

### 4.1 The camera tilt is the central design constraint

Pure geometry (`scratchpad/cam_geom.py`), Q1 track, half-VFoV = 29.4°:

| leg | length | drop | slope |
|---|---|---|---|
| pad→g1 | 23.3 m | 0.0 m | 0.0° |
| g1→g2 | 24.2 m | 5.1 m | 12.1° |
| g2→g3 | 29.2 m | 8.6 m | **17.1°** |
| g3→g4 | 39.0 m | 10.9 m | **16.2°** |
| g4→g5 | 24.4 m | 0.8 m | 1.9° |
| g5→g6 | 24.0 m | 0.6 m | 1.5° |

Elevation of the target gate in the camera frame, flying the leg on-line:

| body pitch | boresight vs horizon | g1 | g2 | g3 | g4 | g5 | g6 |
|---|---|---|---|---|---|---|---|
| 0° (level) | +20° | −20° | **−32°✗** | **−37°✗** | **−36°✗** | −22° | −22° |
| −15° | +5° | −5° | −17° | −22° | −21° | −7° | −7° |
| −30° | −10° | +10° | −2° | −7° | −6° | +8° | +9° |

**Flying level, the camera cannot see gates 2, 3 or 4 at all.** The 20° up-tilt
plus a 17° descent puts them 37° below boresight against a 29.4° limit. The
usable window is roughly **body pitch −12° to −25°** — which is also the
attitude for forward acceleration, so it is achievable, but it is a hard
coupling between attitude and perception that must be *in the reward*, not
hoped for.

Apparent size of the 1.5 m opening: 20.6 px at the pad (23 m), 24 px at 20 m,
48 px at 10 m, 8 px at 60 m. Detection is comfortable inside ~30 m and
marginal beyond 40 m.

Corollary: in the last ~3–5 m the gate leaves the frame entirely. **The policy
must complete every pass blind.** This is not optional — it forces memory.

### 4.2 Observations — do *not* train on pixels

`perception-model-training/gateposenet` already produces, per 30 Hz frame, in
the **camera optical frame**: 4 ring corners + in-frame flags, image centre,
**metric position (3)**, **6-D rotation → `R_cam_gate`**, visibility logit.
That output block is — modulo one known rotation — *exactly* the Q1 policy's
`gate_rpos_b` + `gate_rotmat_2col`.

So: **RL trains on analytically projected keypoints and GatePoseNet-shaped
noise, never on rendered images.** No `tiled_camera` in the RL scene, no
renderer in the loop, millions of steps/s preserved. Rendering is confined to
perception training (already handled by `sam3-autolabeler-private`).

Two obs groups on one env:

**`policy` (deployable, actor):**

| block | dim | deployment source |
|---|---|---|
| gate keypoints, target gate: (u, v, vis) × 8 | 24 | GatePoseNet corners (+ inner square derived from the known 1.5/2.7 ratio) |
| gate relative position, body frame | 3 | GatePoseNet position, camera→body by the tilt rotation |
| gate rotation, 2 columns | 6 | GatePoseNet `R_cam_gate` |
| body rates | 3 | `HIGHRES_IMU` gyro |
| specific force (a − g), body | 3 | `HIGHRES_IMU` accel — *implicitly encodes gravity direction*, which is how attitude stays observable without `ATTITUDE` |
| previous action | 4 | own command / `ACTUATOR_OUTPUT_STATUS` |
| gate index (normalized) + since-last-gate time | 2 | race-status `ENCAPSULATED_DATA` |
| estimated velocity, body | 3 | EKF (§4.4) — mask to zero for the pure-visual-servo variant |

**`critic` (privileged):** the full 27-dim Q1 vector + true gate map + true
velocity. Asymmetric actor-critic is what makes PPO tractable under partial
observability, and `DecoupledActorCriticPPO` already runs separate
actor/critic optimizers, so the plumbing exists.

### 4.3 Policy structure

* **Core: GRU(128)** over a 3–5 frame stack. Non-negotiable, for the blind
  final metres (§4.1) and the ~1 s inter-gate gaps where nothing is visible.
  `models_106b.py` needs a recurrent sibling (`GaussianPolicy106B_GRU`) —
  skrl supports RNN models but the memory/sequence plumbing must be added.
* **Actor:** keypoint block → shared per-corner encoder (or flatten) → concat
  with IMU/action/index → GRU → MLP 256×2 → 4 actions. Keep the 106B
  `Linear → act → LayerNorm` ordering and state-independent learned log-std so
  `import_q1_npz.py` stays usable for warm-starting the non-recurrent trunk.
* **Critic:** MLP 512×4 on the privileged vector, unchanged.
* **Actions: CTBR** — `[collective, ωx, ωy, ωz]`, mapping 1:1 onto
  `SET_ATTITUDE_TARGET` with `ATTITUDE_IGNORE`. Not motor RPM (their mixer is
  unknown), not position/velocity setpoints (those route through the sim's
  hidden estimator and cap aggression).

> **Plant limits are a top-priority unknown.** `RateControlActionCfg` uses
> `max_body_rates = (3,3,3) rad/s` (≈172 °/s) and `thrust_to_weight_max = 1.61`,
> inherited from the Iris model. Those are *slow* for a racer. If the DCL
> vehicle has, say, T/W 4 and 800 °/s, a policy trained at 1.61/172 will
> massively under-command. **System-ID from training flights is mandatory:**
> command rate/thrust chirps, log `HIGHRES_IMU` gyro + `ACTUATOR_OUTPUT_STATUS`,
> fit the inner-loop response, and set the CTBR config (and the `dr_rate_gain_scale` /
> `dr_tau_*` / `dr_action_latency` DR ranges) around the identified plant.

### 4.4 The estimator (the sim2real interface)

The policy needs velocity and attitude that Q2 refuses to publish.

* **Attitude:** gyro integration + accelerometer gravity correction
  (complementary or ESKF). Drift-bounded because specific force pins the
  vertical.
* **Velocity + position:** IMU propagation, corrected whenever a gate is
  visible. A gate is a **known-size** planar target (2.7 m outer / 1.5 m inner),
  so GatePoseNet's metric position — or PnP on the 8 keypoints — is a fully
  scaled 6-DoF fix. No scale ambiguity, no VIO initialization problem.
* **Global localization:** `active_gate_index` names which map gate you are
  looking at. After track reconstruction (§4.5), one gate observation gives an
  absolute pose.

Train the policy **against the estimator's error distribution**, not against
truth. GatePoseNet already reports measured errors — median position error
**0.56 m visible / 0.91 m blind-frame**. Inject exactly that (plus dropout of
the whole vision block at the observed miss rate, plus 30 Hz vision against a
100 Hz control loop, plus 1–3 step latency) as observation noise in the env.
This is the single highest-leverage sim2real lever available.

### 4.5 Track reconstruction — the "overfit" half

1. Fly conservative **Training** flights with the visual-servo policy (§4.6a).
2. Log keypoints + IMU + `active_gate_index` + timestamps.
3. Offline: pose-graph / bundle adjustment over gate observations keyed by
   `active_gate_index` → metric gate map (position + yaw per gate).
4. Emit a `tracks/q2_<n>gate.yaml` in this repo's existing schema and register
   an env — the toolchain (`drone_racer/tools/convert_track.py`,
   `drone_racer/tools/export_track_config.py`, `build_scene_cfg`) already exists.
5. Retrain the time-optimal policy on the reconstructed track.

`num_gates` from track data tells you how many to expect, so you know when the
map is complete.

### 4.6 Two policies, one env

**(a) Visual-servo policy — track-agnostic.** Procedural tracks
(`track_generator.generate_procedural_track`), heavy geometry DR, no map: obs
carries only the current gate's perceived pose plus IMU. Purpose: fly an
unknown track safely enough to collect the reconstruction data, and act as the
fallback if reconstruction fails. Reactive, robust, not fast.

**(b) Overfit racing policy — track-specific.** Trained on the reconstructed
Q2 track with the full map available (`next_gate_pos_g` becomes meaningful),
perception supplying corrections rather than the primary signal. This is the
leaderboard entry. Warm-start it from (a).

Same env, same reward, same action space; they differ only in the track
distribution and whether the map block of the observation is populated.

### 4.7 Reward

Keep the 106B scheme verbatim (progress clamped ±1, gate bonus × gate index,
upright, spin, effort, alignment, backtrack, crash, stall) — it is the only
reward in this lineage known to produce a working racing policy. Add exactly
two Q2 terms:

* **`gate_in_view`** — small positive for the target gate's keypoints being in
  frame, ramped by closing speed like `alignment_speed_gated`. Without it the
  policy will happily fly blind into gates 2–4 (§4.1). Weight it *below*
  progress: seeing the gate is instrumental, not the objective.
* **`collision_impulse`** — the `COLLISION` message carries impulse magnitude
  and threat level 1–2. Shape the crash penalty by impulse instead of a binary
  flag; a graze that keeps you racing should not cost the same as a wall hit.

Do **not** add a perception-accuracy reward. The policy does not control
perception quality; it controls where it points the camera, which is what
`gate_in_view` already prices.

---

## 5. Known code issues found while reading

* `drone_racer/utils/gate_keypoint_projector.py:359` and
  `drone_racer/mdp/observations.py:499` both compute
  `v = height - (fy*Y/Z + cy)`. Correct for a Y-up camera is
  `v = cy - fy*Y/Z`. The two agree **only when `cy == height/2`**. Q2 has
  `cy = 180 = 360/2`, so it is harmless *for Q2* — but it silently breaks for
  any off-centre principal point. Fix it before it bites.
* `GateKeypointProjector` defaults to 1000×1000 / 90° HFoV (the old fisheye
  sensor). Q2 needs 640×360, `fx=fy=320` — pass them explicitly.
* `target_gate_keypoints_2d` requires a live `tiled_camera` in the scene. Per
  §4.2 we want a **virtual** camera: a fixed body-mounted pinhole at the spec
  intrinsics with the 20° tilt, no sensor and no rendering. Write
  `target_gate_keypoints_2d_virtual(tilt_deg, fx, fy, cx, cy, w, h)`.

---

## 6. Work order

**Gate 0 — unblock**
1. Reboot to clear the 570/580 driver mismatch; confirm `nvidia-smi`.
2. Run `scratchpad/verify_gates.py`; confirm gate centres, keypoint extents,
   pad↔gate-1 alignment.
3. Probe the live Q2 sim (`make probe` in the qualifier-2 repo) and record
   which channels are actually null, the true camera tilt, and the real
   camera rate/resolution. Settle the 20° vs 30° tilt question here.

**Gate 1 — Q1 stability**
4. Train `Isaac-Drone-Racer-13gate-v7` from scratch (§A1).
5. Restore the four divergent reward scales (§A2).
6. Add the reverse start-gate curriculum + corridor-gated progress (§A3);
   retrain the 6-gate descent.

**Gate 2 — Q2 env**
7. `target_gate_keypoints_2d_virtual` + the `v` sign fix (§5).
8. New env cfg: keypoint/IMU `policy` group + privileged `critic` group,
   GatePoseNet-measured noise + dropout + latency (§4.2, §4.4).
9. `GaussianPolicy106B_GRU` + skrl recurrent memory plumbing (§4.3).
10. `gate_in_view` and impulse-shaped collision rewards (§4.7).

**Gate 3 — deploy loop**
11. System-ID the DCL inner loop and re-center the CTBR config + DR (§4.3).
12. Train the visual-servo policy on procedural tracks; deploy to Training
    flights; log.
13. Reconstruct the track (§4.5); train the overfit policy; submit.
