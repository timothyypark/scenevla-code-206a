# richik-dev — live-perception pilot and PPO on the Q3 course (Costa Mesa), Q2 policies

Richik Pal, Sep 2026. Everything runs on the competition plant in IsaacLab.

**Run it:** [`RUN_PILOT_COSTA_MESA.md`](../RUN_PILOT_COSTA_MESA.md) at the repo root has one-command runs, what to expect
and what is still open.

**Update, 19 Sep: the double gate is a split-S.** The survey build had both G9 openings flown the same way, so every
planner circled each opening. The real maneuver is one split-S:

1. in through the upper opening from G8's side, heading south;
2. dive under it and turn round;
3. back out north through the lower opening.

`drone_racer/tracks/aigp_costa_mesa_2lap_splits.yaml` is `aigp_costa_mesa_2lap.yaml` with the upper opening's
direction flipped. The pilot on it, with live GateNet + VIO + randomised scene, completes 100% / 93.8% (seeds 9 / 21,
32 drones each) in 117.5 s for both laps, against ~132 s with the loops. The sections below describe the earlier
same-direction course unless they say otherwise.

## What is on this branch

| Track | Status | Where |
|---|---|---|
| Learning-free pilot with live perception, Q3 course | current | `scripts/eval_pilot.py`, this doc |
| Learning on the Q3 course: clone the pilot, then PPO | in progress | `scripts/bc_from_pilot.py`, `eval_pilot.py --bc_dump / --policy_ckpt` (DAgger), rails `drone_racer/tracks/aigp_costa_mesa_rail*.json` |
| GateNet as the live gate detector | current | `drone_racer/perception/gatenet_live.py`, `scripts/eval_gatenet.py` |
| Realistic state and sensor noise | current | `eval_pilot.py` (`--drift_model vio`, `--att/gyro/acc_noise_*`, `--rate_observer_tau_s`) |
| Q3 course: Ben's Costa Mesa survey, 2 laps | current | `drone_racer/tracks/aigp_costa_mesa*.{yaml,json}`, `drone_racer/tools/build_costa_mesa_track.py`, `drone_racer/envs/q3_physical.py` |
| Q2 policies: 19 s (model_3645) and 15 s (H7) | released | `checkpoints/q2_policies/` (Git LFS, see its README) |
| PPO with live perception in the loop | paused | `drone_racer/envs/q2_live_perception.py`, `drone_racer/mdp/observations_live.py` |
| YOLO fine-tune on stacked-gate frames | paused | `scripts/train_yolo_gate.py` |

## How the pilot works

`scripts/eval_pilot.py` plans a smooth path through every gate (approach → centre → exit) and tracks it with a
geometric controller. No learned policy is involved.

- **State.** The pilot never sees true state. It flies on a drifting estimate: a VIO + Kalman-filter error model
  with 0.05 m/s velocity error, 0.6° attitude error, 0.05 rad/s gyro noise, 0.2 m/s² accelerometer noise and
  30 ms-old state. A rate observer keeps gyro noise out of the motor commands.
- **Gate fixes.** When the camera sees the gate it is heading for, GateNet segments it and the four opening corners
  are fitted. PnP against the gate's known map pose gives a position fix, blended in with gain 0.4. The matching
  tolerance between detection and map widens the longer the drone goes without a fix, so a drifted estimate can
  re-acquire the gate.
- **View-first path.** The path keeps the gate in the camera view before the drone needs the fix:
  - the straight approach is longer after sharp turns (+3 m per 90°) and after climbs (+1 m per m);
  - the double-gate turnaround is 3.5 m out, level with the lower opening;
  - the drone slows while its heading is more than 20° off near a gate.

## Q3 course (Costa Mesa)

The course is Ben's survey `drone_racer/tracks/aigp_costa_mesa.yaml`, built from the organiser's grid-calibrated map
(provenance in `aigp_costa_mesa_SOURCE.json`). `drone_racer/tools/build_costa_mesa_track.py` turns it into
`aigp_costa_mesa_2lap.yaml`.

- **Laps and targets:** 11 physical passes plus the painted timing line per lap, twice, for 24 targets.
- **Double gate (G9, station 11):** in `aigp_costa_mesa_2lap.yaml` the upper opening is flown first and the lower
  one in the same direction, around the outside of the stacked frames. That is wrong: the real maneuver is the
  split-S in `aigp_costa_mesa_2lap_splits.yaml` (see the update at the top).
- **Timing line:** virtual, with no frame or collider. It is never used for a camera fix. The start is on the line.
- **Gate geometry:** a 1.5 m opening with its centre at 1.35 m.
- **Pillars:** the 6 pillars come from the contestant map. They were carried into Ben's frame by a best-fit alignment
  of the two maps' gate stations (mean residual 0.16 m) and are spawned with `AIGP_SPAWN_PILLARS=1`. Their size is
  assumed (r 0.25 m, h 3 m).
- **Pilot path:** 317 m. The offline replay (`scripts/replay_view.py`) puts every gate in view, including both G9
  openings, in ~145 s for the two laps.
- **RSI rail for PPO:** `aigp_costa_mesa_rail.json` (`replay_view.py --rail_out`) follows the same path at up to
  5 m/s (79.5 s).

## Run it

```bash
Q3_TRACK_YAML=aigp_costa_mesa_2lap_splits.yaml AIGP_CAM_HFOV_DEG=75 AIGP_CAM_TILT_DEG=0 AIGP_SPAWN_PILLARS=1 \
python -u scripts/eval_pilot.py --task Isaac-Drone-Racer-Q3Phys-LiveComp-Play-v1 --enable_cameras --headless \
  --num_envs 16 --seed 9 --episode_s 400 --stall_s 25 --ctrl_hz 50 --state_delay_ms 30 \
  --turn_speed 0.5 --leg_alt_m 0 --gaze_m 15 --level_approach_m 3.0 --fix_radius_m 0 \
  --gate_speed 2.5 --cruise 2.8 \
  --live_fixes --live_detector gatenet --live_fix_quality --live_fix_gates 1 --live_fix_range_m 6 \
  --fix_gain 0.4 --gatenet_thresh 0.6 --live_fix_ratio_grow 0.07 \
  --level_turn_m 3 --level_climb_k 1 --turn_out_m 3.5 --turn_z_frac 1.0 --yaw_wait 20,60,0.15 \
  --drift_model vio --vel_noise_mps 0.05 --vio_vel_tau_s 1.5 --pos_noise_m 0.45 --pos_noise_z_m 0.15 \
  --noise_tau_s 1.5 --att_noise_deg 0.6 --att_noise_bound_deg 1.7 --gyro_noise_rps 0.05 \
  --acc_noise_mps2 0.2 --rate_observer_tau_s 0.3
```

- Randomised backgrounds, lighting and gate materials: use task
  `Isaac-Drone-Racer-Q3Phys-LiveCompVisDR-Play-v1`.
- Exact state, no camera: use task `Isaac-Drone-Racer-Q3Phys-Comp-Play-v1` and drop the `--live_*` and noise flags.
- GateNet weights: `checkpoints/gatenet/gatenet_pilot.onnx` (Rohan's model, Git LFS); pass `--gatenet_model` (the
  default path is `checkpoints/local/gatenet.onnx`). `scripts/run_pilot_costa_mesa.sh` does this for you.
- `--stall_s 25`: the eval ends an attempt that makes no progress toward the next gate for this long. The G9
  upper → around → lower loop takes longer than 12 s.
- Batch job: `experiments/final_jobs/438_costa_mesa_pilot_stall25.sh` (the validation below), queued through
  `scripts/jobq`.

## Validation

**Q3 course, Ben's survey (`aigp_costa_mesa_2lap.yaml`)**

| Test | Result |
|---|---|
| Exact state, pillars on | 100% of 256 drones, 133 s for both laps |
| Live GateNet fixes, open loop | every physical gate fixed; the timing line never used |
| Live GateNet fixes + full noise, clean backgrounds (seeds 9, 21; 32 drones each) | 100%, 100% (~132 s) |
| Same, randomised backgrounds (seeds 9, 21; 32 each) | 100%, 93.8% (two strikes on the upper G9 opening) |

**Same course from the contestant PDF, 2.5 m/s gates, ~113 s for both laps**

The PDF layout has the same gate positions to within 0.6 m. G5's heading and the double-gate direction differ.

| Test | Result |
|---|---|
| Exact state, pillars on | 100% of 256 drones; route clears every pillar by ≥ 3.3 m |
| Live GateNet fixes + full noise, clean backgrounds (3 seeds × 48 drones) | 97.9–100% |
| Same, randomised backgrounds (3 seeds × 48, 2 × 32) | 87.5–100% (losses at G8 / G9-upper / G6) |
| Same, velocity error 0.07 m/s (2 seeds × 48) | 97.9–100% |
| Same, velocity error 0.10 m/s, gates at 2.0 m/s (32) | 96.9% |
| Same, gates at 3.0 m/s (32) | 100%, 109 s for both laps |
| GateNet fix accuracy against sim truth | 5–7 cm median; under 0.5 m at every gate except G8 (~0.45 m, the double gate behind it overlaps its outline) |

**Physical qualifier course (`aigp_physical_2lap_v7real.yaml`), same noise package**

| Test | Result |
|---|---|
| Clean backgrounds, 7 seeds | 99.1% |
| Randomised backgrounds | ~97% at fix gain 0.4 (96 drones) |
| Stress: attitude 1°, doubled IMU noise, 40 ms delay, 10° camera tilt | 100% each |

## PPO on the split-S course (status 19 Sep)

**Tracks.** `aigp_costa_mesa_2lap_splits_crumb.yaml` (41 targets) and `_crumb2.yaml` (45 targets) add virtual shadow
gates to shape the progress reward. They sit:
- around the G6 loop;
- at the bottom of the swoop;
- on the pilot's line from the lower G9 opening to G10.

The rails are `aigp_costa_mesa_splits_rail_c{5,8,10}.json` and `aigp_costa_mesa_splits2_rail_c{5,8}.json`, generated with
`replay_view.py --shadow_out / --shadow_behind_step / --rail_out`.

**Lineage.** Q2 model_3645 → Costa Mesa runs → `splitS`. On the split-S course, `splitS` scores 18.7 of 41
targets and completed 1 of 512 attempts in 71.3 s. With live perception it scores 18.75, the same as with perfect
state.

**Two fixes this week:**
- **Reward weights.** Hydra reward weights are final, while the code's defaults carry ×100 (`PER_STEP`). An override
  of `-15` therefore cost 0.15 per stall, not 15.
- **Live perception.** `gate_corners_live` now clamps corners to [0, 1] (`clamp_output=True`). Training clamps them
  in its jitter step, so without this the off-screen bearing fallback (up to 1.5) reached the policy out of
  distribution. Every live eval ended in the floor before G5.

**Open.** The leg from the lower G9 opening to G10, where the drone sinks to the floor, and G1 on lap 2.

## Diagnostics

| Script | What it answers | Needs |
|---|---|---|
| `replay_view.py` | Planned path, heading loop and camera-view account, offline | numpy only |
| `analyze_traj_view.py` | Where the camera pointed | `--trajectory_out` |
| `analyze_est_log.py`, `analyze_fail_timeline.py` | Estimate error at every gate crossing; timeline of any failed drone | `--est_log` |
| `analyze_fix_range.py`, `analyze_soft_fix.py`, `analyze_live_bias.py` | Fix error by gate, range and reprojection | `--live_fix_dump` |
| `summarize_failure_map.py` | Where drones ended | `--failure_map` |

The pilot also prints a per-gate fix account on every live run.
