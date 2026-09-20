# Run the Costa Mesa pilot

Richik Pal, Sep 2026. Repo `airobotics-ucberkeley/isaac_drone_racer_private`, branch `richik-dev`.

> **Simulation only.** This flies the drone in Isaac Sim. It does not fly the physical drone: there is no
> Betaflight/MSP bridge, no real camera driver and no real VIO in this code. The parts that carry over to the real
> stack are the path plan, GateNet and the gate-fix logic.

## What it is

A learning-free pilot: a planned path flown by a hand-written controller. The only learned part is GateNet.

- **Path.** Planned once from the gate map. Each gate gets a 3 m straight run-in and a straight exit. The double gate
  is one split-S:
  - in through the upper opening from G8's side, heading south;
  - dive under it and turn round;
  - back out north through the lower opening, then on to G10.

  Speeds: 2.8 m/s cruising, 2.5 m/s through gates, 0.5 m/s in the turn.
- **Control.** A 50 Hz tracking controller running on state that is 30 ms old. The camera stays on the next gate,
  and the drone slows until that gate is in view.
- **State estimate.** Simulated VIO that drifts: about 0.05 m/s velocity error and 0.45 m position error. It is
  corrected only by live GateNet detections:
  1. GateNet segments the gate (mask);
  2. the four opening corners are fitted;
  3. PnP against the gate map gives a position fix;
  4. the fix is used only within 6 m of the gate and blended in at 40%.
- **Visual randomisation.** Floor, wall and gate textures and the lighting change each episode.
- **Result.** 94–100% of runs complete both laps (24 gates) in about 118 s. The table below has the details.

## Look at the path on a laptop (no GPU)

```bash
pip install numpy matplotlib
python scripts/plot_pilot_path.py drone_racer/tracks/aigp_costa_mesa_2lap_splits.yaml pilot_path.png
```

This draws the planned path over the gates: a top view of lap 1 with each gate's pass direction, and a side view of
the split-S. `python scripts/replay_view.py drone_racer/tracks/aigp_costa_mesa_2lap_splits.yaml` prints the
per-gate camera-view account and the planned lap time.

## Run it in Isaac Sim

**Needs:** Linux, an NVIDIA RTX GPU (tested on an RTX 4090 and an RTX 4090 laptop) and Git LFS.

```bash
git clone git@github.com:airobotics-ucberkeley/isaac_drone_racer_private.git
cd isaac_drone_racer_private
git checkout richik-dev
git lfs pull            # GateNet weights + Q2 policies
./setup.sh              # builds vendor/env_isaaclab5 (Isaac Sim 5.1, IsaacLab 2.3.1), once
export OMNI_KIT_ACCEPT_EULA=YES    # only after you have read and accepted the Omniverse EULA
```

| Command | What it runs | Time (RTX 4090) | Expected |
|---|---|---|---|
| `scripts/run_pilot_costa_mesa.sh exact` | perfect state, no camera, 64 drones | ~5 min | 100% complete, ~132 s |
| `scripts/run_pilot_costa_mesa.sh live` | live GateNet fixes + VIO drift + sensor noise, 32 drones | ~20 min | not yet run on the split-S course (100% / 100% on the survey course) |
| `scripts/run_pilot_costa_mesa.sh visdr` | same, randomised textures and lighting, 32 drones | ~20 min | 94–100%, ~118 s |
| `scripts/run_pilot_costa_mesa.sh video` | one visdr run recorded (chase view over the camera), plus a 4× copy | ~12 min | `logs/pilot_costa_mesa/pilot_costa_mesa_{1x,4x}.mp4` |

- **Arguments:** `run_pilot_costa_mesa.sh MODE [N_DRONES] [SEED]`.
- **Environment overrides:** `PY=` (Isaac python), `OUT=` (output dir), `GATENET=` (weights).
- **Output per run:**
  - `<mode>_s<seed>.json`: completion, lap time, gate clearances, fix statistics;
  - `.map.json`: where each drone ended;
  - `.log`: prints a per-gate fix account.

## Results (split-S course, `aigp_costa_mesa_2lap_splits.yaml`)

| Test | Result |
|---|---|
| Perfect state, pillars on (64 drones) | 100%, 132 s for both laps |
| Live GateNet + VIO + noise, randomised scene, seed 9 (32 drones) | 100%, 117.5 s |
| Same, seed 21 (32 drones) | 93.8%, 117.5 s |
| Video run (2 drones) | recorded drone 24/24 gates in 118.6 s; the other clipped the upper opening in lap 1 |

## The course

- **File.** `drone_racer/tracks/aigp_costa_mesa_2lap_splits.yaml`: Ben's Costa Mesa survey (organiser
  grid-calibrated map), 2 laps, 11 gates per lap plus the timing line (virtual).
- **Why a new file.** It is `aigp_costa_mesa_2lap.yaml` with one change: the upper G9 opening's pass direction is
  flipped. The survey build (`tools/build_costa_mesa_track.py`) had both openings flown the same way, which makes
  every planner circle each opening; the real maneuver is the split-S.
- **Gates.** 2.7 m outer frame, 1.5 m opening, opening centre at 1.35 m.
- **Pillars.** Six pillars, carried over from the contestant map (`AIGP_SPAWN_PILLARS=1`). Their size is assumed:
  radius 0.25 m, height 3 m.

## Known issues

- **To confirm on site:** G6 is flown eastbound (from the survey), so the path swings west of G6 and comes back
  through it. If G6 is really westbound, flip its `yaw` by π the same way.
- **Camera tilt.** These runs use a 75° HFOV camera at 0° tilt. The hardware mount has 30–60° detents; the pilot has
  not been validated at those tilts (`AIGP_CAM_TILT_DEG`).
- **Shake in the video.** The drone jitters, most likely from two things:
  - each GateNet fix snaps the drifting position estimate by up to a few tens of cm, and the 50 Hz controller chases
    the jump;
  - the controller runs on 30 ms-old state with simulated attitude and gyro noise.

  Not yet confirmed: a perfect-state recording side by side would show it. Lowering `--fix_gain` or filtering the
  fix (`--fix_filter`) should calm it, at some cost in drift.
- **GateNet weights.** `checkpoints/gatenet/gatenet_pilot.onnx` is Rohan's GateNet, the model the pilot was validated
  with (md5 `5c3958ce…`). The fine-tuned venue model (GateNet v2, trained on Florian's footage and
  Alejandro's bags) is on pCloud and has not been validated inside the pilot yet.

## Where things are

| What | Where |
|---|---|
| Pilot | `drone_racer/training/eval_pilot.py` |
| One-command runs | `scripts/run_pilot_costa_mesa.sh` |
| Offline path, view account, RSI rails, shadow gates | `scripts/replay_view.py` |
| Path plot | `scripts/plot_pilot_path.py` |
| Course | `drone_racer/tracks/aigp_costa_mesa_2lap_splits.yaml` (+ `_splits_crumb*.yaml` and `aigp_costa_mesa_splits*_rail_*.json` for PPO) |
| Live GateNet detector | `drone_racer/perception/gatenet_live.py` |
| Sim tasks | `drone_racer/envs/q3_physical.py` (`Isaac-Drone-Racer-Q3Phys-*`) |
| Full write-up, diagnostics, PPO status | `docs/live_pilot_q3.md` |
