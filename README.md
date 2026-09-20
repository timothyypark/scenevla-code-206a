# Isaac Drone Racer

The `aigp` branch starts from the latest `richik-dev` snapshot fetched on
2026-09-20. Read [the AIGP baseline](docs/aigp_baseline.md) for the Costa Mesa
map selection, current hardware sys-ID evidence, and domain-randomization
contract before starting a new training or transfer run.

The [eight-hour empirical campaign](docs/overnight_validation_20260920.md)
tracks recording integrity, held-out system identification, physical-course
corrections, SITL stability and training evidence. Its primary-source map
correction supersedes the initial split-S pilot recommendation.
The handoff course is implemented in `drone_racer/envs/physical_handoff.py`:
10 stations, either stacked opening, and a separate finish line after two laps.
Its geometry is tested in Isaac; that diagnostic configuration still uses the
Q2 control plant and is not a physical-airframe training calibration.

The campaign's [Betaflight SITL patch](patches/betaflight/README.md) fixes clock
unit disagreement and packet-burst clock acceleration. Sustained validation
uses frozen inputs, measured motor mapping, explicit tracking criteria, and a
50 ms wall-clock motor-output watchdog. Recording audits also retain causal
camera/IMU age traces for latency and dropout experiments.
The recorded-flight controller profile is reconstructed separately from the
current airframe export. Its [configuration evidence](calibrations/aigp_drone691460/recorded_controller/README.md)
includes the firmware readback, units, virtual motor protocol, and limitations.
The SITL validation harness also provides a compiled single-vehicle plant,
checked against the independent Torch equations at three integration steps.
It reuses allocation buffers so Python garbage collection does not consume
the watchdog budget. [Native flight results](docs/validation_20260920/sitl_native_experiments.json)
include failed attempts as well as qualified 120-second chirps; longer endurance
and the hardware-to-SITL yaw response discrepancy remain under investigation.
The [first 1800-second qualification](docs/validation_20260920/sitl_endurance09.json)
passes with full 8 kHz recording and independently audited archives. It uses
the historical frozen runtime with process-local NumPy huge-page advice
disabled; [reproduction details](patches/validation/README.md) distinguish it
from newer recording and scheduling experiments that require separate results.
The [dependency archive](artifacts/validation_20260920/README.md) preserves the
exact small Python snapshots and controller EEPROM; a freshly extracted copy
passes an actual 30-second flight and complete recording audit.
The separate [physical training candidate](docs/physical_training_contract.md)
uses measured Archer B2 body properties, recorded RC filters, the corrected
course, paired Kalibr projection, and replayed sensor ages. Its nominal and
randomized paths pass actual GPU integration tests. Policy success and
physical transfer require separate evaluation; the contract lists the remaining
model and perception assumptions explicitly.
Optional SITL packet lockstep resolves the 8 kHz gyro/4 kHz PID schedule and
provides matching-sample acknowledgements plus internal rate telemetry. The
[patch protocol](patches/betaflight/README.md) documents its local ports and
watchdogs. `scripts/validation/evaluate_physical_policy.py` measures first
episodes and exports the actual actor together with its learned normalization;
training reward alone is not a course-completion result.
The collective model includes the recorded throttle boost and the current
profile's thrust linearization, checked against compiled firmware and actual
SITL outputs. Evaluation retains first-episode masks and source hashes so later
automatic resets or code changes cannot silently qualify a checkpoint.
`scripts/validation/evaluate_sitl_policy.py` runs that exported actor through
actual packet-lockstep Betaflight and the native measured motor plant. The
matching CPU adapter is checked against Isaac observations, learned CPU/GPU
inference, 300 PhysX contact queries and complete two-lap scoring. Matched-start
Isaac trials and `compare_policy_transfer.py` retain disagreements between the
two simulated plants. These are local simulation experiments with ideal
estimation, not physical flight qualification.
Controlled noise interventions now check whether rotation commands introduce
spurious collective lift. The candidate preserves collective while limiting
differential rotor forces; its remaining firmware mismatch is measured rather
than fitted away. The [declared training comparison](docs/physical_training_comparison_20260920.md)
uses frozen source trees and one shared checkpoint to compare the original
allocator, collective-preserving nominal training, and domain randomization.
`scripts/validation/run_physical_comparison.py` records commands, source and
checkpoint hashes, completion status, and independent logs for those three arms.
The timing harness records CPU time by stage and by trace field. Its optional
`--prefault-recording` touches trace-buffer pages before starting the physics
thread and reports the allocation size and startup cost; controlled endurance
runs compare that intervention with process-local NumPy page advice. The policy
adapter also matches Isaac's one-frame gate-corner transition after a passage.
Linux trace buffers now use private anonymous mappings with buffer-local
`MADV_NOHUGEPAGE`. This prevents NumPy from applying huge-page advice to those
recordings without changing the process-wide NumPy or kernel policy. The actual
UDP integration test verifies every sample across a 2 MiB boundary and checks
the kernel mapping flags. Long-run qualification remains recorded separately.
`screen_physical_comparison.py` accepts explicit `--arms`, `--steps`, and an
ISO UTC `--deadline`; it records the declared screen schedule before waiting
for checkpoints. All arms share the supplied frozen evaluation plant and seed.
`evaluate_selected_physical_policies.py` freezes per-arm checkpoint selection
before launching the held-out seeds, handoff starts, randomized plant, stressed
timing and reserved timing. It retains failures and deadline omissions and
limits concurrent Isaac evaluations to two after checking available GPU memory.
Slow SITL exchanges now retain send/wait/receive timings, thread CPU time and
kernel packet age even when the watchdog rejects the sample. The native plant's
explicit `--yaw-drag-per-s` diagnostic supports a paired check of the source's
0.38/s yaw-damping prior against the frozen zero-damping baseline; it does not
retune the training surrogate or change its effective closed-loop rate fit.
`--physics-cpu` and `--firmware-cpu` optionally pin those workers separately
from the service threads. Reports record their actual Linux affinity. These
controls do not reserve exclusive CPUs or alter the watchdog; long-run results
must establish whether a chosen layout works under the measured machine load.
`evaluate_torque_priors.py` checks angular momentum over recorded 0.3-second
windows without fitting offsets, delays or parameters. Compiled native-plant
trajectories independently check its signs and rotor-inertia term. The
[recorded-flight audit](docs/validation_20260920/torque_prior_validation.svg)
exposes substantial roll/pitch residuals in the untrimmed torque model; the
physical training contract retains the source's trim and pitch-identification
limitations. `plot_torque_priors.py` renders all four flights and all three
declared prior variants, including the unfavorable results.
`audit_voltage_support.py` reports how much recorded operation lies outside the
frozen 22–25 V randomization range. `summarize_physical_comparison.py` verifies
complete first-episode reports and source/export hashes, summarizes failure
reasons, and computes conditional episode-bootstrap intervals. Its paired
comparisons require matching initial states. `plot_physical_comparison.py`
renders screening and held-out results separately. The selected-actor SITL
runner uses the same immutable selection and preserves its four primary starts
plus separately declared voltage and motor-lag sensitivity checks.
`audit_sitl_trace.py` streams every saved flight and internal-rate sample,
checks finiteness, ZIP CRC and clock spacing, and independently recomputes
tracking metrics without loading an endurance recording into memory at once.
`package_physical_actor.py --screen-report PATH --output DIRECTORY` verifies
the actor and checkpoint hashes, replays recorded first-episode observations
on CPU, and copies the normalized TorchScript actor with its 39-D input and
50 Hz RC-output contract. Packaging records inference parity and leaves physical
flight qualification false. Final packages use the frozen actor selection.

The five-way retraining campaign for the manually identified AIGP rate
dynamics, 40 Hz live cadence, and fused 33-D observation pipeline is documented
in [docs/measured_plant_retraining.md](docs/measured_plant_retraining.md).

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://docs.python.org/3/whatsnew/3.11.html)
![License](https://img.shields.io/badge/license-Proprietary-red.svg)

**Isaac Drone Racer** is an open-source simulation framework for autonomous drone racing, developed on top of [IsaacLab](https://github.com/isaac-sim/IsaacLab). It is designed for training reinforcement learning policies in realistic racing environments, with a focus on accurate physics and modular design.

Maintained by [Ai Robotics @ Berkeley](https://github.com/airobotics-ucberkeley).

Autonomous drone racing is an active area of research. This project builds on insights from that body of work, combining them with massively parallel simulation to train racing policies within minutes — offering a fast and flexible platform for experimentation and benchmarking.

## Features

1. **Accurate Physics Modeling** — Simulates rotor dynamics, aerodynamic drag, and power consumption to closely match real-world quadrotor behavior.
2. **Low-Level Flight Controller** — Built-in attitude and rate controllers.
3. **Manager-Based Design** — Modular architecture using IsaacLab's [manager based architecture](https://isaac-sim.github.io/IsaacLab/main/source/refs/reference_architecture/index.html#manager-based).
4. **Onboard Sensor Suite** — Includes simulated fisheye camera, IMU and collision detection.
5. **Track Generator** — Dynamically generate custom race tracks with multiple A2RL configurations.
6. **ROS 2 Bridge** — Stream camera, IMU, and state data to ROS 2 topics for integration with autonomy stacks.
7. **106B-ported PPO** — Decoupled actor/critic PPO (skrl) with the Q1-winning recipe.
8. **Logger and Plotter** — Integrated tools for monitoring and visualizing flight behavior.

## Repository layout

Everything importable lives in the single `drone_racer` package (editable-installed by `setup.sh`):

| Path | Purpose |
|------|---------|
| `drone_racer/envs/` | Gym registrations (`__init__.py`), env configclasses per track, `agents/` skrl YAMLs. |
| `drone_racer/mdp/` | Actions (incl. CTBR + warp dynamics), observations, rewards, terminations, events, commands. |
| `drone_racer/dynamics/` | Motor, allocation, rate/attitude controllers. |
| `drone_racer/assets/` | Drone articulations + USDs (5"/7" + generated family), gates, `drone_params/` YAMLs. |
| `drone_racer/tracks/` | Track YAMLs + `track_generator.py` (procedural gate placement). |
| `drone_racer/rl/skrl/` | `train.py` / `play.py`, 106B decoupled PPO stack, npz import/export, `eval_gates.py`. See `drone_racer/rl/README.md`. |
| `drone_racer/ros/` | ROS 2 bridge: `interface_node.py` (Isaac inside ROS 2 for **main_flightstack**), `launch/`, `scripts/` (`play_*.py` policy+telemetry, `verify_telemetry.py`). See `drone_racer/ros/README.md`. |
| `drone_racer/tools/` | Track conversion/export, gate USD generation, gate-detection dataset recording CLIs. |
| `drone_racer/utils/` | Logger, plotter, run-output layout, evals, optional W&B / HF helpers. |
| `checkpoints/` | Shipped `.npz` warm starts (tracked); local `.pt` checkpoints (ignored). See `checkpoints/README.md`. |
| `tests/` | CPU unit tests (`test_*.py`) + runnable smoke scripts. |
| `vendor/` | Gitignored toolchain built by `setup.sh`: IsaacLab checkout + `env_isaaclab5` venv. |
| [`docs/`](docs/README.md) | [`architecture.md`](docs/architecture.md), [`infrastructure.md`](docs/infrastructure.md), [`training_pipeline.md`](docs/training_pipeline.md), contributor [`agents.md`](docs/agents.md), [`TODO.md`](docs/TODO.md). |

## Gym Environments

| ID | Track | Notes |
|----|-------|-------|
| `Isaac-Drone-Racer-v0` / `Play-v0` | 7-gate base track | Core training environment |
| `Isaac-Drone-Racer-A2RL-v1` / `Play-v1` | 10-gate A2RL | Absolute coordinates |
| `Isaac-Drone-Racer-A2RL-v2` / `Play-v2` | 5-gate origin-centered | Simpler for training |
| `Isaac-Drone-Racer-A2RL-cam-v3` / `Play-v3` | 5-gate camera variant | Camera observations |
| `Isaac-Drone-Racer-A2RL-loop-v4` / `Play-v4` | 8-gate loop | Looping track |
| `Isaac-Drone-Racer-A2RL-full-v5` / `Play-v5` | 11-gate full | Camera enabled in PLAY |
| `Isaac-Drone-Racer-Q1-v6` / `Play-v6` | 6-gate AI-GP Qualifier 1 | Point-to-point, descending course |
| `Isaac-Drone-Racer-Q1-106B-v7` / `Play-v7` | 6-gate AI-GP Qualifier 1 | **106B-ported MDP**: CTBR actions, 27-dim obs, Q1 reward, effective DR |
| `Isaac-Drone-Racer-Q1-106B-noDR-v7` | 6-gate AI-GP Qualifier 1 | 106B MDP with domain randomization off |
| `Isaac-Drone-Racer-13gate-v7` / `Play-v7` | 13-gate loop | 106B MDP on the long loop |
| `Isaac-Drone-Racer-A2RL-13gate-v8` / `Play-v8` | 13-gate A2RL | Current A2RL line |
| `Isaac-Drone-Racer-Q2-16gate-v8` / `Play-v8` | 16-gate AI-GP Qualifier 2 | Q2 line |
| `Isaac-Drone-Racer-Q2-E2E-v10` / `noDR-v10` / `Play-v10` | 17-gate AI-GP Qualifier 2 | **End-to-end Q2**: gate ground-truth squares as targets, full EECS106B-team1 reward, plant + gate randomization |

### The end-to-end Q2 task

`Isaac-Drone-Racer-Q2-E2E-v10` trains one policy through all 17 Qualifier 2
gates, assembled from what the qualifier work established rather than from
defaults:

- **Targets are gate squares, not gate points.** The policy observes the four
  corners of the current gate's opening in body frame, plus the four corners of
  the gate after it (39-dim obs). The look-ahead square is aimed at the gate-1
  wall — the turn after each gate where the next one is out of view for a
  second or more and every feed-forward approach lost the course.
- **The complete team1 reward** (`RewardsCfgTeam1Full`), including the three
  structural pieces a scales-only port drops: progress that re-routes around a
  gate once the drone is past its plane, uprightness as a penalty rather than a
  standing bonus, and crash costs taken as a max rather than a sum. Misses,
  reverse crossings and floor strikes are terminal, as they are in team1.
- **The plant identified on the eleven recorded laps** — quadratic thrust to
  T/W 3.6, rate-loop dc-gain ~2.4 — with reference-state initialization along
  the 11-lap demonstration rail and a BC-seeded state replay buffer.
- **Both randomizations on from the start**: plant DR at the widths system ID
  could not resolve, and per-environment gate jitter, yaw and course-wide scale
  at the widths the MegaSaM map measures for its own error. Randomizing the
  track is affordable precisely because the policy reads gate corners out of
  physics, so a moved gate is observed rather than hidden — what it removes is
  the option of memorizing a reconstruction we know is not the real course.

```bash
python3 drone_racer/rl/rsl_rl/train.py --task Isaac-Drone-Racer-Q2-E2E-v10 --headless --num_envs 4096
```

Use the RSL-RL entry point: the runner config is the recurrent GRU actor-critic
(`Q2E2EGruRunnerCfg`), and the memory is what carries the policy through the
blind window in each turn. `noDR-v10` is the control arm (deterministic plant,
fixed track) for attributing a stalled run; `Play-v10` evaluates from the
launch pad through all 17 gates with no RSI, replay buffer or randomization.

`Isaac-Drone-Racer-Q2-E2E-Deploy-v10` is the arm to export: same task on the
sensors the Q2 stack actually has — AHRS-grade attitude (~3°), IMU body rates
(~0.3 rad/s), estimator velocity (~0.8 m/s), map-frame position (~0.5 m, the
deployment's `est.p`) and the gate's four interior corners. Attitude and rates
orient and control the drone; position and corners tell it where to go, which
is the division of labour the deployment hardware imposes.

### Watching a headless run in the browser

Isaac renders nothing; the browser draws the scene client-side from a
shared-memory pose bus, so the GPU spends all its time on physics and the view
survives an SSH tunnel. Gate and drone geometry are read from the same assets
the simulator loads (`drone_racer/viz/assets.py`), so what you see is the
2.72 m gate and the 0.51 m airframe, not stand-in boxes.

```bash
make train-e2e-viz     # training with AIGP_VISER_BUS set
make view-live         # http://localhost:7007
```

The **gate editor** in the viewer closes the loop the other way: drag a gate's
transform control, hit *Apply to sim*, and the pose is written to
`outputs/gate_overrides.json`, which the running job applies at its next reset
(`mdp.events.apply_gate_overrides`). Moving a gate and watching the policy
re-fly it is a live experiment against the current weights — the direct way to
ask whether it learned the course or memorised our reconstruction of it.

The viewer runs from its own light venv (`vendor/env_viser`, built from the
vendored `vendor/viser` checkout) and needs neither Isaac nor a GPU.

`scripts/check_e2e_terms.py` checks the geometry the training log cannot: that
the progress term's routing branch is the exception rather than the rule (a
flipped gate-frame sign would make it the rule), that the observed square is
the size of the flyable opening at a plausible range, that a reset is not read
as a gate crossing, and that gate DR really does give every environment a
different track.

## Requirements

This framework has been tested on x64 Linux (Ubuntu 22.04).

### Prerequisites
- Workstation capable of running Isaac Sim (see [link](https://github.com/isaac-sim/IsaacSim?tab=readme-ov-file#prerequisites-and-environment-setup))
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`) — Python 3.11 is provisioned by uv, no system Python needed
- [Git](https://git-scm.com/downloads) & [Git LFS](https://git-lfs.com)

## Setup

`setup.sh` builds the whole toolchain under `vendor/` (gitignored): a Python 3.11 venv at `vendor/env_isaaclab5/` with pinned Isaac Sim 5.1.0, PyTorch 2.7.0 (CUDA 12.8), skrl 1.4.3, rsl-rl, an editable IsaacLab v2.3.1 checkout at `vendor/IsaacLab/`, and this project (editable). `make setup` runs it idempotently; `make train`/`play`/`test` auto-run it when the venv is missing.

### Fresh install

```bash
git clone git@github.com:airobotics-ucberkeley/isaac_drone_racer_private.git
cd isaac_drone_racer_private
make setup          # or ./setup.sh
source vendor/env_isaaclab5/bin/activate
```

### Rebuild

`make setup FORCE=1` (or re-run `./setup.sh` — it removes the old venv first):

```bash
./setup.sh
source vendor/env_isaaclab5/bin/activate
```

> [!TIP]
> `setup.sh` checks that `uv` and `git` are on your PATH before doing
> anything. If either is missing it will exit with a clear error message.

## Usage

### Looking at a track

Training is headless and uses the lean gate mesh, so nobody ever sees the
course. `scripts/view_track.py` renders one environment with the skinned
AI-GP gate, the recorded racing line, and per-gate order markers, and serves
it to a browser:

```bash
make view-track                      # http://localhost:8082/  (orbit)
make view-track VIEW_MODE=tour       # chase cam along the r003 rail
make docker-viz-up                   # containerised: MJPEG 8082, noVNC 6080
```

See [docs/viewing_the_track.md](docs/viewing_the_track.md). Read the DISPLAY
section before debugging a render failure: the host needs `DISPLAY` **unset**
(else Kit dies with `GLXBadFBConfig`) and the container needs it **set** (else
the NVIDIA Vulkan ICD returns `ERROR_INCOMPATIBLE_DRIVER`).

### Training a Policy (PPO via skrl)

```bash
python3 drone_racer/rl/skrl/train.py --task Isaac-Drone-Racer-v0 --headless --num_envs 4096
```

Train on an A2RL track:
```bash
python3 drone_racer/rl/skrl/train.py --task Isaac-Drone-Racer-A2RL-v1 --headless --num_envs 4096
```

> [!NOTE]
> You can pass additional CLI arguments supported by the [AppLauncher](https://isaac-sim.github.io/IsaacLab/main/source/tutorials/00_sim/launch_app.html). IsaacLab supports the [Hydra Configuration System](https://isaac-sim.github.io/IsaacLab/main/source/features/hydra.html) for adjusting task parameters from CLI.
> ```bash
> python3 drone_racer/rl/skrl/train.py --task Isaac-Drone-Racer-v0 --headless --num_envs 4096 env.actions.control_action.use_motor_model=False
> ```

### The 106B port (Q1 policy + training + DR)

The successful 106B/AI-Grand-Prix Q1 PPO stack is integrated as the
`Isaac-Drone-Racer-Q1-106B-v7` task: the exact 27-dim observation layout,
collective-thrust+body-rate actions through an inner rate loop with the
training plant's closed-loop poles (`drone_racer/mdp/ctbr_actions.py`),
the Q1 reward shaping, and the per-episode "effective DR" set (drag, thrust
authority, inertia, rotor lag, airspeed-thrust, rate-gain scale, action
latency — see `drone_racer/envs/qualifier1_106b.py`).

Train (uses the 106B PPO hyperparameters + LayerNorm networks from
`drone_racer/envs/agents/skrl_106b_cfg.yaml`):
```bash
python3 drone_racer/rl/skrl/train.py --task Isaac-Drone-Racer-Q1-106B-v7 --headless --num_envs 4096
```

The trained Q1 policy itself ships at `checkpoints/q1_policy.npz`.
Convert it to a skrl checkpoint (also usable as a training warm start):
```bash
python3 drone_racer/rl/skrl/import_q1_npz.py checkpoints/q1_policy.npz -o checkpoints/q1_policy_skrl.pt
python3 drone_racer/rl/skrl/play.py --task Isaac-Drone-Racer-Q1-106B-Play-v7 --num_envs 1 --checkpoint checkpoints/q1_policy_skrl.pt
```

### Playing Back a Trained Policy

```bash
python3 drone_racer/rl/skrl/play.py --task Isaac-Drone-Racer-Play-v0 --num_envs 1
```

Use `--checkpoint path/to/agent_N.pt` to load a specific run (recommended when several tasks share the same log directory). For Isaac Lab–published weights for a task, add `--use_pretrained_checkpoint`. You can also keep copies under `checkpoints/` (see `checkpoints/README.md`). Full CLI notes: `drone_racer/rl/README.md`.

### ROS 2 Bridge with Camera Streaming

Stream camera and state data from Isaac Sim to ROS 2:
```bash
python3 drone_racer/ros/scripts/play_policy_telemetry_flightstack.py --task Isaac-Drone-Racer-A2RL-full-Play-v5 --num_envs 1
```

Published topics:
- `/camera/image_raw` — RGB camera stream
- `/drone/state/pose`, `/drone/state/twist` — drone state
- `/drone/imu/data` — IMU data
- `/drone/state` — custom `autonomy_msgs/DroneState`

## Policy Export

`drone_racer/rl/skrl/export_policy_npz.py` exports a trained skrl checkpoint to the
flightstack `.npz` layout (the inverse of `drone_racer/rl/skrl/import_q1_npz.py`).

## Next Steps

- [ ] **Data-driven aerodynamic model pipeline** — integrate tools for data-driven system identification, calibration and include the learned aerodynamic forces into the simulation environment.
- [ ] **Power consumption model** — incorporate a detailed power model that accounts for battery discharge based on current draw.
- [ ] **Policy learning using onboard sensors** — transition from full-state observations to onboard sensor data (camera + IMU).

## Troubleshooting

- Activate the venv before running any scripts:
```bash
source vendor/env_isaaclab5/bin/activate
```
- First launch of Isaac Sim may take up to 10 minutes to load. This is normal.

## License

This project is proprietary software of Ai Robotics @ Berkeley — all rights reserved. See the [LICENSE](LICENSE) file for terms and [NOTICE](NOTICE) for third-party attributions. Do not distribute.

## Contributors

- [@redspry](https://github.com/redspry)
- [@timothyypark](https://github.com/timothyypark)
- [@biojeffliu](https://github.com/biojeffliu)
- [@GulatiRohan1215](https://github.com/GulatiRohan1215)
- [@georgem17636315081](https://github.com/georgem17636315081)
- [@FieldDiTian](https://github.com/FieldDiTian)

Project Link: [https://github.com/airobotics-ucberkeley/isaac_drone_racer_private](https://github.com/airobotics-ucberkeley/isaac_drone_racer_private)

If you encounter any difficulties, feel free to reach out through the Issues section.

<!--
Acknowledgement (hidden in rendered README; preserved for editors and attribution)

Based on https://github.com/kousheekc/isaac_drone_racer

Kaufmann, E., Bauersfeld, L., Loquercio, A., Müller, M., Koltun, V., & Scaramuzza, D. (2023).
Champion-level drone racing using deep reinforcement learning.
https://doi.org/10.1038/s41586-023-06419-4

Rudin, N., Hoeller, D., Reist, P., & Hutter, M. (2022).
Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning.
https://arxiv.org/abs/2109.11978

Ferede, R., De Wagter, C., Izzo, D., & de Croon, G. C. H. E. (2024).
End-to-end Reinforcement Learning for Time-Optimal Quadcopter Flight.
https://doi.org/10.1109/ICRA57147.2024.10611665
-->
