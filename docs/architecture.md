# Architecture — Isaac Drone Racer

This document describes how the **isaac_drone_racer** Python package (this repository, often checked out as `isaac_drone_racer_private`) is structured, how environments are built, and how data flows through training and the ROS bridge.

## High-level stack

```mermaid
flowchart TB
  subgraph sim [Isaac Sim + IsaacLab]
    Scene[InteractiveSceneCfg]
    MDP[MDP managers]
    Env[ManagerBasedRLEnv]
  end
  subgraph project [This repo — drone_racer package]
    Tasks[drone_racer.envs]
    Dyn[drone_racer.dynamics]
    Assets[drone_racer.assets]
    Utils[drone_racer.utils]
  end
  subgraph rl [RL / integration]
    Gym[gymnasium registry]
    Skrl[skrl Runner]
    ROS[drone_racer/ros]
  end
  Assets --> Scene
  Tasks --> MDP
  Dyn --> MDP
  Utils --> MDP
  MDP --> Env
  Env --> Gym
  Gym --> Skrl
  Env --> ROS
```

## Package layout

| Area | Role |
|------|------|
| `drone_racer/envs/` | Gym registrations (`envs/__init__.py`), scene + MDP configclasses, and `agents/` (skrl YAML). |
| `drone_racer/mdp/` | Custom action term (`ControlAction`), commands, observations, rewards, terminations, events. Re-exports `isaaclab.envs.mdp.*`. |
| `drone_racer/tracks/` | Track YAMLs + `track_generator.py` (procedural gate placement). |
| `drone_racer/dynamics/` | `Motor` (first-order rotor lag) and `Allocation` (thrust/torque from spin rates); used by `mdp/actions.py`. |
| `drone_racer/assets/` | `seven_in_drone` articulation config (URDF-based 7" racing quad, aligned with `main_flightstack`); `five_in_drone` legacy reference; drone-family USDs; gate assets. |
| `drone_racer/utils/` | `CSVLogger`, `plotter`; `run_output` (``output/<run>/`` layout); `wandb_utils`, `hf_utils` (optional); `evals` (deployment JSONL + ACN-style aggregates). |
| `drone_racer/tools/` | Track conversion/export, gate asset generation, gate-detection dataset recording CLIs. |
| `drone_racer/rl/skrl/` | `train.py`, `play.py` — AppLauncher, Hydra, skrl `Runner`, `SkrlVecEnvWrapper`; `decoupled_ppo.py`, `models_106b.py`, `runner_106b.py` (106B recipe); `train_curriculum.py`; `import_q1_npz.py` / `export_policy_npz.py` (flightstack checkpoint format); `eval_gates.py`. |
| `drone_racer/ros/scripts/` | **`play_*.py`:** Isaac Lab + **skrl** policy play with ROS telemetry. **`verify_telemetry.py`:** ROS-only topic check (no skrl). |
| `tests/smoke_test.py` | Zero-action env check (uses `drone_racer.envs.qualifier1_106b`, not Gym ID). |
| `drone_racer/rl/inference.py` | Experimental ONNX Runtime sample. |
| `drone_racer/ros/` | `interface_node.py` — Isaac env inside ROS 2, telemetry + RC override. |
| `drone_racer/ros/launch/` | `play_flightstack.py`, `play_ros.py`, `isaac_ros_bridge.launch.py` — flightstack-oriented helpers and packaged launch. |
| `tests/` | Unit tests (`test_*.py` only; `smoke_test.py` is a runnable script, not collected). Dynamics tests load `allocation`/`motor` via importlib to avoid IsaacLab; `utils.logger`; makefile smoke parser. |
| `tests/makefile_smoke.py` | Dry-runs every Makefile `.PHONY` target (`make -n`) and checks `make help`. Invoked by `make smoke-makefile`. |

## Environment model (MDP)

- **Scene**: ground plane, procedurally placed gates (`track_generator.generate_track`), `SEVEN_IN_DRONE` robot, contact sensor, IMU, optional tiled fisheye camera, dome light.
- **Actions**: `ControlAction` maps policy outputs in `[-1, 1]` through optional motor model + allocation to wrench on the body (see `mdp/actions.py`).
- **Observations**: policy group uses privileged state (pose, velocities, target in body frame, last action); critic / camera variants add RGB, IMU terms (`mdp/observations.py`).
- **Commands**: target gate or trajectory commands (`mdp/commands.py`).
- **Rewards / terminations / events**: racing progress, crashes, resets (`mdp/rewards.py`, `terminations.py`, `events.py`).

## Registered Gym environments

All use `isaaclab.envs:ManagerBasedRLEnv` with `skrl_cfg_entry_point` pointing at `drone_racer.envs.agents:skrl_cfg.yaml`.

| ID pattern | Config module | Notes |
|------------|---------------|--------|

`*-Play-*` variants swap in `*EnvCfg_PLAY` for evaluation UI / play defaults.

## Extension metadata

- `extension.toml` — version, title, IsaacLab extension dependencies (`isaaclab`, `isaaclab_tasks`, `isaaclab_rl`, etc.) for Omniverse **Isaac Lab extension** workflows.
- `setup.py` — setuptools reads `extension.toml`; registers console script `isaac_ros_bridge_node` → `drone_racer.ros.interface_node:main`.

## Design trade-offs and duplication

- Multiple `envs/a2rl_*.py` files duplicate large blocks of scene/MDP config; consolidating shared base classes would reduce drift.
- `track_generator` defaults to the relative USD path `assets/gate/gate.usd`, resolved against the `drone_racer` package directory (see [`infrastructure.md`](infrastructure.md)).

## Related reading

- [`../drone_racer/envs/README.md`](../drone_racer/envs/README.md) — task-specific notes.
- [`../drone_racer/rl/README.md`](../drone_racer/rl/README.md) — training / play / ROS 2 CLI for this repo.
- [`main_flightstack` INTERFACING.md](https://github.com/openalpharesearch/main_flightstack/blob/main/src/interfaces/sim/INTERFACING.md) — ROS topic contract vs `isaac_sim_bridge` (authoritative for full stack).
- [`../drone_racer/ros/README.md`](../drone_racer/ros/README.md) — ROS 2 build, `interface_node`, and topics.
