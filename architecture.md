# Architecture — Isaac Drone Racer

This document describes how the **isaac_drone_racer** extension is structured, how environments are built, and how data flows through training and the ROS bridge.

## High-level stack

```mermaid
flowchart TB
  subgraph sim [Isaac Sim + IsaacLab]
    Scene[InteractiveSceneCfg]
    MDP[MDP managers]
    Env[ManagerBasedRLEnv]
  end
  subgraph project [This repo]
    Tasks[tasks/drone_racer]
    Dyn[dynamics]
    Assets[assets]
    Utils[utils]
  end
  subgraph rl [RL / integration]
    Gym[gymnasium registry]
    Skrl[skrl Runner]
    ROS[ros_bridge]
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
| `tasks/` | IsaacLab task discovery (`import_packages`); **blacklists** `mdp` so only env configs are exposed as subpackages. |
| `tasks/drone_racer/` | Gym registrations, scene + MDP configclasses, track layouts, and `agents/` (skrl YAML). |
| `tasks/drone_racer/mdp/` | Custom action term (`ControlAction`), commands, observations, rewards, terminations, events. Re-exports `isaaclab.envs.mdp.*`. |
| `dynamics/` | `Motor` (first-order rotor lag) and `Allocation` (thrust/torque from spin rates); used by `mdp/actions.py`. |
| `assets/` | `five_in_drone` articulation config (URDF-based 5" quad); optional unused Crazyflie config in `cf2x.py`. |
| `utils/` | `CSVLogger`, `plotter` (metrics CSV + matplotlib plots); used by play scripts, ROS bridge, and MDP hooks. |
| `scripts/rl/` | `train.py` / `play.py` — AppLauncher, Hydra, skrl `Runner`, `SkrlVecEnvWrapper`. |
| `scripts/test.py` | Zero-action smoke test; imports `DroneRacerEnvCfg` directly (not via Gym ID). |
| `ros_bridge/` | `interface_node.py` and helpers — Isaac env inside ROS 2, telemetry + RC override. |
| `tests/` | Unit tests (e.g. `test_dynamics.py`). |

## Environment model (MDP)

- **Scene**: ground plane, procedurally placed gates (`track_generator.generate_track`), `FIVE_IN_DRONE` robot, contact sensor, IMU, optional tiled fisheye camera, dome light.
- **Actions**: `ControlAction` maps policy outputs in `[-1, 1]` through optional motor model + allocation to wrench on the body (see `mdp/actions.py`).
- **Observations**: policy group uses privileged state (pose, velocities, target in body frame, last action); critic / camera variants add RGB, IMU terms (`mdp/observations.py`).
- **Commands**: target gate or trajectory commands (`mdp/commands.py`).
- **Rewards / terminations / events**: racing progress, crashes, resets (`mdp/rewards.py`, `terminations.py`, `events.py`).

## Registered Gym environments

All use `isaaclab.envs:ManagerBasedRLEnv` with `skrl_cfg_entry_point` pointing at `tasks.drone_racer.agents:skrl_cfg.yaml`.

| ID pattern | Config module | Notes |
|------------|---------------|--------|
| `Isaac-Drone-Racer-v0` / `-Play-v0` | `drone_racer_env_cfg` | Base 7-gate track. |
| `Isaac-Drone-Racer-A2RL-v1` … `v2` | `drone_racer_a2rl_cfg`, `_2` | 10-gate A2RL-style layouts; v2 tweaks rewards. |
| `Isaac-Drone-Racer-A2RL-cam-v3` | `drone_racer_a2rl_cfg_cam` | Onboard camera observations. |
| `Isaac-Drone-Racer-A2RL-loop-v4` | `drone_racer_a2rl_cfg_loop` | Looping track variant. |
| `Isaac-Drone-Racer-A2RL-full-v5` | `drone_racer_a2rl_cfg_full` | Full-complexity config (used by ROS bridge docs). |

`*-Play-*` variants swap in `*EnvCfg_PLAY` for evaluation UI / play defaults.

## Extension metadata

- `extension.toml` — version, title, IsaacLab extension dependencies (`isaaclab`, `isaaclab_tasks`, `isaaclab_rl`, etc.) for Omniverse **Isaac Lab extension** workflows.
- `setup.py` — setuptools reads `extension.toml`; registers console script `isaac_ros_bridge_node` → `ros_bridge.interface_node:main`.

## Design trade-offs and duplication

- Multiple `drone_racer_a2rl_cfg*.py` files duplicate large blocks of scene/MDP config; consolidating shared base classes would reduce drift.
- `track_generator` hardcodes a relative USD path `assets/gate/gate.usd` (gate mesh not shipped in this tree; see `infrastructure.md`).
- `assets/cf2x.py` defines `CRAZYFLIE_CFG` but nothing in the repo imports it (dead asset path).

## Related reading

- `tasks/drone_racer/README.md` — task-specific notes.
- `scripts/rl/README.md` — training / play CLI.
- `ros_bridge/README.md` — ROS 2 build and topics.
