# Agents — working on Isaac Drone Racer

Guidance for automated or human contributors (Cursor agents, new maintainers). This is **not** the RL “agent” implementation; skrl policy config lives under `drone_racer/envs/agents/`.

## Goals of the repo

- Isaac Lab **manager-based** drone racing environments with realistic low-level control (motor model + allocation).
- **skrl** training and playback scripts.
- Optional **ROS 2** bridge for telemetry and RC-style control against a real or SITL stack.

## Before you change code

1. Read [`architecture.md`](architecture.md) for MDP and package boundaries.
2. Read [`infrastructure.md`](infrastructure.md) for env setup, PYTHONPATH, and missing assets (`drone_racer/assets/gate/gate.usd`).
3. Check [`TODO.md`](TODO.md) for known follow-ups.

## Conventions

- **Copyright / SPDX**: New Python files should follow the existing header (LicenseRef-Proprietary, Isaac Lab attribution where applicable); see .github/LICENSE_HEADER.txt.
- **Imports**: Prefer patterns used in `drone_racer/` — `from drone_racer.assets.seven_in_drone import SEVEN_IN_DRONE` with `# isort:skip` where already established.
- **Config**: Env configs use `@configclass` from `isaaclab.utils.configclass`. New Gym IDs must be registered in `drone_racer/envs/__init__.py` with matching `EnvCfg` / `EnvCfg_PLAY` and `skrl_cfg_entry_point` if training should work out of the box.
- **RL config**: Default PPO/skrl hyperparameters live in `drone_racer/envs/agents/skrl_cfg.yaml`. Non-PPO algorithms may need additional YAML entry points referenced by `train.py` (`skrl_*_cfg_entry_point`).

## Commands (local)

After `source vendor/env_isaaclab5/bin/activate` and ensuring Isaac Lab imports work:

```bash
# Repo root on PYTHONPATH
export PYTHONPATH=$PWD:$PYTHONPATH

# Smoke test (no policy)
python tests/smoke_test.py --num_envs 4

# Train (example)
python drone_racer/rl/skrl/train.py --task Isaac-Drone-Racer-v0 --headless --num_envs 4096

# Play
python drone_racer/rl/skrl/play.py --task Isaac-Drone-Racer-Play-v0 --num_envs 1
```

```bash
# Dynamics unit tests (no Sim)
pytest tests/test_dynamics.py
```

Full sim tests are not run in GitHub Actions; validate in a GPU environment.

## What not to do

- Do not remove or rename Gym IDs without updating README, ROS docs, and any external launch configs.
- Avoid broad refactors across all `envs/a2rl_*.py` files unless consolidating intentionally (high conflict risk).
- Do not commit secrets, large checkpoints, or generated logs (`logs/`, `runs/` are ignored).

## Where to add features

| Change | Likely location |
|--------|-----------------|
| New observation / reward / termination | `drone_racer/mdp/*.py` + wire in `*env_cfg*.py` |
| New airframe | `drone_racer/assets/` + swap `ArticulationCfg` in scene cfg |
| Motor / allocation physics | `drone_racer/dynamics/` + `mdp/actions.py` |
| New track layout | Scene cfg `generate_track(...)` dict or new cfg module |
| ROS topic / message | `drone_racer/ros/interface_node.py`, `package.xml`, msg packages |
| Training CLI | `drone_racer/rl/skrl/train.py` / `play.py` (keep Hydra compatibility) |

## Questions

Contact on README: George Ma (Berkeley / Ai Robotics). Prefer Issues/PRs on the canonical GitHub remote for durable discussion.
