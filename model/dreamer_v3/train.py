# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Train a DreamerV3 world-model agent for drone racing in IsaacSim.

Uses the official DreamerV3 JAX implementation (danijar/dreamerv3) with
IsaacLab. Requires ``vcs import . < training.repos`` (or equivalent) so
``dreamerv3`` is importable.

Usage::

    python model/dreamer_v3/train.py --task Isaac-Drone-Racer-v0 --headless --num_envs 1
    python model/dreamer_v3/train.py --task Isaac-Drone-Racer-v0 --checkpoint <path> ...
"""

from __future__ import annotations

import argparse
import os
import sys

# ── JAX / PyTorch GPU coexistence ───────────────────────────────────
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.3")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from isaaclab.app import AppLauncher
from utils.launcher_cli import add_isaac_launcher_args

parser = argparse.ArgumentParser(description="Train DreamerV3 for drone racing.")
parser.add_argument("--task", type=str, default=None, help="Gym task ID (e.g., Isaac-Drone-Racer-v0).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of parallel environments (use 1 for Dreamer).")
parser.add_argument("--seed", type=int, default=1, help="Random seed.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to DreamerV3 checkpoint to resume from.")
parser.add_argument("--steps", type=int, default=5_000_000, help="Total environment steps to train.")
parser.add_argument("--logdir", type=str, default=None, help="Override log directory.")
parser.add_argument(
    "--config_path",
    type=str,
    default=None,
    help="Path to dreamerv3_cfg.yaml (default: tasks/drone_racer/agents/dreamerv3_cfg.yaml).",
)

add_isaac_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.task is None:
    parser.error("the following arguments are required: --task")

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from datetime import datetime

import gymnasium as gym
import yaml

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab_tasks.utils.hydra import hydra_task_config

import tasks  # noqa: F401

from dreamerv3 import embodied

from model.dreamer_v3.config_helpers import build_dreamer_config, load_dreamer_yaml
from model.dreamer_v3.wrapper import DreamerV3Wrapper


@hydra_task_config(args_cli.task, "skrl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg, agent_cfg: dict):
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.seed = args_cli.seed

    env = gym.make(args_cli.task, cfg=env_cfg)

    dreamer_yaml = load_dreamer_yaml(args_cli.config_path)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    logdir = args_cli.logdir or os.path.join(
        dreamer_yaml.get("logdir", "logs/dreamerv3/drone_racer"),
        f"{timestamp}_dreamerv3_{args_cli.task}",
    )
    logdir = os.path.abspath(logdir)
    print(f"[INFO] DreamerV3 logging to: {logdir}")

    config = build_dreamer_config(
        dreamer_yaml,
        logdir=logdir,
        steps=args_cli.steps,
        seed=args_cli.seed,
    )

    os.makedirs(os.path.join(logdir, "params"), exist_ok=True)
    with open(os.path.join(logdir, "params", "dreamer_resolved.yaml"), "w") as f:
        yaml.dump(dict(config.flat), f, default_flow_style=False)

    dreamer_env = DreamerV3Wrapper(env, env_index=0, action_repeat=1)

    import dreamerv3

    replay = embodied.replay.Uniform(
        length=config.batch_length,
        size=config.replay_size,
        directory=os.path.join(logdir, "replay"),
        online=True,
    )

    step = embodied.Counter()
    agent = dreamerv3.Agent(
        obs_space=dreamer_env.obs_space,
        act_space=dreamer_env.act_space,
        step=step,
        config=config,
    )

    checkpoint = embodied.Checkpoint()
    checkpoint.agent = agent
    checkpoint.replay = replay
    if args_cli.checkpoint:
        checkpoint.load(args_cli.checkpoint)
        print(f"[INFO] Resumed from checkpoint: {args_cli.checkpoint}")

    embodied.run.train(agent, dreamer_env, replay, logger=embodied.Logger(step, [
        embodied.logger.TerminalOutput(),
        embodied.logger.JSONLOutput(logdir),
        embodied.logger.TensorBoardOutput(logdir),
    ]), args=config.run)

    env.close()
    print("[INFO] DreamerV3 training complete.")


if __name__ == "__main__":
    main()
    simulation_app.close()
