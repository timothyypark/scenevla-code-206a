# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Train a DreamerV3 world-model agent for drone racing in IsaacSim.

Uses the official DreamerV3 JAX implementation (danijar/dreamerv3) with
IsaacLab for physics simulation. JAX and PyTorch coexist in the same
process: IsaacLab runs the sim on the PyTorch CUDA context while DreamerV3
trains on a JAX-managed GPU memory fraction.

Based on SkyDreamer (arXiv:2510.14783) hyperparameters:
  - size 12m model (compact for proprioceptive control)
  - replay_context=16 (longer RSSM warmup)
  - train_ratio=128 (aggressive replay for sample efficiency)
  - imag_horizon=15

Usage::

    # Basic training
    python model/skrl/train_dreamer.py --task Isaac-Drone-Racer-v0 --headless

    # With custom env count
    python model/skrl/train_dreamer.py --task Isaac-Drone-Racer-v0 --num_envs 64 --headless

    # Resume from checkpoint
    python model/skrl/train_dreamer.py --task Isaac-Drone-Racer-v0 --headless \\
        --checkpoint logs/dreamerv3/drone_racer/latest/checkpoint.ckpt
"""

from __future__ import annotations

import argparse
import os
import sys

# ── JAX / PyTorch GPU coexistence ───────────────────────────────────
# Must be set BEFORE importing JAX. Limits JAX to 30% of GPU memory so
# PyTorch (IsaacLab sim) can use the remaining 70%.
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.3")
# Prevent JAX from pre-allocating all GPU memory.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train DreamerV3 for drone racing.")
# Use default=None (not required=True) so AppLauncher.add_app_launcher_args()'s internal
# parse_known_args() does not fail before help flags are re-attached.
parser.add_argument("--task", type=str, default=None, help="Gym task ID (e.g., Isaac-Drone-Racer-v0).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of parallel environments.")
parser.add_argument("--seed", type=int, default=1, help="Random seed.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to DreamerV3 checkpoint to resume from.")
parser.add_argument("--steps", type=int, default=5_000_000, help="Total environment steps to train.")
parser.add_argument("--logdir", type=str, default=None, help="Override log directory.")
parser.add_argument(
    "--config_path",
    type=str,
    default=None,
    help="Path to dreamerv3_cfg.yaml (auto-detected if None).",
)

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.task is None:
    parser.error("the following arguments are required: --task")

# Strip Hydra args so they do not confuse downstream parsers.
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── Post-launch imports (IsaacSim must be initialized first) ────────
import random
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml

import isaaclab_tasks  # noqa: F401 — register IsaacLab tasks
from isaaclab.envs import DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab_tasks.utils.hydra import hydra_task_config

import tasks  # noqa: F401 — register custom drone racer tasks
from wrappers.dreamerv3_wrapper import DreamerV3Wrapper, OBS_DIM, ACTION_DIM


def _load_dreamer_config(config_path: str | None) -> dict:
    """Load DreamerV3 YAML config, falling back to the default location."""
    if config_path is None:
        config_path = os.path.join(
            os.path.dirname(__file__),
            "..", "..", "tasks", "drone_racer", "agents", "dreamerv3_cfg.yaml",
        )
    config_path = os.path.abspath(config_path)
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"DreamerV3 config not found: {config_path}")
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    print(f"[INFO] Loaded DreamerV3 config from: {config_path}")
    return cfg


def _build_dreamer_config(cfg: dict, logdir: str, steps: int, seed: int):
    """Build a DreamerV3 embodied.Config from our YAML dict.

    This translates our flat YAML into the nested config structure that
    DreamerV3's ``embodied.Config`` expects.
    """
    import dreamerv3
    from dreamerv3 import embodied

    # Start from DreamerV3 defaults for the chosen model size.
    config = embodied.Config(dreamerv3.configs["defaults"])
    config = config.update(dreamerv3.configs[cfg.get("model_size", "12m")])

    # Apply SkyDreamer / custom overrides.
    config = config.update({
        "logdir": logdir,
        "seed": seed,
        "run": {
            "steps": steps,
            "train_ratio": cfg.get("train_ratio", 128),
            "log_every": cfg.get("log_every", 1000),
            "eval_every": cfg.get("eval_every", 10000),
            "save_every": cfg.get("save_every", 50000),
        },
        "batch_size": cfg.get("batch_size", 16),
        "batch_length": cfg.get("batch_length", 64),
        "replay_context": cfg.get("replay_context", 16),
        "replay_size": cfg.get("replay_size", 1_000_000),
        "imag_horizon": cfg.get("imag_horizon", 15),
        "model_lr": cfg.get("model_lr", 1e-4),
        "actor_lr": cfg.get("actor_lr", 3e-5),
        "critic_lr": cfg.get("critic_lr", 3e-5),
        "opt_eps": cfg.get("opt_eps", 1e-8),
        "grad_clip": cfg.get("grad_clip", 1000.0),
        "kl_free": cfg.get("kl_free", 1.0),
        "actor_entropy": cfg.get("actor_entropy", 3e-4),
        "slow_target_update": cfg.get("slow_target_update", 0.02),
        "slow_target_fraction": cfg.get("slow_target_fraction", 0.95),
        "return_lambda": cfg.get("return_lambda", 0.95),
        "prefill": cfg.get("prefill", 5000),
        "encoder": {
            "mlp_keys": cfg.get("encoder", {}).get("mlp_keys", "vector"),
            "mlp_layers": cfg.get("encoder", {}).get("mlp_layers", 2),
            "mlp_units": cfg.get("encoder", {}).get("mlp_units", 512),
        },
        "decoder": {
            "mlp_keys": cfg.get("decoder", {}).get("mlp_keys", "vector"),
            "mlp_layers": cfg.get("decoder", {}).get("mlp_layers", 2),
            "mlp_units": cfg.get("decoder", {}).get("mlp_units", 512),
        },
    })

    return config


@hydra_task_config(args_cli.task, "skrl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg, agent_cfg: dict):
    """Configure the environment and DreamerV3, then run training.

    We reuse the Hydra task config resolution for env_cfg (same as PPO
    training), but ignore ``agent_cfg`` in favor of our DreamerV3 config.
    """
    # ── Environment setup ───────────────────────────────────────────
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.seed = args_cli.seed

    env = gym.make(args_cli.task, cfg=env_cfg)

    # ── DreamerV3 config ────────────────────────────────────────────
    dreamer_yaml = _load_dreamer_config(args_cli.config_path)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    logdir = args_cli.logdir or os.path.join(
        dreamer_yaml.get("logdir", "logs/dreamerv3/drone_racer"),
        f"{timestamp}_dreamerv3_{args_cli.task}",
    )
    logdir = os.path.abspath(logdir)
    print(f"[INFO] DreamerV3 logging to: {logdir}")

    config = _build_dreamer_config(
        dreamer_yaml,
        logdir=logdir,
        steps=args_cli.steps,
        seed=args_cli.seed,
    )

    # Save resolved config for reproducibility.
    os.makedirs(os.path.join(logdir, "params"), exist_ok=True)
    with open(os.path.join(logdir, "params", "dreamer_resolved.yaml"), "w") as f:
        yaml.dump(dict(config.flat), f, default_flow_style=False)

    # ── Wrap environment ────────────────────────────────────────────
    dreamer_env = DreamerV3Wrapper(env, env_index=0, action_repeat=1)

    # ── DreamerV3 agent + training loop ─────────────────────────────
    import dreamerv3
    from dreamerv3 import embodied

    # Construct the replay buffer.
    replay = embodied.replay.Uniform(
        length=config.batch_length,
        size=config.replay_size,
        directory=os.path.join(logdir, "replay"),
        online=True,
    )

    # Build the DreamerV3 agent.
    step = embodied.Counter()
    agent = dreamerv3.Agent(
        obs_space=dreamer_env.obs_space,
        act_space=dreamer_env.act_space,
        step=step,
        config=config,
    )

    # Resume from checkpoint if provided.
    checkpoint = embodied.Checkpoint()
    checkpoint.agent = agent
    checkpoint.replay = replay
    if args_cli.checkpoint:
        checkpoint.load(args_cli.checkpoint)
        print(f"[INFO] Resumed from checkpoint: {args_cli.checkpoint}")

    # Run the training loop (collect + train interleaved).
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
