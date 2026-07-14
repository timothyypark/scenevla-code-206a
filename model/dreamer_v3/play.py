# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Run a trained DreamerV3 policy in IsaacSim (evaluation loop).

Loads agent weights from a checkpoint produced by ``model/dreamer_v3/train.py``.
Use the same ``dreamerv3_cfg.yaml`` (or defaults) as training so network sizes match.

Usage::

    python model/dreamer_v3/play.py --task Isaac-Drone-Racer-Play-v0 \\
        --checkpoint logs/dreamerv3/drone_racer/<run>/checkpoint.ckpt
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.3")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from isaaclab.app import AppLauncher
from utils.launcher_cli import add_isaac_launcher_args

parser = argparse.ArgumentParser(description="Play DreamerV3 checkpoint in IsaacSim.")
parser.add_argument("--task", type=str, default=None, help="Gym task ID (e.g., Isaac-Drone-Racer-Play-v0).")
parser.add_argument("--num_envs", type=int, default=1, help="Parallel envs (use 1 for Dreamer).")
parser.add_argument("--seed", type=int, default=1, help="Random seed.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to DreamerV3 checkpoint (file or dir).")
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
if not args_cli.checkpoint:
    parser.error("the following arguments are required: --checkpoint")

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from datetime import datetime

import gymnasium as gym
import jax
import numpy as np
import yaml

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab_tasks.utils.hydra import hydra_task_config

import tasks  # noqa: F401

import dreamerv3
from dreamerv3 import embodied

from model.dreamer_v3.config_helpers import build_dreamer_config, load_dreamer_yaml
from model.dreamer_v3.wrapper import DreamerV3Wrapper


def _checkpoint_run_dir(ckpt: str) -> str:
    path = os.path.abspath(ckpt)
    if os.path.isfile(path):
        return os.path.dirname(path)
    return path


def _maybe_merge_resolved_yaml(config: embodied.Config, run_dir: str) -> embodied.Config:
    resolved = os.path.join(run_dir, "params", "dreamer_resolved.yaml")
    if not os.path.isfile(resolved):
        return config
    with open(resolved, "r") as f:
        flat = yaml.safe_load(f)
    if not flat:
        return config
    print(f"[INFO] Merging resolved config from: {resolved}")
    try:
        return config.update(flat)
    except Exception as exc:
        print(f"[WARN] Could not merge resolved YAML (using YAML + defaults only): {exc}")
        return config


@hydra_task_config(args_cli.task, "skrl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg, agent_cfg: dict):
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.seed = args_cli.seed

    env = gym.make(args_cli.task, cfg=env_cfg)
    dreamer_env = DreamerV3Wrapper(env, env_index=0, action_repeat=1)

    run_dir = _checkpoint_run_dir(args_cli.checkpoint)
    dreamer_yaml = load_dreamer_yaml(args_cli.config_path)
    logdir = dreamer_yaml.get("logdir", "logs/dreamerv3/drone_racer")
    logdir = os.path.join(os.path.abspath(logdir), f"play_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}")
    os.makedirs(logdir, exist_ok=True)

    config = build_dreamer_config(
        dreamer_yaml,
        logdir=logdir,
        steps=1,
        seed=args_cli.seed,
    )
    config = _maybe_merge_resolved_yaml(config, run_dir)

    step = embodied.Counter()
    agent = dreamerv3.Agent(
        obs_space=dreamer_env.obs_space,
        act_space=dreamer_env.act_space,
        step=step,
        config=config,
    )

    cp = embodied.Checkpoint()
    cp.agent = agent
    try:
        cp.load(args_cli.checkpoint, keys=["agent"])
    except TypeError:
        cp.load(args_cli.checkpoint)

    def policy(carry, obs, mode="eval"):
        carry, act, out = agent.policy(carry, obs, mode=mode)
        act_np = jax.tree.map(lambda x: np.asarray(x, dtype=np.float32), act)
        return carry, act_np, out

    driver = embodied.Driver([lambda: dreamer_env], parallel=False)
    driver.reset(agent.init_policy)

    print("[INFO] DreamerV3 play loop (close the app or stop the sim to exit).")
    while simulation_app.is_running():
        driver(policy, steps=10)

    driver.close()
    env.close()
    print("[INFO] DreamerV3 play finished.")


if __name__ == "__main__":
    main()
    simulation_app.close()
