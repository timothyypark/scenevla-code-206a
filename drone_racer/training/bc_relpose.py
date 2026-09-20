#!/usr/bin/env python3
# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Behavior-clone the flying policy's actions into a relative-pose actor.

Reads (relpose_obs -> action) demos from drone_racer/data/record_relpose_demos.py and
supervised-trains the Q2-RelPose runner's actor to reproduce them, then saves an
rsl_rl checkpoint that RL fine-tuning (train.py --checkpoint ... --weights-only)
loads directly. Building the real runner guarantees the state-dict shapes/keys
match; only the actor + its observation normalizer are trained (the critic
retrains during RL).
"""

from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher
from drone_racer.training.rsl_rl import cli_args  # safe before app launch (as in play.py)

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", default="Isaac-Drone-Racer-Q2-RelPose-v1")
parser.add_argument("--demos", default="/home/richik.pal/Desktop/Richik/data/relpose_demos.npz")
parser.add_argument("--out", default="checkpoints/local/q2_relpose_bc.pt")
parser.add_argument("--epochs", type=int, default=40)
parser.add_argument("--batch", type=int, default=4096)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--num_envs", type=int, default=64)  # tiny: only to build the runner
cli_args.add_rsl_rl_args(parser)  # --resume/--load_run/--checkpoint/--logger for update_rsl_rl_cfg
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import gymnasium as gym  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import isaaclab_tasks  # noqa: F401,E402
from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from drone_racer.training.rsl_rl import cli_args  # noqa: E402
import drone_racer  # noqa: F401,E402


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    device = env.unwrapped.device

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
    policy = runner.alg.policy

    d = np.load(args_cli.demos)
    obs = torch.as_tensor(d["obs"], dtype=torch.float32, device=device)
    # The incumbent plant hard-clips the actor output (squash_blend=0), so the
    # effective commanded action is clip(a, -1, 1); clone that, not the raw output.
    act = torch.as_tensor(d["act"], dtype=torch.float32, device=device).clamp_(-1.0, 1.0)
    print(f"[bc] demos: obs {tuple(obs.shape)}, act {tuple(act.shape)} (clamped to [-1,1])")

    # Prime the actor observation normalizer from the demo statistics.
    norm = policy.actor_obs_normalizer
    norm._mean.copy_(obs.mean(0, keepdim=True))
    var = obs.var(0, unbiased=False, keepdim=True).clamp_min(1e-8)
    norm._var.copy_(var)
    norm._std.copy_(var.sqrt())
    norm.count.fill_(float(obs.shape[0]))

    opt = torch.optim.Adam(policy.actor.parameters(), lr=args_cli.lr)
    n = obs.shape[0]
    for ep in range(args_cli.epochs):
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for i in range(0, n, args_cli.batch):
            idx = perm[i : i + args_cli.batch]
            with torch.no_grad():
                x = norm(obs[idx])
            pred = policy.actor(x)
            loss = torch.nn.functional.mse_loss(pred, act[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * idx.shape[0]
        if ep % 5 == 0 or ep == args_cli.epochs - 1:
            print(f"[bc] epoch {ep:3d}  mse {tot / n:.5f}")

    # Save the state-dict directly (runner.save needs a learn()-initialised logger).
    # This is exactly what train.py --weights-only loads.
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "optimizer_state_dict": runner.alg.optimizer.state_dict(),
            "iter": 0,
            "infos": None,
        },
        args_cli.out,
    )
    print(f"[bc] saved rsl_rl checkpoint -> {args_cli.out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
