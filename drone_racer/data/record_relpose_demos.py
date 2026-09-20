# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Record (relative-pose obs -> action) demonstrations from the flying policy.

The image-corner policy flies (81% clean) but its observation vanishes at close
range; a relative-pose policy would not, but cannot be warm-started from it
(different input) and stalls from scratch. So we distil: run the flying policy
on the augmented env (image corners AND relative pose), and record the relative
pose the policy did NOT use alongside the action it took. Supervised training on
these pairs (drone_racer/training/bc_relpose.py) yields a flying policy in the relative-pose
representation, without RL's from-scratch trap.

The augmented policy obs is [gravity(3) gyro(3) vel(3) gate_uv(12) next_gate_uv(12)
gate_ego(14)] = 47. The relative-pose obs is the subset [gravity, gyro, vel,
gate_ego] = indices 0:9 and 33:47 = 23, matching Q2-RelPose-v1's obs order.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", default="Isaac-Drone-Racer-Q2-RelPose-Aug-Play-v1")
parser.add_argument(
    "--checkpoint", default="checkpoints/local/q2_aigp_relpose_aug_seed.pt"
)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=1600)
parser.add_argument("--warmup", type=int, default=40)
parser.add_argument(
    "--out", default="/home/richik.pal/Desktop/Richik/data/relpose_demos.npz"
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import isaaclab_tasks  # noqa: F401
import torch
from isaaclab_tasks.utils import parse_env_cfg

import drone_racer  # noqa: F401

# relative-pose subset of the 47-D augmented policy obs
RELPOSE_IDX = list(range(9)) + list(range(33, 47))


def build_actor(state, device):
    idx = sorted(
        int(k.split(".")[1])
        for k in state
        if k.startswith("actor.") and k.endswith(".weight")
    )
    mods = []
    for pos, i in enumerate(idx):
        w = state[f"actor.{i}.weight"]
        lin = torch.nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data.copy_(w)
        lin.bias.data.copy_(state[f"actor.{i}.bias"])
        mods.append(lin)
        if pos < len(idx) - 1:
            mods.append(torch.nn.ReLU())
    return torch.nn.Sequential(*mods).to(device).eval()


def main() -> int:
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs
    )
    # Clean corners so the flying policy is at its best while we record.
    env_cfg.observations.policy.gate_uv.params["dropout_target"] = 0.0
    env_cfg.observations.policy.next_gate_uv.params["dropout_target"] = 0.0
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    dev = env.unwrapped.device

    ckpt = torch.load(args_cli.checkpoint, map_location=dev, weights_only=False)
    state = ckpt["model_state_dict"]
    actor = build_actor(state, dev)
    mean = state["actor_obs_normalizer._mean"].to(dev)
    std = state["actor_obs_normalizer._std"].to(dev)

    obs_dict, _ = env.reset()
    obs = obs_dict["policy"]
    relpose_buf, act_buf = [], []
    for step in range(args_cli.steps):
        with torch.no_grad():
            a = actor((obs - mean) / (std + 1e-2))
        if step >= args_cli.warmup:
            relpose_buf.append(obs[:, RELPOSE_IDX].cpu())
            act_buf.append(a.cpu())
        obs_dict, _, _, _, _ = env.step(a)
        obs = obs_dict["policy"]

    relpose = torch.cat(relpose_buf, 0).numpy().astype(np.float32)
    acts = torch.cat(act_buf, 0).numpy().astype(np.float32)
    np.savez_compressed(args_cli.out, obs=relpose, act=acts)
    print(
        f"[record] wrote {relpose.shape[0]} (obs {relpose.shape[1]}-D, act {acts.shape[1]}-D) -> {args_cli.out}"
    )
    print(
        f"[record] obs mean {relpose.mean(0)[:6].round(3)} ... std {relpose.std(0)[:6].round(3)}"
    )
    print(f"[record] act range [{acts.min():.2f}, {acts.max():.2f}]")
    env.close()
    return 0


if __name__ == "__main__":
    main()
    simulation_app.close()
