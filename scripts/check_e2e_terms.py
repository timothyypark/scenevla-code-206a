# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Does the E2E task's new machinery mean what it is supposed to mean?

The training log reports each reward term's episode total, which tells you a
term is firing but not whether it is firing for the right reason. Three of the
E2E task's pieces have a claim attached that a number in the log cannot check:

* ``progress_side_routed`` re-aims at a routing waypoint only when the drone is
  PAST the gate plane. If the gate-frame sign convention were inverted, it
  would route on every approach step instead and the main shaping signal would
  be pointing sideways for the whole episode.
* the gate SQUARE observations should describe a gate of the right size at a
  plausible range, and should move when gate DR moves the gates.
* a reset should not book a passage, a miss or a reverse crossing on its first
  step (the ``prev_robot_pos_w`` re-anchor).

Run it against the training task; it steps with zero actions, which is enough
because all three claims are about geometry, not about flying.

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=.:scripts \
      vendor/env_isaaclab5/bin/python scripts/check_e2e_terms.py
"""
from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="Isaac-Drone-Racer-Q2-E2E-v10")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=120)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args(["--headless"] + __import__("sys").argv[1:])
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import drone_racer.envs  # noqa: F401,E402


def main() -> None:
    cfg = parse_env_cfg(args.task, num_envs=args.num_envs)
    env = gym.make(args.task, cfg=cfg).unwrapped
    cmd = env.command_manager.get_term("target")
    obs, _ = env.reset()

    zero = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    past_plane_steps = 0
    total_steps = 0
    first_step_events = 0
    square_edges: list[float] = []
    square_ranges: list[float] = []

    for step in range(args.steps):
        obs, _, _, _, _ = env.step(zero)

        gate_pos, gate_quat = cmd.command[:, :3], cmd.command[:, 3:7]
        local = math_utils.quat_apply(
            math_utils.quat_inv(gate_quat), env.scene["robot"].data.root_pos_w - gate_pos
        )
        past_plane_steps += int((local[:, 0] > 0).sum())
        total_steps += env.num_envs

        # The target square occupies obs dims 15:27 (3 + 9 + 3 before it).
        corners = obs["policy"][:, 15:27].reshape(env.num_envs, 4, 3)
        edges = (corners - corners.roll(1, dims=1)).norm(dim=-1)
        square_edges.append(float(edges.mean()))
        square_ranges.append(float(corners.mean(dim=1).norm(dim=-1).mean()))

        if step == 0:
            first_step_events = int(
                (cmd.gate_passed | cmd.gate_missed
                 | env.termination_manager.get_term("reverse_gate")).sum()
            )

    print("\n================ E2E term check ================")
    print(f"steps x envs                     : {total_steps}")
    print(f"drone PAST the gate plane        : {100.0 * past_plane_steps / total_steps:.1f}% of steps")
    print("   (expect a small minority — the routing branch is the exception,")
    print("    not the rule. Near 100% would mean the sign convention is flipped.)")
    print(f"target square mean edge length   : {sum(square_edges) / len(square_edges):.3f} m")
    print(f"   (expect ~{cfg.commands.target.gate_inner_half_width * 2:.2f} m — the flyable opening)")
    print(f"target square mean range         : {sum(square_ranges) / len(square_ranges):.2f} m")
    print(f"gate/miss/reverse on reset step  : {first_step_events} envs")
    print("   (expect 0 — a teleport must not be read as a gate crossing.)")

    scale = getattr(env, "gate_scale", None)
    if scale is not None:
        print(f"per-env course scale             : {float(scale.min()):.4f} .. {float(scale.max()):.4f}")
        gates = env.scene["track"].data.object_link_pos_w - env.scene.env_origins.unsqueeze(1)
        spread = gates.std(dim=0).norm(dim=-1)
        print(f"per-gate position spread across envs: {float(spread.min()):.2f} .. {float(spread.max()):.2f} m")
        print("   (nonzero everywhere = every environment really is a different track;")
        print("    largest at the far gates, where the course-wide scale bites hardest.)")
    else:
        print("gate DR                          : OFF for this task")

    env.close()


if __name__ == "__main__":
    main()
    app.close()
