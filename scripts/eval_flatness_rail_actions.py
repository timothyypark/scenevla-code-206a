#!/usr/bin/env python3
"""Roll flatness actions from many rail states and measure trajectory error."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Drone-Racer-Q2-AIGP-Robust-Play-v1")
parser.add_argument("--rail", type=Path, required=True)
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--num-envs", type=int, default=64)
parser.add_argument("--horizon-s", type=float, default=1.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args(["--headless", *sys.argv[1:]])
assert args.rail.is_file() and args.data.is_file()
assert args.num_envs > 0 and args.horizon_s > 0.0
simulation_app = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab.utils.math import quat_apply
from isaaclab_tasks.utils import parse_env_cfg

import drone_racer  # noqa: F401


def main() -> None:
    rail = json.loads(args.rail.read_text())
    data = torch.load(args.data, map_location="cpu", weights_only=False)
    position = torch.tensor(rail["p_enu"], dtype=torch.float32)
    velocity = torch.tensor(rail["v_enu"], dtype=torch.float32)
    quaternion = torch.tensor(rail["quat_wxyz"], dtype=torch.float32)
    omega = torch.tensor(rail["omega_flu"], dtype=torch.float32)
    gate = torch.tensor(rail["next_gate"], dtype=torch.int32)
    action = data["expert_action"].to(torch.float32)
    assert len(position) == len(action)

    config = parse_env_cfg(args.task, num_envs=args.num_envs)
    config.observations.policy.enable_corruption = False
    config.events.randomize_gates = None
    for term in (
        "time_out",
        "flyaway",
        "collision",
        "stalled",
        "track_complete",
        "floor",
        "reverse_gate",
    ):
        setattr(config.terminations, term, None)
    environment = gym.make(args.task, cfg=config)
    unwrapped = environment.unwrapped
    robot = unwrapped.scene["robot"]
    command = unwrapped.command_manager.get_term("target")
    steps = round(args.horizon_s / unwrapped.step_dt)
    assert steps > 0 and steps < len(position)
    starts = torch.linspace(
        0, len(position) - steps - 1, args.num_envs, dtype=torch.long
    )
    device = unwrapped.device
    starts_device = starts.to(device)
    origins = unwrapped.scene.env_origins
    pose = torch.cat(
        [position[starts].to(device) + origins, quaternion[starts].to(device)], dim=-1
    )
    world_omega = quat_apply(quaternion[starts].to(device), omega[starts].to(device))
    root_velocity = torch.cat([velocity[starts].to(device), world_omega], dim=-1)
    robot.write_root_pose_to_sim(pose)
    robot.write_root_velocity_to_sim(root_velocity)
    command.next_gate_idx[:] = gate[starts].to(device)
    command.prev_robot_pos_w[:] = pose[:, :3]
    command._refresh_gate_targets(command.env_ids)

    error_history: list[torch.Tensor] = []
    for step in range(steps):
        index = starts_device + step
        environment.step(action[index.cpu()].to(device))
        expected = position[index.cpu()].to(device) + origins
        error_history.append(
            torch.linalg.vector_norm(robot.data.root_pos_w - expected, dim=1)
        )

    error = torch.stack(error_history).cpu()
    final = error[-1]
    result = {
        "attempts": args.num_envs,
        "horizon_s": args.horizon_s,
        "median_final_error_m": float(final.median()),
        "p95_final_error_m": float(torch.quantile(final, 0.95)),
        "median_all_error_m": float(error.median()),
        "p95_all_error_m": float(torch.quantile(error, 0.95)),
    }
    print(json.dumps(result, indent=2), flush=True)
    environment.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
