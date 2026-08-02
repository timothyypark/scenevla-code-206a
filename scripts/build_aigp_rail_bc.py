#!/usr/bin/env python3
"""Build exact PPO observations and Isaac-native flatness actions on a rail."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
repo = Path(__file__).resolve().parents[1]
parser.add_argument("--task", default="Isaac-Drone-Racer-Q2-AIGP-Robust-Play-v1")
parser.add_argument(
    "--rail", type=Path, default=repo / "drone_racer/tracks/q2_aigp_tape_rail.json"
)
parser.add_argument("--output", type=Path, default=repo / "outputs/aigp_rail_bc.pt")
parser.add_argument("--num-envs", type=int, default=256)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args(["--headless", *sys.argv[1:]])
assert args.rail.is_file() and args.num_envs > 0
simulation_app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch
from isaaclab_tasks.utils import parse_env_cfg

import drone_racer  # noqa: F401


def invert_thrust_curve(
    target: np.ndarray, curve: tuple[float, float, float]
) -> np.ndarray:
    """Map target thrust/weight to the policy's normalized collective action."""
    quadratic, linear, offset = curve
    if abs(quadratic) < 1e-9:
        stick = np.clip((target - offset) / linear, 0.0, 1.0)
    else:
        discriminant = np.maximum(
            linear * linear + 4.0 * quadratic * (target - offset), 0.0
        )
        stick = np.clip((-linear + np.sqrt(discriminant)) / (2.0 * quadratic), 0.0, 1.0)
    return np.clip(2.0 * stick - 1.0, -1.0, 1.0)


def flatness_actions(
    sample_time: np.ndarray,
    velocity_enu: np.ndarray,
    omega_flu: np.ndarray,
    max_rates: np.ndarray,
    curve: tuple[float, float, float],
) -> np.ndarray:
    """Convert the rail's coherent flatness state into Isaac CTBR feedforward."""
    assert np.all(np.diff(sample_time) > 0.0)
    acceleration = np.gradient(velocity_enu, sample_time, axis=0, edge_order=2)
    specific_thrust = acceleration + np.asarray([0.0, 0.0, 9.81])
    thrust_weight = np.linalg.norm(specific_thrust, axis=1) / 9.81
    normalized_rates = np.clip(omega_flu / max_rates, -1.0, 1.0)
    normalized_thrust = invert_thrust_curve(thrust_weight, curve)
    return np.column_stack([normalized_rates, normalized_thrust]).astype(np.float32)


def main() -> None:
    config = parse_env_cfg(args.task, num_envs=args.num_envs)
    config.observations.policy.enable_corruption = False
    config.events.randomize_gates = None
    environment = gym.make(args.task, cfg=config).unwrapped
    robot = environment.scene["robot"]
    command = environment.command_manager.get_term("target")
    action_config = environment.action_manager.get_term("control_action").cfg
    rail = json.loads(args.rail.read_text())
    position = torch.tensor(
        rail["p_enu"], dtype=torch.float32, device=environment.device
    )
    velocity = torch.tensor(
        rail["v_enu"], dtype=torch.float32, device=environment.device
    )
    quaternion = torch.tensor(
        rail["quat_wxyz"], dtype=torch.float32, device=environment.device
    )
    omega = torch.tensor(
        rail["omega_flu"], dtype=torch.float32, device=environment.device
    )
    gate = torch.tensor(rail["next_gate"], dtype=torch.int32, device=environment.device)
    sample_time = np.asarray(rail["tau"], dtype=np.float64)
    count = position.shape[0]
    observations: list[torch.Tensor] = []

    for start in range(0, count, args.num_envs):
        indices = torch.arange(
            start, start + args.num_envs, device=environment.device
        ).clamp_max(count - 1)
        origins = environment.scene.env_origins
        pose = torch.cat([position[indices] + origins, quaternion[indices]], dim=-1)
        world_omega = torch.zeros_like(omega[indices])
        from isaaclab.utils.math import quat_apply

        world_omega[:] = quat_apply(quaternion[indices], omega[indices])
        root_velocity = torch.cat([velocity[indices], world_omega], dim=-1)
        robot.write_root_pose_to_sim(pose)
        robot.write_root_velocity_to_sim(root_velocity)
        command.next_gate_idx[:] = gate[indices]
        command.prev_robot_pos_w[:] = pose[:, :3]
        command._refresh_gate_targets(command.env_ids)
        policy_observation = environment.observation_manager.compute()["policy"]
        observations.append(
            policy_observation[: min(args.num_envs, count - start)].cpu()
        )

    observation = torch.cat(observations)
    action = torch.from_numpy(
        flatness_actions(
            sample_time,
            np.asarray(rail["v_enu"], dtype=np.float64),
            np.asarray(rail["omega_flu"], dtype=np.float64),
            np.asarray(action_config.max_body_rates, dtype=np.float64),
            tuple(action_config.thrust_curve),
        )
    )
    assert observation.shape == (count, 33) and action.shape == (count, 4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "observation": observation,
            "expert_action": action,
            "next_gate": gate.cpu(),
            "time_s": torch.from_numpy(sample_time),
            "metadata": {
                "rail": str(args.rail.resolve()),
                "action_source": "rail differential-flatness feedforward",
            },
        },
        args.output,
    )
    print(f"saved {count} pairs to {args.output}", flush=True)
    environment.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
