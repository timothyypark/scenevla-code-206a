"""Integration preflight for exact-map AIGP tape reference-state resets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Drone-Racer-Q2-AIGP-Robust-v1")
parser.add_argument(
    "--rail",
    type=Path,
    default=Path(__file__).resolve().parents[1]
    / "drone_racer/tracks/q2_aigp_tape_rail.json",
)
parser.add_argument("--num-envs", type=int, default=256)
parser.add_argument("--rounds", type=int, default=4)
parser.add_argument("--seed", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args(["--headless", *sys.argv[1:]])
simulation_app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import drone_racer  # noqa: F401, E402


def main() -> int:
    assert args.rail.is_file() and args.num_envs > 0 and args.rounds >= 2
    config = parse_env_cfg(args.task, num_envs=args.num_envs)
    config.seed = args.seed
    target = config.commands.target
    target.gate_lineup_distance = None
    target.rail_json = str(args.rail)
    target.replay_buffer_frac = 0.0
    target.rail_start_pad_frac = 0.15
    target.rail_uniform_gate_sampling = True
    config.events.randomize_gates = None
    config.observations.policy.enable_corruption = False

    print("[rail-check] constructing environment", flush=True)
    environment = gym.make(args.task, cfg=config).unwrapped
    print("[rail-check] environment ready", flush=True)
    command = environment.command_manager.get_term("target")
    robot = environment.scene["robot"]
    rail = json.loads(args.rail.read_text())
    rail_position = np.asarray(rail["p_enu"], dtype=np.float32)
    rail_velocity = np.asarray(rail["v_enu"], dtype=np.float32)
    rail_quaternion = np.asarray(rail["quat_wxyz"], dtype=np.float32)
    rail_angular_velocity = np.asarray(rail["omega_flu"], dtype=np.float32)
    rail_gate = np.asarray(rail["next_gate"], dtype=np.int64)

    position_errors: list[float] = []
    velocity_errors: list[float] = []
    attitude_errors: list[float] = []
    angular_velocity_errors: list[float] = []
    gate_matches: list[bool] = []
    sampled_gates: list[int] = []
    immediate_dones: list[bool] = []
    termination_counts = dict.fromkeys(environment.termination_manager.active_terms, 0)
    action = torch.zeros(
        environment.num_envs,
        environment.action_manager.total_action_dim,
        device=environment.device,
    )

    for round_index in range(args.rounds):
        print(f"[rail-check] reset {round_index + 1}/{args.rounds}", flush=True)
        environment.reset()
        print(f"[rail-check] measure {round_index + 1}/{args.rounds}", flush=True)
        position = (robot.data.root_pos_w - environment.scene.env_origins).cpu().numpy()
        velocity = robot.data.root_lin_vel_w.cpu().numpy()
        quaternion = robot.data.root_quat_w.cpu().numpy()
        angular_velocity = robot.data.root_ang_vel_b.cpu().numpy()
        gates = command.next_gate_idx.cpu().numpy().astype(np.int64)
        sampled_indices = command._last_rail_idx.cpu().numpy().astype(np.int64)
        for (
            sample_position,
            sample_velocity,
            sample_quaternion,
            sample_omega,
            sample_gate,
            nearest,
        ) in zip(
            position,
            velocity,
            quaternion,
            angular_velocity,
            gates,
            sampled_indices,
            strict=True,
        ):
            assert rail_gate[nearest] == sample_gate
            position_errors.append(
                float(np.linalg.norm(sample_position - rail_position[nearest]))
            )
            velocity_errors.append(
                float(np.linalg.norm(sample_velocity - rail_velocity[nearest]))
            )
            quaternion_dot = float(
                np.clip(
                    abs(np.dot(sample_quaternion, rail_quaternion[nearest])), 0.0, 1.0
                )
            )
            attitude_errors.append(2.0 * float(np.arccos(quaternion_dot)))
            angular_velocity_errors.append(
                float(np.linalg.norm(sample_omega - rail_angular_velocity[nearest]))
            )
            gate_matches.append(int(rail_gate[nearest]) == int(sample_gate))
            sampled_gates.append(int(sample_gate))
        _, _, terminated, truncated, _ = environment.step(action)
        immediate_dones.extend((terminated | truncated).cpu().numpy().tolist())
        for name in termination_counts:
            termination_counts[name] += int(
                environment.termination_manager.get_term(name).sum().item()
            )
        print(f"[rail-check] completed {round_index + 1}/{args.rounds}", flush=True)

    position_error = np.asarray(position_errors)
    velocity_error = np.asarray(velocity_errors)
    attitude_error = np.asarray(attitude_errors)
    angular_velocity_error = np.asarray(angular_velocity_errors)
    gate_match = np.asarray(gate_matches)
    gates = np.asarray(sampled_gates)
    immediate_done = np.asarray(immediate_dones)
    gate_histogram = np.bincount(gates, minlength=17).tolist()
    metrics = {
        "samples": int(gates.size),
        "position_error_median_m": float(np.median(position_error)),
        "position_error_max_m": float(np.max(position_error)),
        "velocity_error_median_mps": float(np.median(velocity_error)),
        "velocity_error_p99_mps": float(np.quantile(velocity_error, 0.99)),
        "attitude_error_median_rad": float(np.median(attitude_error)),
        "attitude_error_p99_rad": float(np.quantile(attitude_error, 0.99)),
        "angular_velocity_error_median_radps": float(np.median(angular_velocity_error)),
        "angular_velocity_error_p99_radps": float(
            np.quantile(angular_velocity_error, 0.99)
        ),
        "gate_match_fraction": float(np.mean(gate_match)),
        "immediate_done_fraction": float(np.mean(immediate_done)),
        "gate_histogram": gate_histogram,
        "termination_counts": termination_counts,
    }
    print(json.dumps(metrics, indent=2), flush=True)

    # Rail reset adds at most 0.3 m position and about 0.4 m/s velocity jitter.
    assert metrics["position_error_median_m"] < 0.45
    assert metrics["position_error_max_m"] < 0.75
    assert metrics["velocity_error_median_mps"] < 0.8
    assert metrics["velocity_error_p99_mps"] < 1.5
    assert metrics["attitude_error_p99_rad"] < 0.25
    assert metrics["angular_velocity_error_p99_radps"] < 0.4
    assert metrics["gate_match_fraction"] > 0.98
    assert metrics["immediate_done_fraction"] < 0.01
    # Random RSI must cover the course, not silently collapse onto pad states.
    assert sum(count > 0 for count in gate_histogram) >= 15
    environment.close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()
