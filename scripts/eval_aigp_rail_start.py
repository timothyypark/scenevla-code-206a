#!/usr/bin/env python3
"""Evaluate a PPO checkpoint from AIGP tape-derived crossing states."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from drone_racer.rl.rsl_rl import cli_args
from drone_racer.utils.launcher_cli import add_isaac_launcher_args
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--rail",
    type=Path,
    default=Path(__file__).resolve().parents[1]
    / "drone_racer/tracks/q2_aigp_tape_rail.json",
)
parser.add_argument("--task", default="Isaac-Drone-Racer-Q2-AIGP-Robust-Play-v1")
parser.add_argument("--num-envs", type=int, default=256)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--horizon-s", type=float, default=8.0)
parser.add_argument("--noise", action="store_true")
parser.add_argument("--json-out", type=Path)
parser.add_argument("--observation-reference", type=Path)
parser.add_argument("--observation-quantile", type=float, default=0.001)
parser.add_argument("--next-gate-scale", type=float, default=1.0)
parser.add_argument("--next-gate-coordinate-limit", type=float, default=1.0)
parser.add_argument("--next-gate-angular-blend", type=float, default=0.0)
parser.add_argument("--rate-action-scale", type=float, nargs=3, default=(1.0, 1.0, 1.0))
cli_args.add_rsl_rl_args(parser)
add_isaac_launcher_args(parser)
args, hydra_args = parser.parse_known_args(["--headless", *sys.argv[1:]])
sys.argv = [sys.argv[0], *hydra_args]

checkpoint = Path(args.checkpoint)
assert checkpoint.is_file() and args.rail.is_file()
assert args.num_envs > 0 and args.horizon_s > 0.0
assert 0.0 <= args.observation_quantile < 0.5
assert 0.0 <= args.next_gate_scale <= 1.0
assert args.next_gate_coordinate_limit >= 1.0
assert 0.0 <= args.next_gate_angular_blend <= 1.0
assert all(0.0 < scale <= 1.0 for scale in args.rate_action_scale)

simulation_app = AppLauncher(args).app

import drone_racer  # noqa: F401
import gymnasium as gym
import torch
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config
from rsl_rl.runners import OnPolicyRunner


@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg) -> None:
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args)
    agent_cfg.seed = args.seed
    env_cfg.seed = args.seed
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.episode_length_s = max(env_cfg.episode_length_s, args.horizon_s)
    env_cfg.observations.policy.enable_corruption = args.noise

    target = env_cfg.commands.target
    target.gate_lineup_distance = None
    target.rail_json = str(args.rail.resolve())
    target.replay_buffer_frac = 0.0
    target.rail_start_pad_frac = 0.0
    env_cfg.observations.policy.next_gate_uv.params["coordinate_limit"] = (
        args.next_gate_coordinate_limit
    )
    env_cfg.observations.policy.next_gate_uv.params["angular_fallback_blend"] = (
        args.next_gate_angular_blend
    )
    target.rail_uniform_gate_sampling = True
    env_cfg.events.reset_base = None
    env_cfg.events.randomize_gates = None

    environment = gym.make(args.task, cfg=env_cfg)
    environment = RslRlVecEnvWrapper(environment, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(
        environment, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device
    )
    runner.load(str(checkpoint.resolve()))
    policy = runner.get_inference_policy(device=environment.unwrapped.device)

    unwrapped = environment.unwrapped
    command = unwrapped.command_manager.get_term("target")
    robot = unwrapped.scene["robot"]
    dt = float(unwrapped.step_dt)
    horizon = int(args.horizon_s / dt)
    num_gates = int(command.num_gates)
    device = unwrapped.device

    observation = environment.get_observations()
    observation_low: torch.Tensor | None = None
    observation_high: torch.Tensor | None = None
    observation_reference_width = 0
    if args.observation_reference is not None:
        reference = torch.load(
            args.observation_reference, map_location=device, weights_only=False
        )["observation"]
        assert reference.ndim == 2
        observation_reference_width = reference.shape[1]
        assert observation_reference_width <= observation["policy"].shape[-1]
        observation_low = torch.quantile(reference, args.observation_quantile, dim=0)
        observation_high = torch.quantile(
            reference, 1.0 - args.observation_quantile, dim=0
        )
    start_gate = command.next_gate_idx.long().clone()
    gates_advanced = torch.zeros(args.num_envs, dtype=torch.long, device=device)
    steps_alive = torch.zeros(args.num_envs, dtype=torch.long, device=device)
    settled = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
    completed = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
    peak_omega = torch.zeros(args.num_envs, device=device)
    term_names = list(unwrapped.termination_manager.active_terms)
    cause = torch.zeros(args.num_envs, dtype=torch.long, device=device)

    for _ in range(horizon):
        live = ~settled
        with torch.inference_mode():
            observation["policy"][..., 21:33] *= args.next_gate_scale
            if observation_low is not None and observation_high is not None:
                policy_observation = observation["policy"]
                policy_observation[..., :observation_reference_width] = torch.maximum(
                    torch.minimum(
                        policy_observation[..., :observation_reference_width],
                        observation_high,
                    ),
                    observation_low,
                )
            action = policy(observation)
            action[..., :3] *= torch.tensor(args.rate_action_scale, device=device)
            observation, _, done, _ = environment.step(action)
        gates_advanced = torch.where(
            live,
            torch.maximum(gates_advanced, command.gates_passed_count.long()),
            gates_advanced,
        )
        steps_alive = torch.where(live, steps_alive + 1, steps_alive)
        peak_omega = torch.where(
            live,
            torch.maximum(peak_omega, robot.data.root_ang_vel_b.norm(dim=-1)),
            peak_omega,
        )
        completed |= live & unwrapped.termination_manager.get_term("track_complete")
        for index, name in enumerate(term_names, start=1):
            fired = live & unwrapped.termination_manager.get_term(name) & (cause == 0)
            cause = torch.where(fired, torch.full_like(cause, index), cause)
        settled |= done.bool()
        if bool(settled.all()):
            break

    possible = (num_gates - start_gate).clamp_min(1)
    recovery_fraction = gates_advanced.float() / possible.float()
    result: dict[str, object] = {
        "checkpoint": str(checkpoint.resolve()),
        "seed": args.seed,
        "attempts": args.num_envs,
        "noise": args.noise,
        "horizon_s": args.horizon_s,
        "next_gate_scale": args.next_gate_scale,
        "next_gate_coordinate_limit": args.next_gate_coordinate_limit,
        "next_gate_angular_blend": args.next_gate_angular_blend,
        "rate_action_scale": args.rate_action_scale,
        "observation_reference": (
            str(args.observation_reference.resolve())
            if args.observation_reference is not None
            else None
        ),
        "mean_gates_advanced": float(gates_advanced.float().mean()),
        "median_gates_advanced": int(gates_advanced.median()),
        "mean_recovery_fraction": float(recovery_fraction.mean()),
        "remaining_course_completion_fraction": float(completed.float().mean()),
        "survival_1s_fraction": float((steps_alive.float() * dt >= 1.0).float().mean()),
        "survival_3s_fraction": float((steps_alive.float() * dt >= 3.0).float().mean()),
        "peak_omega_p99_radps": float(torch.quantile(peak_omega, 0.99)),
        "termination_fraction": {
            name: float((cause == index).float().mean())
            for index, name in enumerate(term_names, start=1)
        },
        "by_start_gate": {},
    }
    by_gate: dict[str, object] = {}
    for gate in range(num_gates):
        selected = start_gate == gate
        if not bool(selected.any()):
            continue
        by_gate[str(gate + 1)] = {
            "attempts": int(selected.sum()),
            "mean_gates_advanced": float(gates_advanced[selected].float().mean()),
            "survival_1s_fraction": float(
                (steps_alive[selected].float() * dt >= 1.0).float().mean()
            ),
            "completion_fraction": float(completed[selected].float().mean()),
        }
    result["by_start_gate"] = by_gate
    print("RAILEVAL_JSON " + json.dumps(result, sort_keys=True), flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")
    environment.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
