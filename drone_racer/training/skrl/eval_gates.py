# Copyright (c) 2025, C.K. Wolfe
# Gate-completion evaluation harness for the 106B skrl policy.
# Mirrors play.py setup but reads command-term gate progress across many envs.

import argparse

from isaaclab.app import AppLauncher
from drone_racer.utils.launcher_cli import add_isaac_launcher_args

parser = argparse.ArgumentParser(description="Evaluate gate completion of a trained skrl agent.")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--task", type=str, default="Isaac-Drone-Racer-Q1-106B-Play-v7")
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--ml_framework", type=str, default="torch", choices=["torch", "jax", "jax-numpy"])
parser.add_argument("--algorithm", type=str, default="PPO", choices=["AMP", "PPO", "IPPO", "MAPPO"])
parser.add_argument("--max_steps", type=int, default=4200, help="Max sim steps to run (>=1 episode = 4000).")
add_isaac_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import skrl
import torch
from packaging import version

from drone_racer.utils import SKRL_MIN_VERSION

if version.parse(skrl.__version__) < version.parse(SKRL_MIN_VERSION):
    skrl.logger.error(f"Unsupported skrl version: {skrl.__version__}.")
    exit()

from drone_racer.training.skrl.runner_106b import Runner106B as Runner

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path, load_cfg_from_registry, parse_env_cfg

import gymnasium as gym
import os

import drone_racer  # noqa: F401

algorithm = args_cli.algorithm.lower()


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs,
                            use_fabric=not args_cli.disable_fabric)
    try:
        experiment_cfg = load_cfg_from_registry(args_cli.task, f"skrl_{algorithm}_cfg_entry_point")
    except ValueError:
        experiment_cfg = load_cfg_from_registry(args_cli.task, "skrl_cfg_entry_point")

    resume_path = os.path.abspath(args_cli.checkpoint)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    if isinstance(env.unwrapped, DirectMARLEnv) and algorithm in ["ppo"]:
        env = multi_agent_to_single_agent(env)

    base_env = env.unwrapped
    env = SkrlVecEnvWrapper(env, ml_framework=args_cli.ml_framework)

    experiment_cfg["trainer"]["close_environment_at_exit"] = False
    experiment_cfg["agent"]["experiment"]["write_interval"] = 0
    experiment_cfg["agent"]["experiment"]["checkpoint_interval"] = 0
    runner = Runner(env, experiment_cfg)
    print(f"[EVAL] Loading checkpoint: {resume_path}")
    runner.agent.load(resume_path)
    runner.agent.set_running_mode("eval")

    cmd = base_env.command_manager.get_term("target")
    num_gates = int(cmd.num_gates)
    N = args_cli.num_envs
    device = base_env.device
    print(f"[EVAL] num_gates on track = {num_gates}, num_envs = {N}")

    # Per-env accounting for the FIRST completed episode of each env.
    best_this_ep = torch.zeros(N, dtype=torch.long, device=device)
    completed_this_ep = torch.zeros(N, dtype=torch.bool, device=device)
    ep_recorded = torch.zeros(N, dtype=torch.bool, device=device)  # first-episode result locked in
    rec_gates = torch.full((N,), -1, dtype=torch.long, device=device)
    rec_complete = torch.zeros(N, dtype=torch.bool, device=device)

    obs, _ = env.reset()
    for step in range(args_cli.max_steps):
        with torch.inference_mode():
            outputs = runner.agent.act(obs, timestep=0, timesteps=0)
            actions = outputs[-1].get("mean_actions", outputs[0])
            obs, rew, terminated, truncated, info = env.step(actions)

        gpc = cmd.gates_passed_count.long()
        best_this_ep = torch.maximum(best_this_ep, gpc)
        completed_this_ep = completed_this_ep | cmd.track_completed

        done = (terminated | truncated).view(-1).bool()
        newly = done & (~ep_recorded)
        if newly.any():
            rec_gates[newly] = best_this_ep[newly]
            rec_complete[newly] = completed_this_ep[newly]
            ep_recorded[newly] = True
        # reset per-episode trackers for envs that ended
        best_this_ep[done] = 0
        completed_this_ep[done] = False

        if ep_recorded.all():
            print(f"[EVAL] all {N} envs completed their first episode by step {step+1}")
            break

    # Fallback: for envs that never terminated within max_steps, use running best.
    unrec = ~ep_recorded
    if unrec.any():
        rec_gates[unrec] = best_this_ep[unrec]
        rec_complete[unrec] = completed_this_ep[unrec]

    g = rec_gates.cpu()
    c = rec_complete.cpu()
    print("\n========== GATE COMPLETION EVAL ==========")
    print(f"num_gates (full track) : {num_gates}")
    print(f"envs evaluated         : {N}")
    print(f"gates passed  mean     : {g.float().mean().item():.3f}")
    print(f"gates passed  median   : {int(g.median().item())}")
    print(f"gates passed  max      : {int(g.max().item())}")
    print(f"gates passed  min      : {int(g.min().item())}")
    print(f"track completion rate  : {c.float().mean().item():.3f}  ({int(c.sum().item())}/{N})")
    print("histogram gates_passed -> count:")
    for k in range(0, int(g.max().item()) + 1):
        print(f"   {k:2d} gates : {int((g == k).sum().item())}")
    print("==========================================\n")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
