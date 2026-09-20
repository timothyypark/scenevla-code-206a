# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Train a recurrent (GRU) RSL-RL agent for the drone racer task in IsaacSim.

This is the Q2 recurrent training path (docs/q2_vision_plan.md §4.3): RSL-RL's
``ActorCriticRecurrent`` provides the GRU memory plumbing that skrl lacks. The
skrl workflow (``drone_racer/training/skrl/train.py``) remains the default / 106B
lineage trainer. Agent configuration comes from the ``rsl_rl_cfg_entry_point``
registered in :mod:`drone_racer.envs` (see
``drone_racer/envs/agents/rsl_rl_ppo_cfg.py``).

W&B: pass ``--logger wandb`` to use RSL-RL's built-in writer; the Makefile
exports ``WANDB_DIR`` into the timestamped run-output dir as for skrl runs.

Usage::

    python drone_racer/training/rsl_rl/train.py --task <TASK> [OPTIONS]

    # Train the Q2 policy headless on 4096 envs
    python drone_racer/training/rsl_rl/train.py --task Isaac-Drone-Racer-Q2-v12 --headless --num_envs 8192

    # Resume the latest run of the experiment
    python drone_racer/training/rsl_rl/train.py --task Isaac-Drone-Racer-Q2-v12 --resume
"""

import argparse
import sys

from isaaclab.app import AppLauncher
from drone_racer.training.rsl_rl import cli_args
from drone_racer.utils.launcher_cli import add_isaac_launcher_args

parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--weights-only",
    action="store_true",
    help="Warm-start model weights while keeping the new optimizer and iteration state.",
)
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
cli_args.add_rsl_rl_args(parser)

add_isaac_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.video:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os
from datetime import datetime
import pytz

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import drone_racer  # noqa: F401

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Configure the environment and RSL-RL runner, then execute the training loop.

    Args:
        env_cfg: Hydra-resolved environment configuration (scene, sim params, etc.).
        agent_cfg: Hydra-resolved RSL-RL on-policy runner configuration.
    """
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations

    # certain randomizations occur in the environment initialization, so set the seed here
    env_cfg.seed = agent_cfg.seed

    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"
        # seed diversity across ranks
        agent_cfg.seed += app_launcher.local_rank
        env_cfg.seed = agent_cfg.seed

    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # TODO(ckwolfe): Make the timezone configurable instead of hardcoding US/Pacific.
    tz = pytz.timezone('US/Pacific')
    log_dir = datetime.now(tz).strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)
    env_cfg.log_dir = log_dir

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # resolve the resume path before the new log_dir is populated: an explicit
    # --checkpoint is a file path (skrl-train semantics); --resume picks the
    # latest matching checkpoint of the experiment.
    if args_cli.checkpoint:
        resume_path = os.path.abspath(args_cli.checkpoint)
    elif agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    else:
        resume_path = None

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # Optional: stream live per-env poses to a viser viewer (drone_racer.viz).
    # No-op unless AIGP_VISER_BUS names a bus path.
    from drone_racer.viz.publisher import maybe_wrap

    env = maybe_wrap(env)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    runner.add_git_repo_to_log(__file__)
    if resume_path:
        print(f"[INFO] Loading model checkpoint from: {resume_path}")
        if args_cli.weights_only:
            checkpoint = torch.load(resume_path, weights_only=False, map_location=agent_cfg.device)
            runner.alg.policy.load_state_dict(checkpoint["model_state_dict"])
            print("[INFO] Loaded policy weights only; optimizer and iteration start fresh")
        else:
            runner.load(resume_path)

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
