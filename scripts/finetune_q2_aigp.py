#!/usr/bin/env python3
"""Continue the exact Q2-v12 policy on competition-calibrated rollouts."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess


REPO = Path(__file__).resolve().parents[1]
PYTHON = REPO / "vendor/env_isaaclab5/bin/python"
TASK = "Isaac-Drone-Racer-Q2-Competition-v1"


def _validate_q2_v12_checkpoint(path: Path) -> None:
    """Fail before launching Isaac if the source is an export or wrong lineage."""
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    assert isinstance(checkpoint, dict), (
        f"{path} is an inference export, not a full RSL-RL checkpoint"
    )
    assert {
        "model_state_dict",
        "optimizer_state_dict",
        "iter",
    }.issubset(checkpoint)
    state = checkpoint["model_state_dict"]
    expected = {
        "actor.0.weight": (512, 33),
        "actor.2.weight": (512, 512),
        "actor.4.weight": (512, 512),
        "actor.6.weight": (4, 512),
        "critic.0.weight": (512, 56),
        "actor_obs_normalizer._mean": (1, 33),
        "critic_obs_normalizer._mean": (1, 56),
    }
    actual = {name: tuple(state[name].shape) for name in expected}
    assert actual == expected, f"checkpoint is not Q2-v12 3x512: {actual}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO / "checkpoints/policy_pitch_aware_model_5330.pt",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=8192)
    parser.add_argument("--iterations", type=int, default=75)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--logger", choices=("tensorboard", "wandb"), default="tensorboard"
    )
    parser.add_argument("--run-name", default="q2_competition_calibrated")
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    assert checkpoint.is_file(), checkpoint
    assert PYTHON.is_file(), PYTHON
    assert args.num_envs > 0 and args.iterations > 0
    assert args.run_name and "/" not in args.run_name
    _validate_q2_v12_checkpoint(checkpoint)

    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "OMNI_KIT_ACCEPT_EULA": "YES",
    }
    command = [
        str(PYTHON),
        "-u",
        "drone_racer/rl/rsl_rl/train.py",
        "--task",
        TASK,
        "--headless",
        "--num_envs",
        str(args.num_envs),
        "--seed",
        str(args.seed),
        "--max_iterations",
        str(args.iterations),
        "--checkpoint",
        str(checkpoint),
        # Preserve the optimizer, exploration state, normalizers, critic, and
        # iteration from the model_5330 Q2-v12 continuation.
        "--resume",
        "--logger",
        args.logger,
        "--log_project_name",
        os.environ.get("WANDB_PROJECT", "q2-competition-calibrated"),
        "--run_name",
        args.run_name,
    ]
    print("Launching:", " ".join(command), flush=True)
    return subprocess.run(command, cwd=REPO, env=environment, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
