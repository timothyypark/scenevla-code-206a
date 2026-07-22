# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Diagnostic script for running the drone racer RL environment with zero actions.

Launches the IsaacSim application and steps the DroneRacerEnvCfg environment
while sending zero-valued actions. Useful for verifying environment setup,
observation pipelines, and reward signals without a trained policy.

Usage::

    python tests/smoke_test.py --num_envs 16 [--headless]

Run from the repository root with ``PYTHONPATH`` including the repo (or after
``pip install -e .``) and the Isaac Lab environment activated.
"""

import argparse

from isaaclab.app import AppLauncher
from drone_racer.utils.launcher_cli import add_isaac_launcher_args

parser = argparse.ArgumentParser(description="Test script to run RL environment directly.")
# TODO(ckwolfe): Make default num_envs configurable via environment variable or config file.
parser.add_argument("--num_envs", type=int, default=16, help="Number of environments to spawn.")

add_isaac_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import torch
from isaaclab.envs import ManagerBasedRLEnv

from drone_racer.envs.qualifier1_106b import DroneRacerEnvCfg


def main():
    """Run the environment loop with zero actions until the simulator exits.

    Creates a :class:`ManagerBasedRLEnv` from :class:`DroneRacerEnvCfg`,
    resets it periodically, and steps with zero actions so that the
    environment dynamics can be observed in the viewer.
    """
    env_cfg = DroneRacerEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs

    env = ManagerBasedRLEnv(cfg=env_cfg)
    env.reset()

    count = 0
    # TODO(ckwolfe): Make the reset interval configurable instead of hardcoded 300.
    while simulation_app.is_running():
        with torch.inference_mode():

            if count % 300 == 0:
                count = 0
                env.reset()

            actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)

            obs, rew, terminated, truncated, info = env.step(actions)
            count += 1

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
