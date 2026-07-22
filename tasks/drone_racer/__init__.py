# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Gymnasium environment registrations for the drone racer task.

Registers the following environments with ``gymnasium``:

* **Isaac-Drone-Racer-v0 / Play-v0** — Base drone racer with simple gate track.
* **Isaac-Drone-Racer-A2RL-v1 / Play-v1** — A2RL configuration (v1).
* **Isaac-Drone-Racer-A2RL-v2 / Play-v2** — A2RL configuration (v2, revised rewards).
* **Isaac-Drone-Racer-A2RL-cam-v3 / Play-v3** — A2RL with onboard camera observations.
* **Isaac-Drone-Racer-A2RL-loop-v4 / Play-v4** — A2RL looping-track variant.
* **Isaac-Drone-Racer-A2RL-full-v5 / Play-v5** — A2RL full-complexity configuration.
* **Isaac-Drone-Racer-Q1-v6 / Play-v6** — AI Grand Prix Qualifier 1 6-gate track.
* **Isaac-Drone-Racer-Q1-106B-v7 / Play-v7** — Q1 track with the 106B-ported MDP
  (CTBR actions, 27-dim obs, Q1 reward shaping, effective domain randomization).
* **Isaac-Drone-Racer-13gate-v7 / Play-v7** — 13-gate winding loop (the track
  q1_policy.npz was trained on) with the 106B-ported MDP.
* **Isaac-Drone-Racer-A2RL-13gate-v8 / Play-v8** — rohan v6 13-gate A2RL track
  (rebuilt gate asset) with the 106B-ported MDP and the "a2rl" vehicle spec.
* **Isaac-Drone-Racer-Q2-16gate-v8 / Play-v8** — COLMAP-reconstructed Q2 track
  (16 gates, metric) with the 106B-ported MDP and the "aigp" vehicle spec.

Each environment ID has a corresponding ``-Play-`` variant that uses a
play-specific environment configuration (``*EnvCfg_PLAY``).
"""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Drone-Racer-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.base_track:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.base_track:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-A2RL-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.a2rl_v1_absolute_coords:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-A2RL-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.a2rl_v1_absolute_coords:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-A2RL-v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.a2rl_v2_origin_centered_5gate:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-A2RL-Play-v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.a2rl_v2_origin_centered_5gate:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-A2RL-cam-v3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.a2rl_v3_camera_5gate:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-A2RL-cam-Play-v3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.a2rl_v3_camera_5gate:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-A2RL-loop-v4",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.a2rl_v4_loop_8gate:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-A2RL-loop-Play-v4",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.a2rl_v4_loop_8gate:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-A2RL-full-v5",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.a2rl_v5_full_11gate:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-A2RL-full-Play-v5",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.a2rl_v5_full_11gate:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q1-v6",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.qualifier1_6gate:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q1-Play-v6",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.qualifier1_6gate:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q1-106B-v7",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.qualifier1_106b:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-13gate-v7",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.dronerace_13gate:DroneRacerEnvCfg_13GATE",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-13gate-Play-v7",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.dronerace_13gate:DroneRacerEnvCfg_13GATE_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q1-106B-noDR-v7",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.qualifier1_106b:DroneRacerEnvCfg_NODR",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q1-106B-Play-v7",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.qualifier1_106b:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-A2RL-13gate-v8",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.a2rl_13gate:DroneRacerEnvCfg_A2RL13",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-A2RL-13gate-Play-v8",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.a2rl_13gate:DroneRacerEnvCfg_A2RL13_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-16gate-v8",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.q2_16gate:DroneRacerEnvCfg_Q2",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-16gate-Play-v8",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfgs.q2_16gate:DroneRacerEnvCfg_Q2_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
    },
)
