# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Gymnasium environment registrations for the drone racer task.

Registers the following environments with ``gymnasium`` (each with a
``-Play-`` variant using its ``*EnvCfg_PLAY`` configuration):

* **Isaac-Drone-Racer-Q1-106B-v7** (+ ``-noDR-v7``) — AI Grand Prix Qualifier 1
  6-gate descent with the 106B-ported MDP (CTBR actions, 27-dim obs, aigrand
  reward scheme, Layer-A plant DR); "aigp" vehicle.
* **Isaac-Drone-Racer-13gate-v7** — 13-gate winding loop (the track
  q1_policy.npz was trained on) with the 106B-ported MDP.
* **Isaac-Drone-Racer-A2RL-13gate-v8** — rohan v6 13-gate A2RL track
  (rebuilt gate asset), "a2rl" vehicle spec.
* **Isaac-Drone-Racer-Q2-v12** (+ ``-Play-v12``) — the egocentric, map-free
  Q2 task: the official 17-gate track configuration (payload v3391, the same
  file the deployment stack localizes against), the plant identified on the
  eleven recorded laps, the EECS106B-team1 reward and terminal conditions, and
  a 33-dim observation of gravity, body rates, body velocity and the next two
  gates as detector image corners. Supersedes ``-v11``, which was the same
  task on the MegaSaM reconstruction and on procedurally sampled courses.
* **Isaac-Drone-Racer-Q2-Gate-Drill-v1** (+ ``-Play-v1``) — the same task with
  the course removed: one gate at a random range, bearing, height and yaw with
  a second beyond it, on an 8-second episode. Same observation, reward and
  plant, so its checkpoints warm-start ``-v12``.

skrl (``skrl_106b_cfg.yaml``, the 106B lineage trainer) is the default; the
Q1-106B and Q2 tasks also carry an ``rsl_rl_cfg_entry_point``
(``agents/rsl_rl_ppo_cfg.py``).
"""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Drone-Racer-Q1-106B-v7",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qualifier1_106b:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q1106BGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-13gate-v7",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dronerace_13gate:DroneRacerEnvCfg_13GATE",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-13gate-Play-v7",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dronerace_13gate:DroneRacerEnvCfg_13GATE_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q1-106B-noDR-v7",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qualifier1_106b:DroneRacerEnvCfg_NODR",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q1106BGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q1-106B-Play-v7",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qualifier1_106b:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q1106BGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-A2RL-13gate-v8",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.a2rl_13gate:DroneRacerEnvCfg_A2RL13",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-A2RL-13gate-Play-v8",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.a2rl_13gate:DroneRacerEnvCfg_A2RL13_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-v12",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2RunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-Play-v12",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2RunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-Competition-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_competition:DroneRacerEnvCfg_Q2Competition",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2CompetitionRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-Competition-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_competition:DroneRacerEnvCfg_Q2Competition_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2CompetitionRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-Fast8-v14",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_fast8:DroneRacerEnvCfg_Q2Fast8",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2Fast8RunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-AIGP-Robust-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2Fast8AigpRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-AIGP-Rail-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_fast8:DroneRacerEnvCfg_Q2AigpRail",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2Fast8AigpRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-AIGP-Robust-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2Fast8AigpRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-Plant-Morph-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-Plant-Morph-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-Fast8-Play-v14",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_fast8:DroneRacerEnvCfg_Q2Fast8_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2Fast8RunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-v13",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_deploy_obs:DroneRacerEnvCfg_Q2Deploy",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2DeployRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-Play-v13",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_deploy_obs:DroneRacerEnvCfg_Q2Deploy_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2DeployRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-Gate-Drill-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_gate_drill:DroneRacerEnvCfg_Q2Drill",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2DrillRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-Gate-Drill-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_gate_drill:DroneRacerEnvCfg_Q2Drill_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2DrillRunnerCfg",
    },
)
