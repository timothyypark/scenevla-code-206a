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
* **Isaac-Drone-Racer-Q2-16gate-v8** — Q2 track (17 gates, metric) on the
  MegaSaM map amalgamated from eleven complete laps, "aigp" vehicle spec with
  the system-id identified plant. The cakeflight pose-graph map this line used
  to load was retired on 2026-07-26 (~18% oversized against two independent
  metric anchors); ``-STD-GDR1/2-v9`` add gate randomization at the widths the
  surviving map measures for its own error.
* **Isaac-Drone-Racer-Q2-E2E-v10** (+ ``-noDR-v10``, ``-Play-v10``) — the
  end-to-end 17-gate task: gate ground-truth squares as the policy's targets,
  the complete EECS106B-team1 reward and terminal conditions, the plant
  identified on the eleven laps, and both plant and gate randomization on
  from the start.

skrl (``skrl_106b_cfg.yaml``, the 106B lineage trainer) is the default;
Q1-106B and Q2-16gate also carry an ``rsl_rl_cfg_entry_point`` for the
recurrent GRU path (``agents/rsl_rl_ppo_cfg.py``).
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
    id="Isaac-Drone-Racer-Q2-16gate-v8",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q216GateGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-16gate-RSI-v9",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_RSI",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q216GateGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-16gate-T1-v9",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_T1",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q216GateGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-16gate-T1-DR1-v9",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_T1_DR1",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q216GateGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-16gate-STD-v9",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_STD",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q216GateGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-16gate-STD-DR1-v9",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_STD_DR1",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q216GateGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-16gate-STD-DR2-v9",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_STD_DR2",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q216GateGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-16gate-RSI-Nominal-v9",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_RSI_NOMINAL",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q216GateGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-16gate-STD-GDR1-v9",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_STD_GDR1",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q216GateGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-16gate-STD-GDR2-v9",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_STD_GDR2",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q216GateGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-E2E-v10",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_E2E",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2E2ERunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-E2E-Deploy-v10",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_E2E_DEPLOY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2E2ERunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-E2E-noDR-v10",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_E2E_NODR",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2E2ERunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-E2E-Play-v10",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_E2E_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2E2ERunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-16gate-EstEmu-v8",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_ESTEMU",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q216GateGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-16gate-Nominal-v8",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_NOMINAL",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q216GateGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-16gate-Noisy-v8",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_NOISY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q216GateGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-16gate-Play-v8",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_16gate:DroneRacerEnvCfg_Q2_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q216GateGruRunnerCfg",
    },
)
