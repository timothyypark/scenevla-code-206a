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

for suffix, config in [
    ("Train", "PhysicalTrainingEnvCfg"),
    ("DR", "PhysicalTrainingDREnvCfg"),
    ("Eval", "PhysicalEvaluationEnvCfg"),
]:
    gym.register(
        id=f"Isaac-Archer-B2-Physical-{suffix}-v1",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.physical_training:{config}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.physical_ppo_cfg:PhysicalRunnerCfg",
        },
    )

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
    id="Isaac-Drone-Racer-Q2-LivePerception-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2Live",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-LivePerception-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2Live_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-RelPose-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_relpose:DroneRacerEnvCfg_Q2RelPose",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2RelPoseRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-RelPose-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_relpose:DroneRacerEnvCfg_Q2RelPose_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2RelPoseRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-RelPose-Aug-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_relpose:DroneRacerEnvCfg_Q2RelPoseAug",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2RelPoseAugRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-RelPose-Aug-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_relpose:DroneRacerEnvCfg_Q2RelPoseAug_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2RelPoseAugRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-RelPose-Gru-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_relpose:DroneRacerEnvCfg_Q2RelPoseGru",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2RelPoseGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-RelPose-Gru-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_relpose:DroneRacerEnvCfg_Q2RelPoseGru_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2RelPoseGruRunnerCfg",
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

gym.register(
    id="Isaac-Drone-Racer-Q2-LiveGru-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2Live",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-LiveGru-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2Live_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-LiveFG-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2LiveFG",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-LiveGruFG-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2LiveFG",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveGruRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-85c-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2_85c",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-85c-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2_85c_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-LiveFix-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2LiveFix",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-LiveFix-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2LiveFix_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-LiveComp-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2LiveComp_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-LiveComp-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2LiveComp",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-LiveOfficial-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2LiveOfficial_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)

# --- AI Grand Prix PHYSICAL qualifier course (VADR-TS-004), 2 laps -----------
gym.register(
    id="Isaac-Drone-Racer-Q3Phys-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_physical:DroneRacerEnvCfg_Q3Phys_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q3Phys-Live-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_physical:DroneRacerEnvCfg_Q3PhysLive_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q3Phys-Comp-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_physical:DroneRacerEnvCfg_Q3PhysComp_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-LiveFuture-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2LiveFuture",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-LiveFuture-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2LiveFuture_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-LiveCompOfficial-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2LiveCompOfficial_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q3Phys-LiveComp-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_physical:DroneRacerEnvCfg_Q3PhysLiveComp_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q3Phys-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_physical:DroneRacerEnvCfg_Q3Phys",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2RunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-LiveCompGPN-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2LiveCompGPN_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-LiveCompGPN-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2LiveCompGPN",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)

# Physical course, gate-lineup + replay starts, 4x512 runner: for WARM starts from the
# Q2 policy lineage (the from-scratch task Q3Phys-v1 uses the 3x512 Q2RunnerCfg).
gym.register(
    id="Isaac-Drone-Racer-Q3Phys-WS-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_physical:DroneRacerEnvCfg_Q3Phys",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q3Phys-Rail-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_physical:DroneRacerEnvCfg_Q3PhysRail",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q3Phys-CompRail-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_physical:DroneRacerEnvCfg_Q3PhysCompRail",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q3Loop-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_106b_loop:DroneRacerEnvCfg_Q3Loop",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q3Loop-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_106b_loop:DroneRacerEnvCfg_Q3Loop_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q3Loop-Comp-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_106b_loop:DroneRacerEnvCfg_Q3LoopComp_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q3Phys-RailRobust-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_physical:DroneRacerEnvCfg_Q3PhysRailRobust",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q3Phys-CompRailRobust-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_physical:DroneRacerEnvCfg_Q3PhysCompRailRobust",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q3Phys-Robust-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_physical:DroneRacerEnvCfg_Q3PhysRobust_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q3Phys-CompRobust-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_physical:DroneRacerEnvCfg_Q3PhysCompRobust_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q2-LiveCompOfficialVisDR-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q2_live_perception:DroneRacerEnvCfg_Q2LiveCompOfficialVisDR_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q3Phys-LiveVisDR-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_physical:DroneRacerEnvCfg_Q3PhysLiveVisDR_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q3Phys-LiveCompVisDR-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_physical:DroneRacerEnvCfg_Q3PhysLiveCompVisDR_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q3Phys-CompRailRelPose-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_physical:DroneRacerEnvCfg_Q3PhysCompRailRelPose",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Q3Phys-CompRelPose-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_physical:DroneRacerEnvCfg_Q3PhysCompRelPose_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)


gym.register(
    id="Isaac-Drone-Racer-Q3Phys-LiveCompRail-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_physical:DroneRacerEnvCfg_Q3PhysLiveCompRail",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2LiveRunnerCfg",
    },
)


gym.register(
    id="Isaac-Drone-Racer-Q3Phys-CompCam-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.q3_physical:DroneRacerEnvCfg_Q3PhysCompCam_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_106b_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Q2PlantMorphRunnerCfg",
    },
)

# Camera and course experiments integrated from rohan/dev.
gym.register(
    id="Isaac-Drone-Racer-A2RL-full-v6",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.a2rl_v6_camera:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-A2RL-full-Play-v6",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.a2rl_v6_camera:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-AIGP-full-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.aigp_v1:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-AIGP-full-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.aigp_v1:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-AIGP-env-1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.aigp_r1:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-AIGP-env-1-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.aigp_r1:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-AIGP-env-2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.aigp_r2:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-AIGP-env-2-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.aigp_r2:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-oval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.oval:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Play-oval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.oval:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-oval-noisy-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.oval_noisy:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Play-oval-noisy-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.oval_noisy:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-oval-noisy2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.oval_noisy2:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Play-oval-noisy2-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.oval_noisy2:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-oval-noisy3-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.oval_noisy3:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Play-oval-noisy3-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.oval_noisy3:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-gatetest-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.gatetest:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Play-gatetest-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.gatetest:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-gatetest-4x-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.gatetest_4x:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Play-gatetest-4x-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.gatetest_4x:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-gatetest-noisy-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.gatetest_noisy:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Play-gatetest-noisy-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.gatetest_noisy:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-gatetest-straight-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.gatetest_straight:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Play-gatetest-straight-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.gatetest_straight:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-track-real-flip",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.track_real_flip:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Play-track-real-flip",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.track_real_flip:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-track-real-v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.track_real_v2:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Play-track-real-v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.track_real_v2:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-track-real-v3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.track_real_v3:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Play-track-real-v3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rohan.track_real_v3:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)
