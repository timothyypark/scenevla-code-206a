# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""RSL-RL recurrent PPO configuration — the Q2 GRU training path.

Per ``docs/q2_vision_plan.md`` §4.3, the recurrent core is non-negotiable:
a GRU(128) carries the policy through the blind final metres before each gate
and the ~1 s inter-gate gaps where nothing is visible. RSL-RL's
``ActorCriticRecurrent`` provides that memory/sequence plumbing out of the box
(skrl would need it hand-rolled), so RSL-RL is the recurrent trainer while
skrl remains the default / 106B-lineage trainer.

PPO hyperparameters mirror the 106B recipe (``skrl_106b_cfg.yaml``) where
RSL-RL exposes them: clip 0.15, entropy 0.006, gamma 0.99, GAE lambda 0.95,
grad-norm clip 5.0, value loss 1.0, 128-step rollouts, 4 epochs x 5
mini-batches. The KL guard becomes RSL-RL's adaptive-LR schedule
(lr 3e-4, desired KL 0.008). Actor MLP 2x256 / critic MLP 4x512 as in 106B;
``noise_std_type="log"`` keeps the state-independent learned log-std.
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticRecurrentCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class DroneRacerRslRlGruCfg(RslRlOnPolicyRunnerCfg):
    """GRU actor-critic PPO runner shared by the drone-racer tracks."""

    seed = 1
    num_steps_per_env = 128
    max_iterations = 2000
    save_interval = 50
    experiment_name = "drone_racer_gru"
    obs_groups = {"policy": ["policy"], "critic": ["policy"]}
    policy = RslRlPpoActorCriticRecurrentCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256],
        critic_hidden_dims=[512, 512, 512, 512],
        activation="relu",
        rnn_type="gru",
        rnn_hidden_dim=128,  # rsl-rl 3.x name for rnn_hidden_size
        rnn_num_layers=1,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        num_learning_epochs=4,
        num_mini_batches=5,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        entropy_coef=0.006,
        desired_kl=0.008,
        max_grad_norm=5.0,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.15,
    )


@configclass
class Q1106BGruRunnerCfg(DroneRacerRslRlGruCfg):
    """Q1 / 106B-ported tracks (Isaac-Drone-Racer-Q1-106B-*)."""

    experiment_name = "drone_racer_106b_gru"


@configclass
class Q216GateGruRunnerCfg(DroneRacerRslRlGruCfg):
    """Q2 COLMAP-reconstructed 16-gate track (Isaac-Drone-Racer-Q2-16gate-*)."""

    experiment_name = "drone_racer_q2_gru"
