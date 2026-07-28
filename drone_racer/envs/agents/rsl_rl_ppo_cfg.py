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
    RslRlPpoActorCriticCfg,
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
    """Q2 cakeflight r003 17-gate track (Isaac-Drone-Racer-Q2-16gate-*)."""

    experiment_name = "drone_racer_q2_gru"


@configclass
class Q2E2ERunnerCfg(RslRlOnPolicyRunnerCfg):
    """Q2 end-to-end 17-gate task — EECS106B-team1's PPO, not the GRU default.

    Every hyperparameter here is team1's (``cfg/algo/DroneRace.yaml`` over
    ``cfg/algo/ppo.yaml``), because their run reached all gates in a few hours
    and this repo's GRU runs have not. Three of the differences are load-bearing:

    * **Feed-forward, not recurrent.** team1 trained a plain 3x512 MLP. The GRU
      in :class:`DroneRacerRslRlGruCfg` exists for the VISION policy, which
      goes blind through each turn and needs memory to bridge it. This task is
      a state teacher that reads the current AND next gate's corners out of
      physics every step, so it is never blind — the memory buys nothing here
      and costs a much harder optimization problem.
    * **gamma 0.995, not 0.99.** At 100 Hz control, 0.99 is a ~1 s effective
      horizon. Q2's legs take 1-2 s to fly, so a gate bonus one leg away is
      discounted into the noise and the value function cannot see far enough to
      want the next gate. 0.995 doubles the horizon to ~2 s.
    * **lr 5e-4 fixed, not 3e-4 adaptive.** team1 anneals by ExponentialLR
      (gamma 0.9999, i.e. effectively fixed over a few thousand iterations)
      rather than steering on KL.

    Also team1's: clip 0.2 (not 0.15), entropy 0.003 (not 0.006), 128-step
    rollouts, 4 epochs x 5 mini-batches, grad-norm clip 5.0.
    """

    seed = 1
    num_steps_per_env = 128
    max_iterations = 6000
    save_interval = 50
    experiment_name = "drone_racer_q2_e2e"
    obs_groups = {"policy": ["policy"], "critic": ["policy"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        # NOT team1's setting, and the one place copying them was wrong. Their
        # track fits in about 20 x 30 m, so raw metres reach O(10) and an MLP
        # eats them happily. Q2 is 186 m end to end: map-frame position hits
        # 181 m and a far gate's corners are tens of metres out in body frame,
        # so the same network sees inputs two orders of magnitude outside what
        # its initialization assumes. Empirical normalization is what makes
        # team1's architecture transfer to a course this size.
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 512, 512],
        critic_hidden_dims=[512, 512, 512],
        activation="relu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        num_learning_epochs=4,
        num_mini_batches=5,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        entropy_coef=7.5e-4,
        desired_kl=0.008,
        max_grad_norm=5.0,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
    )
