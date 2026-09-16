# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""RSL-RL PPO configurations.

Two runners, and the difference between them is a measurement.
:class:`DroneRacerRslRlGruCfg` is the recurrent path RSL-RL was brought in for
(``ActorCriticRecurrent`` gives the memory/sequence plumbing skrl would need
hand-rolled), and the Q1 tracks still use it. :class:`Q2RunnerCfg` is
feed-forward, because the "blind through every turn" premise the GRU answers
turned out to be false on eleven laps of real detector output — see its
docstring.

The GRU's PPO hyperparameters mirror the 106B recipe (``skrl_106b_cfg.yaml``) where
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
class Q2RunnerCfg(RslRlOnPolicyRunnerCfg):
    """Q2 17-gate task (Isaac-Drone-Racer-Q2-v12) — EECS106B-team1's PPO.

    Every hyperparameter here is team1's (``cfg/algo/DroneRace.yaml`` over
    ``cfg/algo/ppo.yaml``), because their run reached all gates in a few hours
    and this repo's GRU runs have not. Three of the differences are load-bearing:

    * **Feed-forward, not recurrent.** team1 trained a plain 3x512 MLP, and
      the GRU this repo was built around answers a premise that measurement
      refuted: the detector reports corners in 99.4% of real in-race frames,
      with the longest blind gap in eleven laps 0.13 s and P(detection) flat
      at 0.985-1.000 from 0 to 3 s after a gate change. There is nothing to
      bridge, so the memory buys nothing and costs a much harder optimization
      problem.
    * **gamma 0.995, not 0.99.** At 100 Hz control, 0.99 is a ~1 s effective
      horizon. Q2's legs take 1-2 s to fly, so a gate bonus one leg away is
      discounted into the noise and the value function cannot see far enough to
      want the next gate. 0.995 doubles the horizon to ~2 s.
    * **lr 5e-4 fixed, not 3e-4 adaptive.** team1 anneals by ExponentialLR
      (gamma 0.9999, i.e. effectively fixed over a few thousand iterations)
      rather than steering on KL.

    Also team1's: clip 0.2 (not 0.15), 128-step rollouts, 4 epochs x 5
    mini-batches, grad-norm clip 5.0.  Entropy is raised from team1's 7.5e-4
    to 2.5e-3 so the adaptive noise floor holds exploration open on a task
    whose reward is sparse until gates start being chained.
    """

    seed = 1
    num_steps_per_env = 128
    max_iterations = 6000
    save_interval = 5
    # Separate from the v11 runs' ``drone_racer_q2``: same task, different
    # track, and a --resume that silently picked up a checkpoint trained on the
    # reconstruction would be the hardest kind of mistake to notice.
    experiment_name = "drone_racer_q2_v12"
    # ASYMMETRIC. The actor gets what the drone can measure; the critic gets
    # that plus the simulator's metric gate geometry (q2_16gate.ObservationsCfg
    # .CriticCfg). Pointing both at ["policy"] is the configuration the racing
    # literature measures at 0% success on every track it was tried on, and it
    # is not a tuning question — a value function cannot estimate the return of
    # a state the observation does not identify.
    obs_groups = {"policy": ["policy"], "critic": ["policy", "critic"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        # NOT team1's setting. The image-corner observation is already O(1),
        # but body velocity reaches 14.8 m/s and body rates 1.6 rad/s on the
        # measured laps, so empirical normalization still earns its keep by
        # putting every channel on the same scale the initialization assumes.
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
        schedule="fixed",
        gamma=0.995,
        lam=0.95,
        entropy_coef=2.5e-3,
        desired_kl=0.008,
        max_grad_norm=5.0,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
    )


@configclass
class Q2CompetitionRunnerCfg(Q2RunnerCfg):
    """Exact 3x512 Q2-v12 continuation on the calibrated competition task."""

    experiment_name = "drone_racer_q2_competition"


@configclass
class Q2RelPoseRunnerCfg(Q2RunnerCfg):
    """3x512 policy on the relative-gate-pose observation."""

    experiment_name = "drone_racer_q2_relpose"
    # Fixed 5e-4 (inherited) degrades a good warm start (BC policy); use a
    # self-throttling adaptive lr so RL extends flight without destroying it.
    algorithm = RslRlPpoAlgorithmCfg(  # adaptive fine-tune
        num_learning_epochs=4,
        num_mini_batches=5,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        entropy_coef=2.5e-3,
        desired_kl=0.008,
        max_grad_norm=5.0,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.15,
    )


@configclass
class Q2RelPoseGruRunnerCfg(Q2RunnerCfg):
    """Recurrent (GRU) policy on the relative-pose obs; asymmetric critic."""

    experiment_name = "drone_racer_q2_relpose_gru"
    policy = RslRlPpoActorCriticRecurrentCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 256],
        critic_hidden_dims=[512, 512, 512, 512],
        activation="relu",
        rnn_type="gru",
        rnn_hidden_dim=128,
        rnn_num_layers=1,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        num_learning_epochs=4,
        num_mini_batches=5,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        entropy_coef=2.5e-3,
        desired_kl=0.008,
        max_grad_norm=5.0,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
    )


@configclass
class Q2RelPoseAugRunnerCfg(Q2RunnerCfg):
    """4x512 (matches q2_aigp_transfer_best) on image-corner + relative-pose obs."""

    experiment_name = "drone_racer_q2_relpose_aug"
    # Q2RunnerCfg's lr 5e-4 fixed diverges on a warm start (razor's-edge
    # aggressive-plant policy); use a gentle adaptive lr for fine-tuning.
    algorithm = RslRlPpoAlgorithmCfg(
        num_learning_epochs=4,
        num_mini_batches=5,
        learning_rate=5.0e-5,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        entropy_coef=1.0e-3,
        desired_kl=0.01,
        max_grad_norm=1.0,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.1,
    )
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 512, 512, 512],
        critic_hidden_dims=[512, 512, 512, 512],
        activation="relu",
    )


@configclass
class Q2DrillRunnerCfg(Q2RunnerCfg):
    """The gate drill (Isaac-Drone-Racer-Q2-Gate-Drill-v1).

    Identical to :class:`Q2RunnerCfg` except for the two things a two-gate,
    8-second episode changes:

    * **gamma 0.99, not 0.995.** 0.995 is a ~2 s horizon, chosen so a gate one
      leg away is still visible to the value function on a 203 m course. The
      drill's whole episode is 8 s and its two gates are seconds apart, so the
      longer horizon buys nothing and only slows credit assignment.
    * **1500 iterations, not 6000.** The drill is a warm start, not a
      destination; it is done when gate credit stops improving, and if it has
      not by 1500 iterations the answer is not more of it.
    """

    experiment_name = "drone_racer_q2_drill"
    max_iterations = 1500
    algorithm = RslRlPpoAlgorithmCfg(
        num_learning_epochs=4,
        num_mini_batches=5,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        entropy_coef=7.5e-4,
        desired_kl=0.008,
        max_grad_norm=5.0,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
    )


@configclass
class Q2DeployRunnerCfg(Q2RunnerCfg):
    """Q2 v13 — the deployment-only observation (Isaac-Drone-Racer-Q2-v13).

    Same PPO as :class:`Q2RunnerCfg`; only the observation changed, and the
    observation is not a hyperparameter. Two things do change:

    * **Its own experiment directory.** The policy input is 39 dims where v12's
      is 33, so no v12 checkpoint can warm-start this and a ``--resume`` that
      found one would fail on a shape mismatch — loudly, but only after
      allocating 8192 environments.
    * **A higher entropy floor.** v11 ended at an action-noise std of 0.005 on
      the roll axis, and v12 fell 0.60 to 0.29 in its first 124 iterations,
      which is the same road. 2.5e-3 (from team1's 7.5e-4) buys exploration on
      a task whose reward is sparse until gates start being chained.
    """

    experiment_name = "drone_racer_q2_v13"
    algorithm = RslRlPpoAlgorithmCfg(
        num_learning_epochs=4,
        num_mini_batches=5,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        entropy_coef=2.5e-3,
        desired_kl=0.008,
        max_grad_norm=5.0,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
    )


@configclass
class Q2Fast8RunnerCfg(Q2RunnerCfg):
    """Q2 v14 — the 8:1, sub-13-second task (Isaac-Drone-Racer-Q2-Fast8-v14).

    One change from :class:`Q2RunnerCfg`, and it is the lesson of the run that
    preceded this one: **entropy 5e-3, and never a deterministic policy.**

    The v12 full-track run trained from a checkpoint whose action noise had
    been driven to std 0.00. Over 420 iterations its pad-start score went
    2.38 -> 2.18 mean gates and its best attempt 10 -> 6: training actively
    destroyed the policy. The mechanism is not subtle. PPO's objective is a
    likelihood ratio, and at std ~ 0 the action density is a spike, so any
    parameter step sends the ratio far outside the clip range on every sample;
    the surrogate pins to the clip boundary (measured: 0.25, flat for 400
    iterations) and what reaches the weights is noise. Deterministic is a fine
    way to EVALUATE a policy and a broken way to train one.

    So the exploration floor is raised rather than lowered, and the run below
    re-warms its warm start to a real per-axis std before starting.
    """

    experiment_name = "drone_racer_q2_fast8"
    # The campaign only ever reads the newest checkpoint of a stage, and disk
    # here is at 98%. save_interval 5 (inherited) would write ~80 files a stage.
    save_interval = 25
    algorithm = RslRlPpoAlgorithmCfg(
        num_learning_epochs=4,
        num_mini_batches=5,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        entropy_coef=5.0e-3,
        desired_kl=0.008,
        max_grad_norm=5.0,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
    )


@configclass
class Q2Fast8AigpRunnerCfg(Q2Fast8RunnerCfg):
    """Function-preserving 6x512 continuation for robust AIGP deployment."""

    experiment_name = "drone_racer_q2_aigp_robust"
    save_interval = 25
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 512, 512, 512, 512, 512],
        critic_hidden_dims=[512, 512, 512, 512, 512, 512],
        activation="relu",
    )
    # Transfer stages repeatedly improved one held-out seed and regressed the
    # next even at 1e-4 with four learning epochs. Live handoff coverage is a
    # narrow correction to a broadly capable incumbent, so make one small
    # optimizer pass and bound both KL and PPO's ratio update tightly.
    algorithm = RslRlPpoAlgorithmCfg(
        num_learning_epochs=1,
        num_mini_batches=5,
        learning_rate=1.0e-5,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        entropy_coef=7.5e-4,
        desired_kl=0.001,
        max_grad_norm=1.0,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.05,
    )


@configclass
class Q2PlantMorphRunnerCfg(Q2Fast8AigpRunnerCfg):
    """Original 4x512 topology for function-preserving plant adaptation."""

    experiment_name = "drone_racer_q2_plant_morph"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 512, 512, 512],
        critic_hidden_dims=[512, 512, 512, 512],
        activation="relu",
    )


@configclass
class Q2LiveRunnerCfg(Q2PlantMorphRunnerCfg):
    """4x512 continuation fine-tuned behind the live YOLO detector.

    Inherits the plant-morph 4x512 actor/critic (matches
    checkpoints/q2_aigp_transfer_best.pt) and its gentle fine-tune
    optimizer settings (lr 1e-5, clip 0.05).
    """

    experiment_name = "drone_racer_q2_live"
    max_iterations = 2000
    # adaptive live fine-tune lr (self-throttling); Q2PlantMorph's 1e-5 barely moves.
    algorithm = RslRlPpoAlgorithmCfg(
        num_learning_epochs=4,
        num_mini_batches=5,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        entropy_coef=2.5e-3,
        desired_kl=0.008,
        max_grad_norm=5.0,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.15,
    )


@configclass
class Q2LiveGruRunnerCfg(Q2LiveRunnerCfg):
    """GRU arm of the live-perception fine-tune (Isaac-Drone-Racer-Q2-LiveGru-v1).

    Same 33-D image-corner observation, asymmetric critic and adaptive
    fine-tune optimizer as :class:`Q2LiveRunnerCfg`; the policy is rsl_rl's
    ``ActorCriticRecurrent`` (GRU 33->128 in front of the 4x512 MLP) so it can
    carry the last seen corners through detector dropouts. Warm-started from
    the feed-forward 4x512 checkpoint by ``scripts/warmstart_gru_from_mlp.py``
    (load with ``--weights-only``: the produced checkpoint has no optimizer state).
    """

    experiment_name = "drone_racer_q2_live_gru"
    obs_groups = {"policy": ["policy"], "critic": ["policy", "critic"]}
    policy = RslRlPpoActorCriticRecurrentCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 512, 512, 512],
        critic_hidden_dims=[512, 512, 512, 512],
        activation="relu",
        rnn_type="gru",
        rnn_hidden_dim=128,
        rnn_num_layers=1,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        num_learning_epochs=4,
        # 4, not 5: rsl_rl's recurrent mini-batch generator slices ENVS
        # (num_envs // num_mini_batches per batch, no shuffle) and drops the
        # remainder, so 5 on the 48 live envs silently discards 3 envs'
        # trajectories every update. 4 (or 6) divides 48.
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        entropy_coef=2.5e-3,
        desired_kl=0.008,
        max_grad_norm=5.0,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.15,
    )
