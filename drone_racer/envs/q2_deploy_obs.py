# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Q2 v13 — the same task, observed only through things the race actually sends.

v12 asks the policy for the NEXT gate's four image corners. The race never
sends them. Measured over all 17,906 recorded frames of the eleven laps, the
``corners`` field is always exactly four points — one gate, never two — so
``next_gate_uv`` was 12 of 33 policy dimensions of simulator ground truth, and
better than a third of the observation had no deployable counterpart. A policy
is only as exportable as its worst input.

So the look-ahead is rebuilt out of things the drone has. It knows its attitude
(``att``, 100% of frames, and its yaw is in the track frame), it knows which
gate is next (``race.active_gate_index``, 100%), it knows the map — now the
simulator's own config rather than a reconstruction — and the detector gives it
a relative fix to the gate it is flying at (``est.p`` 82.5%, ``pnp`` 61.0%).
From those the vector to the next gate is arithmetic, not ground truth:

    next_b = R_body_from_world · (map[next] − map[target]) + target_b

which is exactly how ``q2former.track.RouteGuide`` localizes in the live stack.
See :func:`~drone_racer.mdp.observations.gate_geometry_ego`, which also carries
the fix's error into BOTH vectors from a single draw (they ride on one
measurement, so the error is common, not independent), holds the last fix
through dropouts with its age, and declares itself invalid past 0.75 s rather
than feeding a stale number the policy cannot tell from a fresh one.

Three smaller corrections in the same spirit:

* **The target gate's corners stay.** They are present in 99.3% of in-race
  frames — the most reliable channel the drone has — and they are the one gate
  the detector really does report.
* **Velocity is clipped at 8 m/s**, because the deployed estimator clips there
  (10.4% of in-race samples sit exactly at 8.00 while the drone really reaches
  14.8). Training on the simulator's true velocity would lean on a channel that
  goes flat on precisely the fast legs a 12 s lap is made of.
* **The previous action is fed back.** Every paper in this literature includes
  it and this repo never has; through a first-order rate loop its absence is a
  real hole in the state (Xing et al. Table 5: too-short action history → 0%).

The critic is untouched and still cheats freely — it is discarded at deploy, and
an asymmetric critic is the one thing this task cannot do without.
"""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import GaussianNoiseCfg as Gnoise

from .. import mdp
from . import q2_16gate as q2


@configclass
class DeployObservationsCfg(q2.ObservationsCfg):
    """39 policy dims, every one of them measurable on the real drone."""

    @configclass
    class PolicyCfg(ObsGroup):
        # Order defines the concatenated layout — do not reorder.
        gravity_b = ObsTerm(func=mdp.projected_gravity, noise=Gnoise(std=0.05))
        # 0.3 rad/s is roughly 30x a real MEMS gyro and 26% of the measured p90
        # body rate; nothing in the literature corrupts the actor's rate channel
        # that hard, and this is the channel the inner loop closes on.
        gyro_b = ObsTerm(func=mdp.root_ang_vel_b, noise=Gnoise(std=0.05))
        vel_b = ObsTerm(func=mdp.root_lin_vel_b_clamped, params={"max_speed": 8.0}, noise=Gnoise(std=0.8))
        last_action = ObsTerm(func=mdp.last_action)
        # The one gate the detector genuinely reports, as it reports it.
        gate_uv = ObsTerm(
            func=mdp.gate_corners_image,
            params={**q2.DETECTOR, "gate_attr": "target_gate_inner_corners_w"},
        )
        # Both gates as ego-frame geometry, assembled from map + AHRS + one fix.
        # Noise lives inside the term, because the two vectors share one error.
        gate_ego = ObsTerm(
            func=mdp.gate_geometry_ego,
            params={
                "command_name": "target",
                "fix_available": 0.825,
                "fix_noise_m": 0.35,
                "max_fix_age_s": 0.75,
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class DroneRacerEnvCfg_Q2Deploy(q2.DroneRacerEnvCfg_Q2):
    """Training: v12's task and reward, v13's observation."""

    observations: DeployObservationsCfg = DeployObservationsCfg()


@configclass
class DroneRacerEnvCfg_Q2Deploy_PLAY(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Eval: pad start, no scaffolding, same deployment-only observation."""

    observations: DeployObservationsCfg = DeployObservationsCfg()
