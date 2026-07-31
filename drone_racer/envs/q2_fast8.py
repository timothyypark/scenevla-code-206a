# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Q2 v14 — 17 gates in under 13 seconds, on an 8:1 airframe, under full DR.

Three things separate this from v12, and each is forced by the goal rather than
chosen for variety.

**T/W 8, and why the warm start survives it.** ``thrust_to_weight_max`` is the
rotor SATURATION cap, not the thrust map: the collective goes through
``T/W = 7.435u^2 + 1.537u - 0.024`` either way, so hover stays at u = 0.28 and
only the ceiling moves, 4.5 -> 8.0. That matters because the plant swap this
repo warns about (T/W 1.61 -> 3.108, which broke every checkpoint by moving the
hover stick) is a different operation from this one. A policy that learned to
hover at 0.28 still hovers at 0.28 here; it simply now has headroom it did not
have. The curve already reaches 8.95 at full stick, so nothing is extrapolated.

**Full domain randomization**, which v12 turned off. The rate loop, drag,
inertia, rotor lag, action latency and airspeed-thrust are all resampled per
episode, mass and CoM per environment, with recurring wind. ``dr_t2w_scale``
spans 0.8-1.2 about the 8.0 cap, i.e. a fleet of airframes from T/W 6.4 to 9.6.
A policy that flies all of them is not tuned to one thrust curve, which is the
point of asking for DR on an 8:1 drone rather than an 8:1 drone alone.

**A time budget, as an episode length rather than a reward term.** 255 m of
racing line in 12 s is 21.3 m/s. The living penalty cannot buy that: 17 gates
are worth ~850 against ~0.5/s of dawdling cost, so shaving 18 s off a lap is a
1% change in return and PPO will not chase it. Raising the living penalty until
it does would make dying attractive — at -5/s a 60 s episode costs 300 against
a 200 crash, and the optimal policy is suicide.

So the deadline is the episode: at ``episode_length_s = T`` no lap slower than
T is ever completed, and ``track_complete`` means "17 gates inside T seconds"
by construction. It cannot be gamed and needs no tuning against the crash cost.
:class:`DroneRacerEnvCfg_Q2Fast8` starts at 30 s (reachable from the current
2.38-gate policy) and ``scripts/train_q2_fast8.sh`` tightens it toward 12 s as
the pad-start gate count earns it.
"""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from .. import mdp
from . import q2_16gate as q2
from . import qualifier1_106b as q1

# The airframe this policy must fly, and the spread it must tolerate.
THRUST_TO_WEIGHT = 8.0
T2W_DR = (0.8, 1.2)  # effective T/W 6.4 - 9.6


def _apply_fast8(cfg, *, is_play: bool) -> None:
    """Raise the thrust ceiling to 8:1 and re-enable every DR channel."""
    act = cfg.actions.control_action
    act.thrust_to_weight_max = THRUST_TO_WEIGHT

    if is_play:
        # Evaluation is a measurement, so it gets the nominal airframe: DR is
        # what the policy must survive, not what its lap time should be quoted
        # against. q1._post_init_106b already nulled the DR terms for play.
        return

    # --- Layer A: the CTBR plant, resampled every episode -------------------
    act.dr_t2w_scale = T2W_DR
    act.dr_drag_coef_scale = (0.7, 1.3)
    act.dr_inertia_scale = (0.8, 1.2)
    act.dr_tau_up = (0.05, 0.3)
    act.dr_tau_down = (0.05, 0.3)
    act.dr_airspeed_thrust_tw = (0.95, 1.15)
    act.dr_rate_gain_scale = ((0.8, 1.2), (0.8, 1.2), (0.8, 1.2))
    # Real MAVLink command latency. The rate loop is first-order, so a policy
    # that has never flown behind a delay learns gains it cannot keep.
    act.dr_action_latency = (0, 4)

    cfg.events.randomize_dynamics = EventTerm(
        func=mdp.randomize_ctbr_dynamics,
        mode="reset",
        params={"action_name": "control_action"},
    )
    # --- Layer B: the rigid body -------------------------------------------
    cfg.events.randomize_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )
    cfg.events.randomize_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "com_range": {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "z": (-0.02, 0.02)},
        },
    )
    cfg.events.wind_push = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="interval",
        interval_range_s=(0.4, 1.2),
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "force_range": (-0.2, 0.2),
            "torque_range": (-0.03, 0.03),
        },
    )


@configclass
class DroneRacerEnvCfg_Q2Fast8(q2.DroneRacerEnvCfg_Q2):
    """Training: 8:1 airframe, full DR, and a lap deadline that tightens.

    Gate randomization stays on top of the plant DR. It is cheap here and it is
    the only thing stopping a policy with this much thrust authority from
    memorising one trajectory and flying it open-loop.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fast8(self, is_play=False)
        # 30% of resets start where the race starts. Measured necessity, not a
        # precaution: 400 iterations WITHOUT pad starts raised the training
        # gate reward 9x while the pad-start score fell 2.04 gates -> 0.00.
        # The remaining 70% keeps team1's lineup, which is what makes gates
        # cheap to learn in the first place.
        self.commands.target.pad_start_frac = 0.3
        # Reachable from a 2.38-gate policy; tightened toward 12 s by
        # scripts/campaign_fast8.py as the pad-start gate count earns it.
        self.episode_length_s = 30.0
        # Sensor noise is not DR and stays on: it is what the drone reports.
        self.observations.policy.enable_corruption = True


@configclass
class DroneRacerEnvCfg_Q2Fast8_PLAY(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Eval: pad start, nominal 8:1 airframe, no DR, clean sensors.

    The episode is 15 s — long enough that a sub-13 s lap finishes with margin,
    short enough that ``track_complete`` in this config already means a lap
    inside the goal. A policy that needs 40 s to reach gate 17 does not get to
    call that a completion.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fast8(self, is_play=True)
        self.episode_length_s = 15.0
        self.observations.policy.enable_corruption = False
        assert math.isclose(self.actions.control_action.thrust_to_weight_max, THRUST_TO_WEIGHT)
