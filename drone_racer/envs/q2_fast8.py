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

from drone_racer.randomization import events as randomization
import math
from pathlib import Path

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from .. import mdp
from . import q2_16gate as q2

# The airframe this policy must fly, and the spread it must tolerate.
THRUST_TO_WEIGHT = 8.0
T2W_DR = (0.8, 1.2)  # effective T/W 6.4 - 9.6
AIGP_TAPE_RAIL = str(
    Path(__file__).resolve().parents[1] / "tracks/q2_aigp_tape_rail.json"
)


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
    act.dr_action_latency_jitter = (0, 4)

    cfg.events.randomize_dynamics = EventTerm(
        func=randomization.randomize_ctbr_dynamics,
        mode="reset",
        params={"action_name": "control_action"},
    )
    # --- The AIRFRAME, not just its parameters -----------------------------
    # q1._disable_dynamics_dr() nulls this along with the rest, and re-enabling
    # everything EXCEPT this one is how the drone family silently stayed off.
    # randomize_drone_body_physics rescales mass as s^3 and inertia as s^5
    # across the 5"/7"/9" family (1.00 / 1.45 / 1.86) while the CTBR controller
    # keeps its fixed nominal assumptions, so a widened range is a real
    # robustness demand rather than a relabelling. The deployed machine is
    # "roughly 8:1" and is not this USD; 1.45 is the seven-inch baseline that
    # the identified plant describes, and the campaign widens outward from it.
    cfg.events.randomize_body = EventTerm(
        func=randomization.randomize_drone_body_physics,
        mode="reset",
        params={"scale_range": (1.35, 1.55)},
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
class Fast8RewardsCfg(q2.RewardsCfg):
    """team1's reward, with the crash penalty back at team1's value.

    The v12 lineage raised this to -200 (weight -0.5) because at -40 a policy
    good enough to reach gate 2 could still profit from two fast gates and a
    crash. That is a real failure mode and it is not this one. At -200, with
    the exploration noise PPO actually needs, the arithmetic inverts:

        hover for a 30 s episode : -0.5/s living                 = -15
        fly, pass 2 gates, crash : +100 gates -200 crash -2.5    = -102

    Doing nothing is seven times better than trying, so the policy learns to do
    nothing — and that is exactly what 400 iterations produced. Episode length
    grew 120 -> 670 steps, the crash term fell -0.40 -> -0.14, collisions fell
    to 9%, mean reward improved -21 -> -11, and the pad-start score went from
    2.03 gates to 0.00 with the progress term NEGATIVE throughout: a policy
    that had learned to survive by drifting away from the course.

    At team1's -40 the same comparison reads +57 for the attempt against -15
    for the hover, so trying wins, which is the only way a gate is ever found.
    The -200 setting was safe in its original context because that policy was
    near-deterministic (std 1e-4) and never explored into a crash. It is not
    safe with the exploration this campaign requires, and exploration is not
    negotiable — PPO cannot train a deterministic policy at all.

    Time pressure does not come from here. It comes from the episode deadline,
    where it cannot trade against the crash cost.
    """

    crash = RewTerm(func=mdp.worst_crash_penalty, weight=-0.1 * q2.PER_STEP)
    # Speed, as a bonus that only a completed lap can collect. Sized against
    # the course: 17 gates pay ~85 in total, so a lap finished with half the
    # episode unspent is worth ~50 — enough to be worth chasing, not so much
    # that it outweighs finishing at all. A crash pays zero, which is what
    # makes this safe where a living penalty of the same magnitude is not.
    # WEIGHT 0 — the term is kept, inert, because it has not earned its place.
    # Two stages carried it and both went backwards on BOTH axes: at DR 1.0,
    # 93.8% completion / 22.89 s lap became 42.2% / 24.25 s, and at DR 1.50 it
    # reached 0% completion. Slower AND less reliable is the signature of a term
    # that buys aggression without buying speed.
    #
    # The reasoning behind it still looks right — an episode clock is binary and
    # a continuous "finish early" bonus that a crash cannot collect is the
    # correct shape — so it is left in place at zero rather than deleted, to be
    # re-tried on a policy that is already robust. Speed is the LAST thing to
    # add, not something to pursue while the policy is still learning to
    # tolerate a wrong plant and a wrong detector.
    fast_finish = RewTerm(
        func=mdp.fast_finish,
        weight=0.0,
        params={"term_key": "track_complete"},
    )


@configclass
class DroneRacerEnvCfg_Q2Fast8(q2.DroneRacerEnvCfg_Q2):
    """Training: 8:1 airframe, full DR, and a lap deadline that tightens.

    Gate randomization stays on top of the plant DR. It is cheap here and it is
    the only thing stopping a policy with this much thrust authority from
    memorising one trajectory and flying it open-loop.
    """

    rewards: Fast8RewardsCfg = Fast8RewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fast8(self, is_play=False)
        # 30% of resets start where the race starts. Measured necessity, not a
        # precaution: 400 iterations WITHOUT pad starts raised the training
        # gate reward 9x while the pad-start score fell 2.04 gates -> 0.00.
        # The remaining 70% keeps team1's lineup, which is what makes gates
        # cheap to learn in the first place.
        self.commands.target.pad_start_frac = 0.3
        # The live runner hands PPO control after a thrust-up/brake transient,
        # not from an ideal stationary hover. Cover both the seated pad (the
        # lower endpoints) and the observed handoff envelope. Position stays
        # pad-relative; the large live VIO x estimate is treated as estimator
        # bias, not as evidence that the physical pad or course moved.
        degrees = math.pi / 180.0
        self.commands.target.pad_pose_range = (
            (-0.15, 1.25),
            (-0.20, 0.20),
            (0.0, 0.85),
            (-10.0 * degrees, 10.0 * degrees),
            (-10.0 * degrees, 10.0 * degrees),
            (-5.0 * degrees, 5.0 * degrees),
        )
        self.commands.target.pad_velocity_range = (
            (0.0, 4.5),
            (-0.5, 0.5),
            (-0.8, 1.8),
            (-0.8, 0.8),
            (-0.8, 0.8),
            (-0.5, 0.5),
        )
        # The scripted launch reaches PPO with rotor state anywhere between a
        # deep braking command and above-hover ascent. Randomizing this hidden
        # state prevents the first policy action from assuming hover history.
        self.actions.control_action.reset_thrust_to_weight_range = (0.15, 1.8)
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
        assert math.isclose(
            self.actions.control_action.thrust_to_weight_max, THRUST_TO_WEIGHT
        )


@configclass
class DroneRacerEnvCfg_Q2AigpRail(DroneRacerEnvCfg_Q2Fast8):
    """Exact-map AIGP crossing-state fine-tuning distribution."""

    def __post_init__(self) -> None:
        super().__post_init__()
        target = self.commands.target
        target.gate_lineup_distance = None
        target.rail_json = AIGP_TAPE_RAIL
        target.rail_uniform_gate_sampling = True
        target.rail_start_pad_frac = 0.25
        target.replay_buffer_frac = 0.0
        self.observations.policy.next_gate_uv.params["output_scale"] = 0.6
        # A live-state stage with the generic Fast8 penalty learned to dive:
        # floor termination reached about 65%. On this recovery distribution,
        # one gate followed by a floor strike must lose to stable continuation.
        self.rewards.crash.weight = -0.25 * q2.PER_STEP
        # Independent gate jitter is incoherent with a fixed demonstrated
        # crossing state. Plant uncertainty remains active in this task.
        self.events.randomize_gates = None
