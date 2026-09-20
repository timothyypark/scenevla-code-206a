# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""AI Grand Prix Qualifier 2 — the egocentric, map-free 17-gate task.

One task (:class:`DroneRacerEnvCfg_Q2`) and its eval twin
(:class:`DroneRacerEnvCfg_Q2_PLAY`). See ``docs/q2_egocentric_plan.md`` for the
design and the measurements behind it; the short version is that online there
is no localization — an AHRS, a gyro, and a gate detector — so the policy is
never told where it is. It sees gravity, its own body rates and velocity, and
the next two gates as the four image corners the detector reports. A drone that
only ever sees "the gate is up and to the left" cannot be wrong about the map,
because it was never shown one, which retires all at once the missing position
fix at deploy, the gate positions we are unsure of, and the reconstruction that
disagrees with its own demonstration rail by ~1 m in z.

The track geometry is the simulator's OWN track configuration
(``tracks/q2_17gate_official.yaml``, payload v3391; gates "1"-"17" = race
indices 0-16) — the same file the deployment stack localizes against. It
replaces the MegaSaM amalgamation of eleven laps that every run through
2026-07-28 trained on: that map was a reconstruction, agreeing with itself to
~1.5 m and with its own demonstration rail to ~1 m in z, and the procedural
course sampler in this file existed only to keep a policy from memorising it.
With metric ground truth in hand there is nothing left to hedge against, so
training now flies the real course, and gate randomization drops from "sample
a different course" to a jitter that only forbids memorisation.

The plant is the one identified on the eleven recorded laps — quadratic thrust
reaching T/W 3.6, rate loop dc-gain ~2.4. Half of every reset batch comes from
a per-gate state replay buffer of states the policy itself survived, the other
half from a lineup 1.5 m in front of a uniformly chosen gate.

Known gaps vs the real hangar: the course is flown over a flat ground plane
lifted so the lowest gate (6) rests its frame on the floor, while the real
terrain dips ~0.84 m below the pad plane there; the Station 22 slab and the
stands under the elevated gates are not modeled.  The spawn reproduces the
live start pad's ~17.8 deg nose-down pose.
"""

from drone_racer.randomization import events as randomization
import math
from dataclasses import asdict
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCollectionCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import GaussianNoiseCfg as Gnoise

from .. import mdp
from ..assets.cameras import AIGP_CAMERA
from ..tracks.track_generator import build_scene_cfg
from . import qualifier1_106b as q1

from drone_racer.assets.seven_in_drone import SEVEN_IN_DRONE  # isort:skip

TRACK, ROBOT_POS, TRACK_META = build_scene_cfg("q2_17gate_official.yaml")

# Gate 1 relative to the launch pad, which is the track frame's origin.
GATE_1_XY = TRACK_META["track_config"]["1"]["pos"][:2]

# IsaacLab integrates weight * value * dt; the scales below read per control
# step (100 Hz), matching how team1's yaml numbers are written.
PER_STEP = q1._PER_STEP

# The eleven-lap demonstration, in the MegaSaM map frame
# (``scripts/build_msam_rail.py``): 372 s of human flight, the behaviour-cloning
# pool the state replay buffer is seeded from.
# Written by the viser gate editor to re-aim a live run; a no-op until it exists.
GATE_OVERRIDES_JSON = str(
    Path(__file__).resolve().parents[2] / "outputs" / "gate_overrides.json"
)

# The AIGP gate detector, as measured over 10,253 in-race frames of the eleven
# laps: bearing noise 1-2 mrad under 20 m and 20-45 mrad beyond, apparent-size
# noise 0.8-1.6% under 20 m and 6-9% beyond. Both gates are read by the same
# detector, so both terms carry the same model — the look-ahead gate is noisier
# only because it is farther, which the range split already says.
DETECTOR = {
    "command_name": "target",
    **asdict(AIGP_CAMERA),  # fx, fy, cx, cy, width, height, tilt_deg
    "bearing_mrad": (1.5, 32.0),
    "range_frac": (0.012, 0.075),
    "far_range_m": 20.0,
    # Per-corner detector error, present as keys so a curriculum can dial them
    # (hydra cannot append to a struct). Zero here: the two channels above are
    # the error of a PERFECT detector behind an imperfect camera, and these are
    # the error of the detector itself — independent per-corner jitter, corners
    # dropping out, whole detections missed, and corner-identity permutation,
    # which is the shape of a real perception model's mistakes and the shape a
    # policy must not be surprised by at deploy. scripts/campaign_fast8.py
    # scales them with the DR ladder.
    # Detector imperfections measured on the 11 q2data3 laps. Nonzero values
    # train the policy to handle the real YOLO detector's mistakes:
    # corner jitter, individual corner dropout, whole-detection misses, and
    # corner-identity swaps.  The detection_dropout of 0.05 means ~5% of
    # steps see no gate at all, teaching the policy to hold course briefly
    # rather than panic.  The visibility reward (gate_in_camera) addresses
    # the root cause; this handles the residual.
    "corner_jitter_px": 3.0,
    "corner_dropout": 0.02,
    "detection_dropout": 0.05,
    "corner_swap": 0.03,
    # Localization error for a gate that is PLACED from the map rather than
    # seen. Coherent (one offset, all four corners) and time-correlated,
    # because at deploy it is accumulated drift that resets at each gate
    # credit — not per-frame detector noise. Zero here; the campaign sets it.
    "ego_noise_m": 0.0,
    "ego_noise_tau_s": 1.0,
    # Detector gates use 1.0. The map-only look-ahead term may override this
    # to retain bounded off-screen bearing during transfer adaptation.
    "coordinate_limit": 1.0,
    "angular_fallback_blend": 0.0,
}


@configclass
class DroneRacerSceneQ2Cfg(InteractiveSceneCfg):
    """Scene for the reconstructed Q2 17-gate track."""

    ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
    track: RigidObjectCollectionCfg = TRACK
    robot: ArticulationCfg = SEVEN_IN_DRONE.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=SEVEN_IN_DRONE.init_state.replace(pos=ROBOT_POS),
    )
    # The "Station 22" signage slab that earlier versions put in the
    # gate1->gate2 corridor is GONE, and deliberately: it was triangulated from
    # r003 FPV frames into MegaSaM reconstruction coordinates, and this track is
    # no longer in that frame. Re-triangulating it against the official config
    # is worth doing — it is the known live-crash structure on that leg — but a
    # 22 m slab at coordinates that mean nothing here is worse than no slab.
    collision_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", debug_vis=True
    )
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )


@configclass
class ObservationsCfg:
    """33 dims the deployed drone can measure, plus 23 the critic may cheat with.

    Attitude enters as GRAVITY IN THE BODY FRAME, not a body-to-world rotation
    matrix. A rotation matrix carries yaw, and yaw is only meaningful against a
    datum — the map's. The Q1 policy that flew is position-free but not
    yaw-free for exactly this reason: 15 of its 27 dims sit in a world frame
    that must agree with the track model, and 9 more are static map lookups.
    Gravity is gravity everywhere, an accelerometer measures it directly, and
    roll and pitch are all a rate controller needs; heading is implicit in
    where the gate appears, which is the only heading that matters.

    The gates arrive as what the detector reports — four image corners each,
    normalised, with a visibility flag — rather than as metric body-frame
    points. That is the measured choice: corners are present in 99.4% of real
    in-race frames while the PnP range that would place them in metres is
    present in 60.9%, and its dropout is not random but exactly the close-in
    approach (``P(pnp | quad clipped by the border) = 0.000``, n=2990). See
    :func:`~drone_racer.mdp.observations.gate_corners_image`.

    The NEXT gate's corners are carried for the turns. At deployment they are
    not a second detection: deterministic track-map corners are projected
    through the estimated pose. Their error is therefore one coherent,
    time-correlated pose displacement, never independent corner jitter,
    detector dropout, or a corner-identity swap.

    =============  =====  ==========================  ==================
    term           dims   deployment source           measured error
    =============  =====  ==========================  ==================
    gravity_b          3  accelerometer / AHRS        ~0.05 (~3 deg)
    gyro_b             3  IMU body rates              ~0.3 rad/s
    vel_b              3  vision velocity, body       ~0.8 m/s
    gate_uv           12  detector corners            in the term itself
    next_gate_uv      12  map projected by ego pose   coherent pose/VIO error
    =============  =====  ==========================  ==================

    The CRITIC is not the actor, and giving it the same 33 dims is the most
    reproduced negative result in this literature: Geles et al. (RSS 2024,
    Table I) measure 0.00% success on all three tracks under a symmetric
    actor-critic against 93.75-100% asymmetric, with the symmetric run's reward
    flat for 400 M steps; Xing et al. (CoRL 2024) report 0% from scratch on
    corner observations without one. The reason is not subtle: the value
    function is being asked to predict the return of a state it cannot see,
    so identical observations from a metre short of a gate and a metre past it
    get one value, the advantage estimate is noise, and there is nothing for
    the gradient to follow. The critic is discarded at deploy, so it may read
    whatever the simulator knows — here the metric gate-frame geometry and the
    clean velocities the actor only ever sees as image corners and a mis-scaled
    speedometer. The ACTOR stays egocentric and map-free; that separation is
    the whole design, and it is why the privileged terms live in their own
    group rather than being appended to the policy's.
    """

    @configclass
    class PolicyCfg(ObsGroup):
        # Order defines the concatenated layout — do not reorder.
        gravity_b = ObsTerm(func=mdp.projected_gravity, noise=Gnoise(std=0.05))
        gyro_b = ObsTerm(func=mdp.root_ang_vel_b, noise=Gnoise(std=0.3))
        vel_b = ObsTerm(func=mdp.root_lin_vel_b, noise=Gnoise(std=0.8))
        gate_uv = ObsTerm(
            func=mdp.gate_corners_image,
            params={**DETECTOR, "gate_attr": "target_gate_inner_corners_w"},
        )
        next_gate_uv = ObsTerm(
            func=mdp.gate_corners_image,
            params={**DETECTOR, "gate_attr": "next_gate_inner_corners_w"},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """23 privileged dims, appended to the policy's 33 for the critic only.

        Everything the actor is denied and the value function needs: where the
        drone actually is relative to the gate it is being scored on, where the
        gate after it actually is, and how fast it is actually going. All of it
        noise-free — a critic that has to fly through the actor's sensor error
        is estimating the value of a state it still cannot resolve.
        """

        root_pos_g = ObsTerm(func=mdp.root_pos_g)
        pose_in_gate = ObsTerm(func=mdp.root_pose_g, params={"command_name": "target"})
        next_gate_in_gate = ObsTerm(
            func=mdp.next_gate_pose_g, params={"command_name": "target"}
        )
        vel_w = ObsTerm(func=mdp.root_lin_vel_w)
        ang_vel_w = ObsTerm(func=mdp.root_ang_vel_w)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    """The EECS106B-team1 reward, ported whole — scales AND structure.

    Their ``cfg/task/DroneRace.yaml`` numbers, with the three pieces of the
    design that are structure rather than weight and that a numbers-only port
    silently drops:

    * **Progress routes around a gate it has passed** (team1
      drone_race.py:1049-1071). Distance-to-centre progress pays a drone that
      has overshot to fly back through the frame; team1 re-aims at a waypoint
      beside and in front of the gate the moment the drone is on the wrong
      side, so the only rewarded recovery is the legal one.
    * **Uprightness is a penalty, not a bonus** (``clamp_max(up_z, 0)``). An
      ``up_z + 1`` bonus pays for every level step, which at a 60 s episode
      outweighs a gate and is precisely the shape that produced a hovering
      policy.
    * **Crashes take the MAX of five costs, not the sum** — every crash costs
      what its worst component costs, so the gradient ranks crashing against
      not crashing rather than one crash against another.

    Weights carry the repo's ``/step_dt`` convention. Terms team1 configures to
    zero (``reward_speed_scale``, ``punishment_truncated``) are simply absent,
    and there is deliberately no spin or effort penalty: nothing taxes control
    authority, so the policy is free to fly aggressively.
    """

    # 4.0 x distance closed on the routed target. team1: reward_progress_scale
    progress = RewTerm(
        func=mdp.progress_side_routed,
        weight=0.4 * PER_STEP,
        params={"command_name": "target"},
    )
    # FLAT +50 per gate — not gate-index-scaled. Index scaling makes the last
    # of 17 gates worth 17x the first, so the advantage estimate ends up
    # dominated by how far down the course a rollout happened to get rather
    # than by what the policy did. team1: reward_gate_passage.
    gate = RewTerm(
        func=mdp.gate_passed_flat,
        weight=5.0 * PER_STEP,
        params={"command_name": "target"},
    )
    # team1: reward_uprightness_scale, positive weight on a <= 0 value.
    inverted = RewTerm(func=mdp.inverted, weight=0.0007 * PER_STEP)
    # team1: punishment_living, per step. Dawdling is strictly worse than
    # progressing — this is the pressure to keep moving.
    living = RewTerm(func=mdp.is_alive, weight=-0.005 * PER_STEP)
    # A full race cannot trade a few gates for a terminal impact. The team1
    # ratio (-40 crash / +50 gate) still made two fast gates followed by a
    # crash profitable on this 17-gate task: fixed-pad PPO drove collision
    # termination to 67% by iteration 7. Scale the existing worst-component
    # cost to -200 against +50 per gate, so surviving to later gates dominates.
    crash = RewTerm(func=mdp.worst_crash_penalty, weight=-0.5 * PER_STEP)
    # Not team1's (their episodes are bounded by max_episode_length alone).
    # Kept because a 17-gate course at 60 s gives a stalled env far more room
    # to sit still than team1's 13-gate lap did.
    stall = RewTerm(
        func=mdp.is_terminated_term,
        weight=-4.0 * PER_STEP,
        params={"term_keys": ["stalled"]},
    )
    # Deployment sends the deterministic actor output directly. Penalize the
    # otherwise invisible part beyond the action contract so the learned mean,
    # not merely the environment after clipping, stays deployable.
    action_bounds = RewTerm(func=mdp.action_bound_violation, weight=-0.05 * PER_STEP)
    # Reward keeping the active gate inside the camera frustum. In deployment,
    # 8/10 crashes occurred during detector dropout caused by aggressive
    # nose-down flight that pushed the gate above the camera FOV. This term
    # teaches the policy to moderate pitch so the detector can maintain lock.
    # Weight is mild: 0.1 per step when fully visible, comparable to the
    # living penalty (0.005), so it nudges pitch without dominating the
    # gate-progress gradient.
    gate_visible = RewTerm(
        func=mdp.gate_in_camera,
        weight=0.01 * PER_STEP,
        params={"command_name": "target"},
    )


@configclass
class TerminationsCfg(q1.TerminationsCfg):
    """106B terminal conditions plus the two team1 adds.

    team1's ``crashed`` is a five-way OR, and three of its members had no
    counterpart in the 106B port: descending through the floor, crossing a
    gate plane outside the opening, and crossing any gate plane backwards.
    Leaving them non-terminal is what let a policy farm progress by charging
    gate planes and by re-crossing gates it had already passed — but a MISS is
    still not terminal, which both student teams converged on independently
    and team2's commit calls CRUCIAL: 39% of episodes were dying on a
    gate-plane miss, each having seen ~1.5 m of track, so gates 2+ never got a
    gradient at all.
    """

    # team1 hit_floor is z < 0.5. Ours is lower because the MegaSaM rail
    # reconstructs the pad region as much as 1.8 m below the ground plane, so
    # a rail spawn clamps to 0.35 m (commands.py:_rail_reset) and a 0.5 m floor
    # would terminate a tenth of all spawns before the first action.
    floor = DoneTerm(func=mdp.below_floor, params={"minimum_height": 0.3})
    reverse_gate = DoneTerm(
        func=mdp.reverse_gate_crossing, params={"command_name": "target"}
    )


def post_init_q2(cfg: ManagerBasedRLEnvCfg, *, is_play: bool) -> None:
    """Everything the training and eval configs share: track, plant, timing."""
    # Reuse the 106B CTBR timing, event wiring and gate-credit geometry.
    q1._post_init_106b(cfg, is_play=is_play)
    cfg.events.set_body_physics.params["spec_name"] = "aigp"
    # AIGP plant, re-identified on the 11 q2data3 competition-sim laps
    # (first-order-plus-delay, multi-start Nelder-Mead, 100 Hz resampled IMU).
    # Roll/pitch poles (65/60) are the median of 8–11 clean flights (std 5/12);
    # yaw is from the earlier bag fit (this analysis gives ~199 ± 52, implausibly
    # fast — the code's 42.9 and the other agent's 48 agree on ~45).
    # dc-gain-1.0 convention: the MAVLink bridge prescales rate commands per axis
    # by _deployment_rate_comp (0.387/0.388/0.444).
    act = cfg.actions.control_action
    act.action_squash_blend = 1.0
    # Fifteen percent above the maximum human MAV fields, transformed by the
    # identified live DC gains. Deployment maps these physical targets back to
    # fields 0.639/0.640/0.577, all inside the tested central response.
    act.max_body_rates = (1.65, 1.65, 1.30)
    act.rate_poles = (65.0, 60.0, 45.0)
    # Clean open-loop AIGP pulses reached at least 291/223/142 rad/s^2 at a
    # 2 rad/s MAV field. These remain lower bounds: the 3 rad/s trial reached
    # ~10 rad/s before attitude/contact made further inference invalid.
    act.rate_acc_caps = (180.0, 125.0, 95.0)
    # q2data3 laps show ~10 ms transport delay on roll/pitch (1 step) and
    # ~20 ms on yaw (2 steps). The earlier bag fit gave 3/3/2 steps; the
    # difference likely reflects the competition sim's tighter loop.
    # Collective delay bumped from 1 to 2 steps based on competition-sim
    # held-out qualification (q2_competition_calibration.json).
    act.action_latency_steps = (1, 1, 2, 2)
    # Competition-sim drag identified on held-out run (was 0.0493 from q2data3
    # manual flights; 0.0312 is the policy-speed regime measurement).
    act.drag_coef = 0.03116865773937913
    # Airspeed-thrust blend disabled: the competition sim's thrust does not
    # converge to a speed-dependent equilibrium the way the default model
    # assumes.  Qualified on the held-out run.
    act.airspeed_thrust_wmax = 0.0
    # AIGP thrust curve, identified on the 11 q2data3 racing laps (33k airborne
    # samples, pad-seated prefix removed): T/W = 7.435u^2 + 1.537u - 0.024,
    # R^2 0.9997 on binned medians vs 0.981 for the best straight line, hover
    # stick 0.28. The old linear t2w 3.108 could not reach the T/W 3.6 these
    # demonstrations actually use, so the expert trajectories were not flyable
    # in sim even in principle. Cap set just above the observed maximum rather
    # than at the quadratic's unobserved full-stick extrapolation (cmd never
    # exceeds 0.65 in the data).
    # Policy stick u maps directly to live MAV collective 0..0.71. Folding
    # x=0.71u into the measured live curve removes deployment inversion and
    # leaves 10% command headroom above the human maximum 0.646.
    act.thrust_curve = (3.748, 1.091, -0.024)
    act.thrust_to_weight_max = 5.0
    # gate_center_z_offset describes the ASSET, and the asset is not ambiguous:
    # grand_prix_gate.usda anchors its prim at the frame bottom and its side
    # bars span z in [0.61, 2.11], so the flyable opening is centred 1.36 m up.
    # It was briefly set to 0.0 here to absorb a disagreement about what the
    # MegaSaM map's z means, and that put the credited 1.5 m box at the prim
    # origin -- straddling the solid bottom bar (z in [0, 0.61], the full
    # width of the frame), with the only creditable path being UNDER the gate.
    # The lineup spawn then aimed every episode at the bar and the task scored
    # exactly zero gates. A map-convention question is fixed in the map; on a
    # procedurally sampled course there is no map, and what has to hold is that
    # the credited opening IS the physical one. q1._post_init_106b already sets
    # the asset's 1.36, so this is deliberately not overridden.
    # Plant DR stays off: the one channel a racing policy must trust, thrust, is
    # the one system ID could not resolve (holdout R^2 -2.09), and widening it
    # made commanded T/W non-monotonic in achieved acceleration
    # (scripts/hover_probe.py). Gate DR is a separate question and is answered
    # in the training config, which jitters the real course rather than
    # replacing it.
    # Narrow, measurement-centred DR. Pole uncertainty and transport delay are
    # randomized separately so training never double-counts the same lag.
    # Widened to span the bag-fit poles (122/120) at the upper end:
    # nominal 65 × 1.90 ≈ 124, nominal 60 × 1.95 ≈ 117.
    act.dr_rate_gain_scale = ((0.70, 1.90), (0.70, 1.95), (0.85, 1.15))
    act.dr_action_latency_jitter = (-1, 1)
    act.dr_t2w_scale = (0.92, 1.08)
    act.dr_drag_coef_scale = (0.85, 1.15)
    act.dr_inertia_scale = (0.90, 1.10)
    act.dr_tau_up = (0.12, 0.23)
    act.dr_tau_down = (0.12, 0.23)
    # Airspeed-thrust blend is disabled (wmax=0), so its DR is meaningless.
    act.dr_airspeed_thrust_tw = None
    # ...but NOT the sensor noise, which is not randomization: it is what the
    # deployed drone's IMU and detector actually report. Training clean and
    # adding noise afterwards produces a policy that has never had to fly
    # through its own sensor error.
    cfg.observations.policy.enable_corruption = True
    # Spawn facing the bearing to gate 1, which on the official config sits
    # 10.74 m down +x and 6 cm off the centreline — the course runs +x, not the
    # +y of the reconstruction or the -y baked into _post_init_106b.
    yaw = math.atan2(GATE_1_XY[1], GATE_1_XY[0])
    # Isaac/ENU convention used by this task: positive pitch is nose-down.
    pitch = math.radians(17.8)
    cfg.scene.robot.init_state.rot = (
        math.cos(yaw / 2.0) * math.cos(pitch / 2.0),
        -math.sin(yaw / 2.0) * math.sin(pitch / 2.0),
        math.cos(yaw / 2.0) * math.sin(pitch / 2.0),
        math.sin(yaw / 2.0) * math.cos(pitch / 2.0),
    )
    cfg.viewer.eye = (-25.0, -30.0, 20.0)
    cfg.viewer.lookat = (60.0, 5.0, 3.0)
    # 255 m of gate-to-gate racing line. The lap to beat is 34.5 s (good_01)
    # and the target is under 12 s, i.e. 21.3 m/s along the polyline, so 60 s
    # leaves room to be slow while learning without paying for episodes that
    # have stopped being informative.
    cfg.episode_length_s = 60


@configclass
class DroneRacerEnvCfg_Q2(ManagerBasedRLEnvCfg):
    """Training: the egocentric 17-gate task with team1's episode initialization.

    Half the resets come from the per-gate state replay buffer; the other half
    start 1.5 m in front of a uniformly random gate, centred on the opening,
    nearly at rest, with attitude and position jitter. A random policy solves
    "cross the gate 1.5 m ahead of you" by accident often enough to get a
    gradient, and the replay buffer then grows outward from wherever the policy
    actually survived — the curriculum builds itself. This is the piece that
    made team1's run cheap (3.5 gates at 16 M frames).

    What it replaces is demonstration-rail RSI, which spawns on a human's racing
    line at ~6.4 m/s with the gate ~8 m ahead and off-axis: better states to be
    good at, much worse states to learn from, since they require a correct
    high-speed approach before any gate is ever passed. The rail does not
    contribute here at all any more — it is expressed in the coordinates of the
    reconstruction this task no longer uses.

    Ranges are team1's (``drone_race.py:_reset_idx``, ``init_pos_dist`` /
    ``init_rpy_dist`` de-meaned). Two deviations, both deliberate: heading is
    jittered about the GATE bearing rather than pinned to world +x (team1's
    gates are one compact circuit; ours turn through 255 m of course), and
    velocity gets a small jitter instead of exactly zero, so the policy does not
    learn that every episode begins perfectly still.
    """

    scene: DroneRacerSceneQ2Cfg = DroneRacerSceneQ2Cfg(num_envs=4096, env_spacing=0.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: q1.ActionsCfg = q1.ActionsCfg()
    commands: q1.CommandsCfg = q1.CommandsCfg()
    events: q1.EventCfg = q1.EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        post_init_q2(self, is_play=False)
        # Fly the REAL course, jittered. Until 2026-07-28 this line sampled a
        # fresh procedural course every reset
        # (:func:`randomization.sample_procedural_track`, kept and still registered),
        # because the map was a reconstruction that disagreed with its own
        # demonstration rail by ~1 m and training a policy to memorise it would
        # have been training it to be wrong. The official track config is
        # metric ground truth, so that hedge is now pure cost: it spent every
        # sample on courses the race does not contain.
        #
        # What survives is the half of the argument that was never about map
        # error — a policy that has only ever seen one gate layout memorises
        # it, and Green et al. measure exactly that (a memorising policy turns
        # right on an unseen track because its training track's first turn was
        # right). So the gates still move, by enough that no fixed trajectory
        # survives and little enough that the course is still this course:
        # ±0.4 m laterally, ±0.25 m in z, ±3 deg of yaw, per gate per episode.
        # Scale DR is gone with the reconstruction that motivated it — the
        # course is 255 m of measured metres, not 255 m ±2%.
        self.events.randomize_gates = EventTerm(
            func=randomization.randomize_gate_poses,
            mode="reset",
            params={
                "pos_range": {"x": (-0.4, 0.4), "y": (-0.4, 0.4), "z": (-0.25, 0.25)},
                "yaw_range": (-0.05, 0.05),
                "scale_range": (1.0, 1.0),
            },
        )

        target = self.commands.target
        target.gate_lineup_distance = 1.5
        target.replay_buffer_frac = 0.5
        # team1 banks any surviving upright state from step one. Requiring a
        # gate first leaves the buffer empty exactly while the policy most
        # needs states near the gates it is failing at.
        target.replay_min_gates_to_bank = 0
        target.reset_pose_range = {
            "x": (-0.6, 0.6),
            "y": (-0.45, 0.45),
            "z": (-0.35, 0.35),
            "roll": (-0.2 * math.pi, 0.2 * math.pi),
            "pitch": (-0.2 * math.pi, 0.2 * math.pi),
            "yaw": (-0.3, 0.3),
        }
        target.reset_velocity_range = {
            "x": (-0.2, 0.2),
            "y": (-0.2, 0.2),
            "z": (-0.2, 0.2),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.1, 0.1),
        }
        # The lineup places the drone itself; the pad-start event would only
        # fight it for the envs that are not coming from the replay buffer.
        self.events.reset_base = None
        self.events.gate_overrides = EventTerm(
            func=randomization.apply_gate_overrides,
            mode="reset",
            params={"overrides_path": GATE_OVERRIDES_JSON},
        )
        # ``target.rail_json`` stays None (its default). The demonstration rail
        # is one human's racing line expressed in the OLD reconstruction's
        # coordinates, so it does not describe this course and must not seed
        # the replay buffer; the buffer starts empty and fills from step one
        # with states this policy survived here, which is what
        # replay_min_gates_to_bank = 0 above is for.


@configclass
class DroneRacerEnvCfg_Q2_PLAY(DroneRacerEnvCfg_Q2):
    """Eval: the race as raced — pad start, all 17 gates, no spawn scheme.

    Inherits the task and deliberately does NOT chain ``__post_init__``: the
    replay buffer, the gate lineup and the rail are training scaffolding, and
    an evaluation that kept them would not be measuring the race. The detector
    and IMU noise stay, because they are the sensors, not the scaffolding.
    """

    def __post_init__(self) -> None:
        post_init_q2(self, is_play=True)
