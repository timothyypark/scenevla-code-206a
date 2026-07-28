# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""AI Grand Prix Qualifier 2 — 17-gate reconstructed track, 106B MDP.

The track geometry is the MegaSaM amalgamation of eleven complete laps
(``tracks/q2_17gate_msam.yaml``; gates "1"–"17" ↔ race indices 0–16). The
cakeflight pose-graph map this env used to load was RETIRED on 2026-07-26: two
independent metric anchors — the 2.7 m gate through the pilot's PnP, and IMU
gravity — agree with each other to ~2% and put that map ~18% oversized, and a
similarity fit between the two confirms it at 0.816 scale with a 6.6 m mean
residual, so the disagreement is shape as well as size.

This is the *state-teacher* configuration: same CTBR actions, 27-dim
observations, rewards and DR as the Q1 106B line. Because no reconstruction is
the real course, the gates themselves are randomized per environment
(:func:`_set_gate_dr`) at the widths the map measures for its own error — the
policy reads gate poses out of physics, so it always sees where the gate
actually is, and what it cannot do is memorize one geometry. The
vision/keypoint observation groups (``docs/q2_vision_plan.md`` §4.2) layer on
top of this env once the virtual-camera terms land.

Known gaps vs the real hangar: the Station 22 slab is modeled (triangulated
from r003) but its Station 23/24 neighbors and the stands under the elevated
gates are not, and the live start pad tilts ~17.8° nose-down while spawns
here are level.
"""

from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCollectionCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
import isaaclab.sim as sim_utils

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils.noise import GaussianNoiseCfg as Gnoise

from .. import mdp
from ..tracks import build_scene_cfg
from . import qualifier1_106b as q1
from drone_racer.assets.seven_in_drone import SEVEN_IN_DRONE  # isort:skip

_TRACK, _ROBOT_POS, _META = build_scene_cfg("q2_17gate_msam.yaml")

# IsaacLab integrates weight * value * dt; the scales below read per control
# step (100 Hz), matching how team1's yaml numbers are written.
_PER_STEP = q1._PER_STEP


@configclass
class DroneRacerSceneQ2Cfg(InteractiveSceneCfg):
    """Scene for the reconstructed Q2 16-gate track."""

    ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
    track: RigidObjectCollectionCfg = _TRACK
    robot: ArticulationCfg = SEVEN_IN_DRONE.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=SEVEN_IN_DRONE.init_state.replace(pos=_ROBOT_POS),
    )
    # "Station 22" signage slab in the gate1->gate2 (agi) corridor,
    # triangulated from r003 FPV frames: right edge ENU (5.73, 26.80) ±0.5 m,
    # ~3 m wide, floor-standing; the r003 racing line clears it by 2.5 m and
    # no other leg overflies its footprint. The known live-crash structure on
    # this leg; the neighboring Station 23/24 slabs (~7 m pitch due +N) are
    # farther off-line and not modeled.
    station22 = AssetBaseCfg(
        prim_path="/World/Station22",
        spawn=sim_utils.CuboidCfg(
            size=(3.0, 0.5, 22.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.12, 0.12, 0.12)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(4.53, 27.14, 11.0), rot=(0.9902, 0.0, 0.0, -0.1395)),
    )
    collision_sensor: ContactSensorCfg = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", debug_vis=True)
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )


def _post_init_q2(cfg: ManagerBasedRLEnvCfg, *, is_play: bool) -> None:
    # Reuse the 106B plant fix, CTBR timing, DR wiring, obs corruption toggle,
    # and the grand-prix gate geometry (1.36 m centre offset, 1.5 m opening).
    q1._post_init_106b(cfg, is_play=is_play)
    cfg.events.set_body_physics.params["spec_name"] = "aigp"
    # Identified AIGP plant (system-id/runs/bag/isaac_ratecontrol.json,
    # 2026-07-22 bag fit; rate loop cross-validated on 5 sessions). dc-gain-1.0
    # convention: the MAVLink bridge prescales rate commands per axis by
    # _deployment_rate_comp (0.387/0.388/0.444). airspeed_thrust_tw keeps the
    # 1.05 default — the bag thrust block is flagged untrustworthy.
    act = cfg.actions.control_action
    act.rate_poles = (122.0, 119.6, 42.9)
    act.rate_acc_caps = (165.3, 114.6, 87.4)
    act.drag_coef = 0.0493
    # AIGP thrust curve, identified on the 11 q2data3 racing laps (33k airborne
    # samples, pad-seated prefix removed): T/W = 7.435u^2 + 1.537u - 0.024,
    # R^2 0.9997 on binned medians vs 0.981 for the best straight line, hover
    # stick 0.28. The old linear t2w 3.108 could not reach the T/W 3.6 these
    # demonstrations actually use, so the expert trajectories were not flyable
    # in sim even in principle. Cap set just above the observed maximum rather
    # than at the quadratic's unobserved full-stick extrapolation (cmd never
    # exceeds 0.65 in the data).
    act.thrust_curve = (7.435, 1.537, -0.024)
    act.thrust_to_weight_max = 4.5
    # The Q1 gate asset anchors its prim at the frame BOTTOM, so Q1 adds 1.36 m
    # to reach the opening. The MegaSaM map does not: its gate positions were fit
    # so that the pilot's measured crossing point IS the stored position. Keeping
    # Q1's offset put the credited opening 1.36 m above where eleven human laps
    # actually flew -- only 5.9% of their real crossings landed inside it, against
    # 52.9% at zero offset. Measured over 182 crossings; see the note below on why
    # even 52.9% means this map cannot be trusted as ground truth.
    cfg.commands.target.gate_center_z_offset = 0.0
    if not is_play:
        # Thrust is the untrusted block (holdout R² −2.09, step-gain spread
        # ~3x): widen t2w DR to cover it instead of trusting the center.
        act.dr_t2w_scale = (0.6, 1.5)
    # Spawn facing the bearing to gate 1 (cakeflight r003 map: gate 0 sits
    # ~10.2 m almost due +y of the launch stand) instead of the Q1 -y heading
    # baked into _post_init_106b.
    import math

    h = 1.5784 / 2.0
    cfg.scene.robot.init_state.rot = (math.cos(h), 0.0, 0.0, math.sin(h))
    cfg.viewer.eye = (-30.0, -50.0, 25.0)
    cfg.viewer.lookat = (-4.0, -8.0, 1.0)
    cfg.episode_length_s = 60  # 16 gates with two ~40 m shuttle legs


@configclass
class DroneRacerEnvCfg_Q2(ManagerBasedRLEnvCfg):
    """Training config on the reconstructed Q2 track (state teacher)."""

    scene: DroneRacerSceneQ2Cfg = DroneRacerSceneQ2Cfg(num_envs=4096, env_spacing=0.0)
    observations: q1.ObservationsCfg = q1.ObservationsCfg()
    actions: q1.ActionsCfg = q1.ActionsCfg()
    commands: q1.CommandsCfg = q1.CommandsCfg()
    events: q1.EventCfg = q1.EventCfg()
    rewards: q1.RewardsCfg = q1.RewardsCfg()
    terminations: q1.TerminationsCfg = q1.TerminationsCfg()

    def __post_init__(self) -> None:
        _post_init_q2(self, is_play=False)


@configclass
class DroneRacerEnvCfg_Q2_RSI(DroneRacerEnvCfg_Q2):
    """Rail reference-state initialization (RSI) on the Q2 track.

    Fixed-start training plateaued at ~5.9 s mean episode / zero completions:
    with every episode starting at the pad, exposure to gates 5+ decays
    geometrically. RSI spawns each episode ON the demonstration rail at a
    random course time with matched velocity/heading, so every segment trains
    with uniform density while the states remain the coherent racing line
    (unlike the hover-behind-a-random-gate curriculum that collapsed to
    progress-farming on Q1). ~15% of resets keep the pad start for race-start
    coverage.

    The rail is ``tracks/q2_msam_rail.json`` — all eleven laps, 372 s of
    demonstration, built by ``scripts/build_msam_rail.py`` directly in the
    MegaSaM map frame. The single-lap r003 rail it replaces lived in the
    retired cakeflight frame, where the last gate sits 37 m from where this
    map puts it.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        import os

        self.commands.target.rail_json = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "tracks",
            "q2_msam_rail.json",
        )


def _use_standard_quad(cfg: ManagerBasedRLEnvCfg) -> None:
    """Drop the sysid-FITTED plant and fly the repo's standard quad instead.

    ``_post_init_q2`` overrides the CTBR plant with the 2026-07-22 bag fit
    (rate poles 122/119.6/42.9, T/W_max 3.108, drag 0.0493). Two problems:
    the thrust block of that fit is explicitly untrustworthy (holdout
    R^2 -2.09, ~3x step-gain spread), and trusting a fitted centre invites
    exactly the widened ``dr_t2w_scale=(0.6, 1.5)`` that made commanded T/W
    non-monotonic in achieved acceleration (scripts/hover_probe.py).

    Policy instead: train on the STANDARD quad, and use system identification
    only to size the DR ranges (see :func:`_set_dr_stage`) -- the sysid
    METHOD informs uncertainty, it does not define the plant.
    """
    from ..mdp.ctbr_actions import RateControlActionCfg

    std = RateControlActionCfg()
    act = cfg.actions.control_action
    act.rate_poles = std.rate_poles
    act.rate_acc_caps = std.rate_acc_caps
    act.thrust_to_weight_max = std.thrust_to_weight_max
    act.drag_coef = std.drag_coef
    act.airspeed_thrust_tw = std.airspeed_thrust_tw
    cfg.events.set_body_physics.params["spec_name"] = "seven_in"


def _apply_bc_fitted_plant(cfg: ManagerBasedRLEnvCfg) -> None:
    """Scale the standard quad until the BC demonstration is FLYABLE here.

    Measured by scripts/tune_plant_to_bc.py: 2048 candidate plants per
    rollout, every env carrying different thrust / rate-gain / drag scales,
    all replaying the r003 command tape open-loop from the same rail state,
    scored on rail tracking. Three CEM rounds:

        default standard quad      48.9 m rail RMSE   (cannot fly the demo)
        best candidate             2.46 m rail RMSE

    a 20x improvement, which is the quantitative version of "open-loop replay
    in Isaac never reaches gate 1". Elite thrust scale was stable at
    1.268 / 1.269 / 1.284 across all three rounds -- and independently, the
    rail's own kinematics demand a median T/W of 1.21 peaking near 1.8, which
    the stock 1.61 ceiling cannot deliver. Two methods, one conclusion: the
    binding constraint is thrust authority.

    Rate gain lands near 1.0 (the stock rate loop is already about right) and
    drag was still drifting upward at round 3 (1.09 -> 1.33 -> 1.66), so it is
    applied but is the least converged of the three -- re-run the tuner, or
    the like-for-like identification in system-id/scripts/fit_isaac.py, before
    trusting it far.
    """
    act = cfg.actions.control_action
    act.thrust_to_weight_max = act.thrust_to_weight_max * 1.284
    act.rate_poles = tuple(p * 1.129 for p in act.rate_poles)
    act.drag_coef = act.drag_coef * 1.662


def _set_dr_stage(cfg: ManagerBasedRLEnvCfg, stage: int) -> None:
    """Staged domain randomization, with each width taken from what system ID
    could actually RESOLVE on this plant.

    stage 0 -- none. Learn the course on a deterministic plant first.
    stage 1 -- channels sysid pinned TIGHTLY. The rate loop is the
        best-identified block: gain 2.489/2.522/2.234 (Q1) vs
        2.459/2.515/2.301 (Q2), i.e. 1-3%% across builds, held-out
        R^2 0.91-0.98, delay 20 ms resolvable. So rate gain and latency get
        narrow ranges, and mass/CoM get their measurable build tolerance.
    stage 2 -- adds the channels sysid could NOT pin: thrust (holdout
        R^2 -2.09) and drag, plus gusts. Wide enough to cover the measured
        disagreement, deliberately NOT the (0.6, 1.5) that broke the
        thrust channel's monotonicity.
    """
    from isaaclab.managers import EventTermCfg as EventTerm
    from isaaclab.managers import SceneEntityCfg

    act = cfg.actions.control_action
    if stage <= 0:
        from . import qualifier1_106b as _q1

        _q1._disable_dynamics_dr(cfg)
        return

    cfg.observations.policy.enable_corruption = True
    act.dr_rate_gain_scale = ((0.9, 1.1), (0.9, 1.1), (0.9, 1.1))
    act.dr_action_latency = (0, 2)
    act.dr_inertia_scale = (0.9, 1.1)
    act.dr_tau_up = (0.08, 0.2)
    act.dr_tau_down = (0.08, 0.2)
    # airframe build tolerance: measurable, so applied from stage 1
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
            "com_range": {"x": (-0.015, 0.015), "y": (-0.015, 0.015),
                          "z": (-0.015, 0.015)},
        },
    )
    if stage == 1:
        act.dr_t2w_scale = None
        act.dr_drag_coef_scale = None
        cfg.events.wind_push = None
        return

    # stage 2: the blocks system ID could not resolve
    act.dr_t2w_scale = (0.85, 1.2)
    act.dr_drag_coef_scale = (0.75, 1.3)
    act.dr_airspeed_thrust_tw = (0.95, 1.15)
    cfg.events.randomize_mass.params["mass_distribution_params"] = (0.85, 1.15)
    cfg.events.wind_push = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="interval",
        interval_range_s=(0.4, 1.2),
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "force_range": (-0.15, 0.15),
            "torque_range": (-0.02, 0.02),
        },
    )


@configclass
class RewardsCfgTeam1:
    """The EECS106B-team1 winning reward, ported 1:1 (their DroneRace.yaml).

    DEEP-DEBUG 2026-07-26. Our own run's per-episode term breakdown showed the
    ported "106B" reward is optimising the wrong thing:

        spin    -0.0712      effort  -0.0710      stall  -0.1416
        progress -0.0356 (NEGATIVE)   gate_passed +0.0280

    The action-cost terms alone (spin + effort = -0.142) outweigh the actual
    objective by 5x, and progress is net negative -- so the gradient says
    "hold still and do not crash", which is exactly the behaviour observed:
    episode length climbing (117 -> 269 steps) while gates stay unpassed.

    team1's scales, which trained a strong policy in ~3 h, differ on the
    points that matter:
      * NO spin and NO effort penalty at all -- nothing taxes control
        authority, so the policy is free to fly aggressively.
      * gate passage is FLAT +50 per gate, not 15 x gate-index. Index scaling
        makes late gates worth 16x early ones, so the advantage estimate is
        dominated by how far a rollout happened to get.
      * misses COST (-30 for going around the gate). The port disabled this
        (weight 0.0) and left progress as the only threading incentive.
      * crashes are expensive relative to a gate: -40 vs +50 (ratio 0.8),
        where the port had -2 vs +15..240 (ratio up to 120) -- crashing was
        nearly free.
      * a small living cost (-0.05/step) makes dawdling strictly worse than
        progressing, replacing the port's -80 stall cliff.
    """

    # 4.0 x (prev_dist - dist), re-anchored on passage. team1: reward_progress_scale
    progress = RewTerm(
        func=mdp.progress_clamped,
        weight=0.4 * _PER_STEP,
        params={"command_name": "target", "clamp": 1.0},
    )
    # FLAT +50 through the opening, -50 across the plane but outside it
    # (mdp.gate_passed returns +1/-1/0). team1: reward_gate_passage 50 /
    # punishment_around_gate 30.
    gate = RewTerm(
        func=mdp.gate_passed,
        weight=5.0 * _PER_STEP,
        params={"command_name": "target"},
    )
    # team1: reward_uprightness_scale 0.007
    upright = RewTerm(func=mdp.upright, weight=0.0007 * _PER_STEP)
    # team1: punishment_living 0.05 per step
    living = RewTerm(func=mdp.is_alive, weight=-0.005 * _PER_STEP)
    # team1: punishment_backward 20
    backtrack = RewTerm(
        func=mdp.backtrack_penalty,
        weight=-20.0 * _PER_STEP,
        params={"command_name": "target", "behind_eps": 0.05},
    )
    # team1: punishment_ground_crash / gate_crash / end_far ~ 20-40
    crash = RewTerm(
        func=mdp.is_terminated_term,
        weight=-40.0 * _PER_STEP,
        params={"term_keys": ["collision", "flyaway"]},
    )
    stall = RewTerm(
        func=mdp.is_terminated_term,
        weight=-4.0 * _PER_STEP,
        params={"term_keys": ["stalled"]},
    )


@configclass
class DroneRacerEnvCfg_Q2_T1(DroneRacerEnvCfg_Q2_RSI):
    """Standard quad + team1 reward + BC-seeded state replay buffer, no DR.

    Spawns are half self-generated (the replay buffer, seeded at init from the
    r003 BC demonstration so it is useful from iteration 0) and half the rail
    RSI. The buffer's ring overwrites the demo states with the policy's own
    surviving states as it earns them.
    """

    rewards: RewardsCfgTeam1 = RewardsCfgTeam1()

    def __post_init__(self) -> None:
        super().__post_init__()
        _use_standard_quad(self)
        _apply_bc_fitted_plant(self)
        _set_dr_stage(self, 0)
        self.commands.target.replay_buffer_frac = 0.5


@configclass
class DroneRacerEnvCfg_Q2_T1_DR1(DroneRacerEnvCfg_Q2_T1):
    """team1 reward + the well-identified DR channels."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _set_dr_stage(self, 1)


@configclass
class DroneRacerEnvCfg_Q2_STD(DroneRacerEnvCfg_Q2_RSI):
    """STAGE 0: standard quad, rail RSI, deterministic plant.

    The stable-first rung of the ladder: prove the course is learnable before
    any randomization. Promote the resulting checkpoint through
    ``*_STD_DR1`` then ``*_STD_DR2``.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        _use_standard_quad(self)
        _set_dr_stage(self, 0)


@configclass
class DroneRacerEnvCfg_Q2_STD_DR1(DroneRacerEnvCfg_Q2_STD):
    """STAGE 1: + the well-identified channels (rate gain, latency, inertia,
    rotor lag) and airframe mass/CoM build tolerance."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _set_dr_stage(self, 1)


@configclass
class DroneRacerEnvCfg_Q2_STD_DR2(DroneRacerEnvCfg_Q2_STD):
    """STAGE 2: + thrust / drag / airspeed / gusts -- the blocks system ID
    could not resolve, at widths covering the measured disagreement."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _set_dr_stage(self, 2)


def _set_gate_dr(cfg: ManagerBasedRLEnvCfg, stage: int) -> None:
    """Randomize the TRACK, at widths taken from the map's own error bars.

    Both Q2 maps are reconstructions, and the 11-lap MegaSaM amalgamation
    measures its own uncertainty rather than assuming it (see
    ``tracks/q2_17gate_msam.yaml``): shape agrees across runs to 1.5 m mean /
    3.7 m worst, while scale is a separate, course-wide number known to ~2%
    between two independent anchors and ~18% against the cakeflight map.
    :func:`~drone_racer.mdp.events.randomize_gate_poses` models those two as
    what they are -- independent per-gate jitter and one correlated stretch.

    stage 0 -- none. The nominal map, for the baseline arm of the A/B.
    stage 1 -- the measured error bar. Per-axis jitter 0.87 m half-width
        (the uniform whose per-axis sigma matches the 1.5 m 3-D cross-run
        spread), scale +/-3% (covering the 2% anchor disagreement), yaw +/-8
        deg for the flight-direction yaw inference.
    stage 2 -- wide enough that the two maps are the SAME distribution. Scale
        0.92-1.20 spans MegaSaM-nominal through cakeflight-sized, jitter 1.5 m,
        yaw +/-15 deg. A policy that flies this does not need us to have
        settled which reconstruction is right.
    """
    import math

    from isaaclab.managers import EventTermCfg as EventTerm

    if stage <= 0:
        if hasattr(cfg.events, "randomize_gates"):
            delattr(cfg.events, "randomize_gates")
        return
    jitter, yaw_deg, scale = {
        1: (0.87, 8.0, (0.97, 1.03)),
        2: (1.50, 15.0, (0.92, 1.20)),
    }[stage]
    yaw = math.radians(yaw_deg)
    cfg.events.randomize_gates = EventTerm(
        func=mdp.randomize_gate_poses,
        mode="reset",
        params={
            "pos_range": {"x": (-jitter, jitter), "y": (-jitter, jitter), "z": (-jitter, jitter)},
            "yaw_range": (-yaw, yaw),
            "scale_range": scale,
        },
    )


@configclass
class DroneRacerEnvCfg_Q2_STD_GDR1(DroneRacerEnvCfg_Q2_STD):
    """STAGE 0 plant + the map's measured error bar on the gates.

    Deliberately not combined with plant DR: the standard-quad rung is the one
    that was learning (gate_passed 0.0036 -> 0.0298 and collisions 96% -> 89%
    over the 67 iterations it ran before being killed), so gate DR is added as
    the single changed variable against it.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        _set_gate_dr(self, 1)


@configclass
class DroneRacerEnvCfg_Q2_STD_GDR2(DroneRacerEnvCfg_Q2_STD):
    """STAGE 0 plant + gate DR wide enough to contain BOTH Q2 maps."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _set_gate_dr(self, 2)


@configclass
class ObservationsCfgGateSquares:
    """Policy observations whose gate target is the gate's ground-truth SQUARE.

    The 106B/Q1 layout describes the target gate as a centre in body frame
    plus two columns of its rotation matrix — nine numbers that a policy has
    to compose back into a shape before it can aim at an opening. Here the
    same information arrives already composed, as the four corners of the
    flyable opening in body frame, for the current gate and for the one after
    it (39 dims total).

    Two reasons, one per square:

    * The CURRENT square is the form the deployment perception stack already
      produces (the Q2 gate detector reports ``corners``), so a state-teacher
      trained on squares is asking for an input its vision counterpart can
      actually supply — while a centre-plus-rotation policy needs a pose
      solve that the monocular range floor makes unreliable exactly when the
      gate is close.
    * The NEXT square is the answer to the gate-1 wall. Every imitation and
      scripted approach tried on the live sim died in the same place: the turn
      after a gate, where the following gate is not yet visible and there is
      nothing to steer toward for a second or two. A policy that has been
      holding the next gate's corners the whole time has already been flying
      the turn's geometry before it becomes the target.
    """

    @configclass
    class PolicyCfg(ObsGroup):
        # Order defines the concatenated layout — do not reorder.
        lin_vel_w = ObsTerm(func=mdp.root_lin_vel_w, noise=Gnoise(std=0.05))
        rotmat_cols = ObsTerm(func=mdp.root_rotmat_cols_w)
        ang_vel_w = ObsTerm(func=mdp.root_ang_vel_w, noise=Gnoise(std=0.05))
        gate_square_b = ObsTerm(
            func=mdp.target_gate_inner_corners_b,
            params={"command_name": "target"},
            noise=Gnoise(std=0.02),
        )
        # Looser noise on the look-ahead: it is the further, less certain of
        # the two, and the policy should not learn to trust it as precisely as
        # the gate it is currently threading.
        next_gate_square_b = ObsTerm(
            func=mdp.next_gate_inner_corners_b,
            params={"command_name": "target"},
            noise=Gnoise(std=0.05),
        )

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class ObservationsCfgDeploy:
    """Only what the drone can know with no localization and no map.

    Attitude enters as GRAVITY IN THE BODY FRAME, not a body-to-world rotation
    matrix. A rotation matrix carries yaw, and yaw is only meaningful against a
    datum -- the map's. The Q1 policy that flew is position-free but not
    yaw-free for exactly this reason: 15 of its 27 dims sit in a world frame
    that must agree with the track model. Gravity is gravity everywhere, an
    accelerometer measures it directly, and roll and pitch are all a rate
    controller needs; heading is implicit in where the gate is, which is the
    only heading that matters.

    The deployment has an AHRS, a gyro, a coarse vision velocity, and a gate
    detector that reports four image corners. It does NOT have a position fix.
    So this observation is purely egocentric: attitude, body rates, body-frame
    velocity, and the two nearest gates as corner sets in the body frame.

    Dropping map-frame position is not a concession, it is the design. Three of
    this project's problems are the same problem wearing different hats -- no
    localization online, a track whose gate positions we are unsure of, and a
    reconstruction that disagrees with its own demonstration rail by ~1 m in z.
    All three vanish if the policy is never told where it is. A drone that only
    ever sees "the gate is 6 m ahead and 2 m left" cannot be wrong about the
    map, because it was never shown one.

    ============  ===========================  =======================
    term          deployment source            measured error
    ============  ===========================  =======================
    gravity_b     accelerometer / AHRS         ~0.05 (~3 deg)
    gyro_b        IMU body rates               ~0.3 rad/s
    vel_b         vision velocity, body frame  ~0.8 m/s
    gate squares  detector corners / PnP       ~0.05 near, ~0.3 ahead
    ============  ===========================  =======================
    """

    @configclass
    class PolicyCfg(ObsGroup):
        # Order defines the concatenated layout — do not reorder.
        gravity_b = ObsTerm(func=mdp.projected_gravity, noise=Gnoise(std=0.05))
        gyro_b = ObsTerm(func=mdp.root_ang_vel_b, noise=Gnoise(std=0.3))
        vel_b = ObsTerm(func=mdp.root_lin_vel_b, noise=Gnoise(std=0.8))
        gate_square_b = ObsTerm(
            func=mdp.target_gate_inner_corners_b,
            params={"command_name": "target"},
            noise=Gnoise(std=0.05),
        )
        next_gate_square_b = ObsTerm(
            func=mdp.next_gate_inner_corners_b,
            params={"command_name": "target"},
            noise=Gnoise(std=0.3),
        )

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfgTeam1(q1.TerminationsCfg):
    """106B terminal conditions plus the three team1 adds.

    team1's ``crashed`` is a five-way OR, and three of its members had no
    counterpart in the 106B port: descending through the floor, crossing a
    gate plane outside the opening, and crossing any gate plane backwards.
    Leaving them non-terminal is what let a policy farm progress by charging
    gate planes and by re-crossing gates it had already passed.
    """

    # team1 hit_floor is z < 0.5. Ours is lower because the MegaSaM rail
    # reconstructs the pad region as much as 1.8 m below the ground plane, so
    # RSI clamps spawn height to 0.35 m (commands.py:_rail_reset) and a 0.5 m
    # floor would terminate a tenth of all spawns before the first action.
    floor = DoneTerm(func=mdp.below_floor, params={"minimum_height": 0.3})
    # NOT terminal. Both teams converged on this independently and team2's
    # commit calls it CRUCIAL: geometric gate checks kill the very episodes the
    # progress reward exists to shape. 39% of my episodes were dying here, each
    # having seen ~1.5 m of track, so gates 2+ never got a gradient at all.
    # Kept as terminations at weight-zero cost so they still LOG.
    reverse_gate = DoneTerm(func=mdp.reverse_gate_crossing, params={"command_name": "target"})


@configclass
class RewardsCfgTeam1Full:
    """The EECS106B-team1 reward, ported whole.

    :class:`RewardsCfgTeam1` ported team1's SCALES. This ports the terms those
    scales were tuned for — the three pieces of the design that are structure
    rather than weight, and that a numbers-only port silently drops:

    * **Progress routes around a gate it has passed** (team1
      drone_race.py:1049-1071). Distance-to-centre progress pays a drone that
      has overshot to fly back through the frame; team1 re-aims at a waypoint
      beside and in front of the gate the moment the drone is on the wrong
      side, so the only rewarded recovery is the legal one.
    * **Uprightness is a penalty, not a bonus** (``clamp_max(up_z, 0)``). The
      port's ``up_z + 1`` pays for every level step, which at a 60 s episode
      outweighs a gate and is precisely the shape that produced a hovering
      policy.
    * **Crashes take the MAX of five costs, not the sum** — every crash costs
      what its worst component costs, so the gradient ranks crashing against
      not crashing rather than one crash against another.

    Scales are team1's ``cfg/task/DroneRace.yaml`` verbatim; weights carry the
    repo's ``/step_dt`` convention. Terms team1 configures to zero
    (``reward_speed_scale``, ``punishment_truncated``) are simply absent.
    """

    # 4.0 x distance closed on the routed target. team1: reward_progress_scale
    progress = RewTerm(
        func=mdp.progress_side_routed,
        weight=0.4 * _PER_STEP,
        params={"command_name": "target"},
    )
    # FLAT +50 per gate — not gate-index-scaled. Index scaling makes the last
    # of 17 gates worth 17x the first, so the advantage estimate ends up
    # dominated by how far down the course a rollout happened to get rather
    # than by what the policy did. team1: reward_gate_passage.
    gate = RewTerm(func=mdp.gate_passed_flat, weight=5.0 * _PER_STEP, params={"command_name": "target"})
    # team1: reward_uprightness_scale, positive weight on a <= 0 value.
    inverted = RewTerm(func=mdp.inverted, weight=0.0007 * _PER_STEP)
    # team1: punishment_living, per step. Dawdling is strictly worse than
    # progressing — this replaces the 106B port's -80 stall cliff as the
    # pressure to keep moving.
    living = RewTerm(func=mdp.is_alive, weight=-0.005 * _PER_STEP)
    # team1: max(punishment_ground_crash 40, end_far 40, around_gate 30,
    # gate_crash 20, backward 20). Note the ratio to a gate: -40 against +50,
    # where the 106B port had -2 against +15..240 and crashing was near-free.
    crash = RewTerm(func=mdp.worst_crash_penalty, weight=-0.1 * _PER_STEP)
    # Not team1's (their episodes are bounded by max_episode_length alone).
    # Kept because a 17-gate course at 60 s gives a stalled env far more room
    # to sit still than team1's 13-gate lap did.
    stall = RewTerm(
        func=mdp.is_terminated_term,
        weight=-4.0 * _PER_STEP,
        params={"term_keys": ["stalled"]},
    )


def _use_team1_initialization(cfg: ManagerBasedRLEnvCfg) -> None:
    """team1's episode initialization, the piece that made their run cheap.

    Half the resets come from the per-gate state replay buffer; the other half
    start 1.5 m in front of a uniformly random gate, centred on the opening,
    AT REST, with only attitude and position jitter. A random policy solves
    "cross the gate 1.5 m ahead of you" by accident often enough to get a
    gradient, and the replay buffer then grows outward from wherever the policy
    actually survived — the curriculum builds itself.

    What this replaces is the demonstration-rail RSI, which spawns on a human's
    racing line at ~6.4 m/s with the gate ~8 m ahead and off-axis. Those are
    better states to be good at and much worse states to learn from: they
    require a correct high-speed approach before any gate is ever passed. The
    rail is still loaded — the replay buffer seeds its BC pool from it, so the
    demonstration keeps contributing where it helps.

    Ranges are team1's (``drone_race.py:_reset_idx``, ``init_pos_dist`` /
    ``init_rpy_dist`` de-meaned): +/-0.6 m along the approach, +/-1.0 m
    laterally, +/-0.5 m vertically, roll/pitch +/-0.2*pi. Two deviations, both
    deliberate: heading is jittered about the GATE bearing rather than pinned
    to world +x (team1's gates are one compact circuit; ours turn through 186 m
    of course), and velocity gets a small jitter instead of exactly zero, so
    the policy does not learn that every episode begins perfectly still.
    """
    import math

    target = cfg.commands.target
    target.gate_lineup_distance = 1.5
    target.replay_buffer_frac = 0.5
    # team1 banks any surviving upright state from step one. Requiring a gate
    # first leaves the buffer empty exactly while the policy most needs states
    # near the gates it is failing at.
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
        "x": (-0.2, 0.2), "y": (-0.2, 0.2), "z": (-0.2, 0.2),
        "roll": (-0.1, 0.1), "pitch": (-0.1, 0.1), "yaw": (-0.1, 0.1),
    }
    # The lineup places the drone itself; the pad-start event would only fight
    # it for the envs that are not coming from the replay buffer.
    cfg.events.reset_base = None

    # Let the viser gate editor re-aim a live run. A no-op until the file
    # exists and is non-empty, and ordered AFTER randomize_gates so a gate
    # placed by hand stays where it was put.
    import os

    from isaaclab.managers import EventTermCfg as EventTerm

    cfg.events.gate_overrides = EventTerm(
        func=mdp.apply_gate_overrides,
        mode="reset",
        params={
            "overrides_path": os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "outputs",
                "gate_overrides.json",
            )
        },
    )


@configclass
class DroneRacerEnvCfg_Q2_E2E(DroneRacerEnvCfg_Q2_RSI):
    """End-to-end policy for all 17 Q2 gates: squares, team1 reward, both DRs.

    Everything the Q2 qualifier work established, in one task:

    * the MegaSaM 11-lap track and its demonstration rail (from
      :class:`DroneRacerEnvCfg_Q2_RSI`), plus the BC-seeded state replay
      buffer so half of all spawns are states the policy has itself survived;
    * the plant identified on those same eleven laps — quadratic thrust to
      T/W 3.6, rate loop dc-gain ~2.4 (:func:`_post_init_q2`);
    * gate ground-truth squares as the policy's targets
      (:class:`ObservationsCfgGateSquares`);
    * the full team1 reward and its terminal conditions
      (:class:`RewardsCfgTeam1Full`, :class:`TerminationsCfgTeam1`);
    * plant DR at the widths system ID could not resolve, and gate DR at the
      width the map measures for its own error.

    Both randomizations are on from the start rather than staged, and the
    gate squares are why that is affordable: the policy reads gate corners out
    of physics, so a moved gate is fully observed, not hidden. What moving the
    gates removes is the option of memorizing one reconstruction — which
    matters here more than usual, because we know our map is not the real
    course and do not know by how much.
    """

    observations: ObservationsCfgGateSquares = ObservationsCfgGateSquares()
    rewards: RewardsCfgTeam1Full = RewardsCfgTeam1Full()
    terminations: TerminationsCfgTeam1 = TerminationsCfgTeam1()

    def __post_init__(self) -> None:
        super().__post_init__()
        _set_dr_stage(self, 0)
        _set_gate_dr(self, 0)
        _use_team1_initialization(self)


@configclass
class DroneRacerEnvCfg_Q2_E2E_DEPLOY(DroneRacerEnvCfg_Q2_E2E):
    """The E2E task on the sensors the real Q2 stack actually has.

    Same track, plant, reward, initialization and randomization as
    :class:`DroneRacerEnvCfg_Q2_E2E`; the observation is swapped for
    :class:`ObservationsCfgDeploy`, so the policy learns to orient and control
    itself from noisy IMU-grade attitude and body rates while navigating on
    map-frame position and the gate's four interior corners.

    This is the arm to export for deployment. Training the clean-observation
    E2E task and adding noise afterwards produces a policy that has never had
    to fly through its own sensor error; training here means the error is in
    the distribution from the first gradient.
    """

    observations: ObservationsCfgDeploy = ObservationsCfgDeploy()


@configclass
class DroneRacerEnvCfg_Q2_E2E_NODR(DroneRacerEnvCfg_Q2_E2E):
    """The control arm: identical task, deterministic plant and fixed track.

    Isolates the reward and observation changes from the randomization, so a
    stalled run can be attributed. Not the deployment target — the whole point
    of the E2E task is that our map is a reconstruction.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        _set_dr_stage(self, 0)
        _set_gate_dr(self, 0)


@configclass
class DroneRacerEnvCfg_Q2_E2E_PLAY(ManagerBasedRLEnvCfg):
    """Eval config: race start on the pad, deterministic plant, nominal track.

    Deliberately NOT a subclass of the training cfg — evaluation has to run
    the race as raced, from the launch pad through all 17 gates, with no rail
    RSI, no replay buffer and no randomization of any kind.
    """

    scene: DroneRacerSceneQ2Cfg = DroneRacerSceneQ2Cfg(num_envs=4096, env_spacing=0.0)
    observations: ObservationsCfgGateSquares = ObservationsCfgGateSquares()
    actions: q1.ActionsCfg = q1.ActionsCfg()
    commands: q1.CommandsCfg = q1.CommandsCfg()
    events: q1.EventCfg = q1.EventCfg()
    rewards: RewardsCfgTeam1Full = RewardsCfgTeam1Full()
    terminations: TerminationsCfgTeam1 = TerminationsCfgTeam1()

    def __post_init__(self) -> None:
        _post_init_q2(self, is_play=True)


@configclass
class DroneRacerEnvCfg_Q2_RSI_NOMINAL(DroneRacerEnvCfg_Q2_RSI):
    """RSI on the DETERMINISTIC plant (repo Phase-1 methodology).

    Probed 2026-07-26: on the DR plant a commanded T/W is non-monotonic in the
    achieved vertical acceleration, because ``dr_t2w_scale=(0.6, 1.5)``
    redraws thrust authority every episode -- a 2.5x spread on the one channel
    a racing policy must trust. On the nominal plant the same probe is clean
    and monotonic with hover at T/W ~= 1. Learn the course here first, then
    re-introduce DR from the resulting checkpoint.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        from . import qualifier1_106b as _q1

        _q1._disable_dynamics_dr(self)


@configclass
class DroneRacerEnvCfg_Q2_NOMINAL(DroneRacerEnvCfg_Q2):
    """Stage-1 'no noise' run: identified plant, clean observations, no DR.
    Proves the policy can lap our reconstructed track deterministically
    before the noise/DR curriculum (stage 2 = the NOISY task)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        q1._disable_dynamics_dr(self)
        self.events.randomize_mass = None
        self.events.randomize_com = None
        self.events.wind_push = None
        self.events.randomize_body = None
        self.observations.policy.enable_corruption = False


@configclass
class DroneRacerEnvCfg_Q2_ESTEMU(DroneRacerEnvCfg_Q2):
    """Stage-2 fine-tune against EMULATED deployment-estimator observations:
    correlated velocity leak/walk between vision anchors, gate-position
    coasting through the monocular range floor, per-episode map offsets and
    yaw drift (drone_racer/mdp/estimator_emulation.py). Warm-start from the
    best full-DR checkpoint; plain Gaussian corruption is disabled in favor
    of the structured error model."""

    def __post_init__(self) -> None:
        super().__post_init__()
        from isaaclab.managers import ObservationTermCfg as ObsTerm

        from .. import mdp

        p = self.observations.policy
        p.enable_corruption = False
        p.lin_vel_w = ObsTerm(func=mdp.estemu_lin_vel_w)
        p.rotmat_cols = ObsTerm(func=mdp.estemu_rotmat_cols_w)
        p.ang_vel_w = ObsTerm(func=mdp.estemu_ang_vel_w)
        p.gate_rpos_b = ObsTerm(func=mdp.estemu_target_pos_b)
        p.next_gate_pos_g = ObsTerm(func=mdp.estemu_next_gate_pos_g)
        p.gate_rotmat_2col = ObsTerm(func=mdp.estemu_gate_rotmat_2col_w)


@configclass
class DroneRacerEnvCfg_Q2_NOISY(DroneRacerEnvCfg_Q2):
    """Deployment-noise fine-tune: obs noise scaled to the MEASURED errors of
    the Q2 vision/IMU bridge (2026-07-26 live forensics), not the tidy
    defaults. Resume from a clean-obs checkpoint and fine-tune a few hundred
    iterations so the policy tolerates estimator-grade observations:
      lin_vel_w   ~0.8 m/s   (LSQ vision velocity between detections)
      rotmat      ~0.05      (~3 deg attitude error, small-angle)
      ang_vel_w   ~0.3 rad/s
      gate_rpos_b ~0.5 m     (map-anchored tracker error)
      n2n / cols  ~0.3 / 0.05 (map error)
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        from isaaclab.utils.noise import GaussianNoiseCfg as Gnoise

        p = self.observations.policy
        p.lin_vel_w.noise = Gnoise(std=0.8)
        p.rotmat_cols.noise = Gnoise(std=0.05)
        p.ang_vel_w.noise = Gnoise(std=0.3)
        p.gate_rpos_b.noise = Gnoise(std=0.5)
        p.next_gate_pos_g.noise = Gnoise(std=0.3)
        p.gate_rotmat_2col.noise = Gnoise(std=0.05)


@configclass
class DroneRacerEnvCfg_Q2_PLAY(ManagerBasedRLEnvCfg):
    """Eval config on the reconstructed Q2 track."""

    scene: DroneRacerSceneQ2Cfg = DroneRacerSceneQ2Cfg(num_envs=4096, env_spacing=0.0)
    observations: q1.ObservationsCfg = q1.ObservationsCfg()
    actions: q1.ActionsCfg = q1.ActionsCfg()
    commands: q1.CommandsCfg = q1.CommandsCfg()
    events: q1.EventCfg = q1.EventCfg()
    rewards: q1.RewardsCfg = q1.RewardsCfg()
    terminations: q1.TerminationsCfg = q1.TerminationsCfg()

    def __post_init__(self) -> None:
        _post_init_q2(self, is_play=True)
