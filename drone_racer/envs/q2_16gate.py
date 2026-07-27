# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""AI Grand Prix Qualifier 2 — 17-gate reconstructed track, 106B MDP.

The track geometry is the cakeflight pose-graph map of the r003 recorded
session (``tracks/q2_16gate.yaml``; gates "1"–"17" ↔ race indices 0–16,
pose-graph RMS 1.62 m; spawn, gate order and gate-1 bearing live-validated by
the replay pilot). This is the *state-teacher* configuration: same CTBR
actions, 27-dim observations, rewards and DR as the Q1 106B line, so a policy
trained here overfits the reconstructed Q2 layout with privileged state. The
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

from isaaclab.managers import RewardTermCfg as RewTerm

from .. import mdp
from ..tracks import build_scene_cfg
from . import qualifier1_106b as q1
from drone_racer.assets.seven_in_drone import SEVEN_IN_DRONE  # isort:skip

_TRACK, _ROBOT_POS, _META = build_scene_cfg("q2_16gate.yaml")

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
    geometrically. RSI spawns each episode ON the r003 demonstration rail
    (q2pilot rail: SLAM backbone + gate-credit anchors) at a random course
    time with matched velocity/heading, so every segment trains with uniform
    density while the states remain the coherent racing line (unlike the
    hover-behind-a-random-gate curriculum that collapsed to progress-farming
    on Q1). ~15% of resets keep the fixed pad start for race-start coverage.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        import os

        self.commands.target.rail_json = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "tracks",
            "r003_rail.json",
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
        weight=4.0 * _PER_STEP,
        params={"command_name": "target", "clamp": 1.0},
    )
    # FLAT +50 through the opening, -50 across the plane but outside it
    # (mdp.gate_passed returns +1/-1/0). team1: reward_gate_passage 50 /
    # punishment_around_gate 30.
    gate = RewTerm(
        func=mdp.gate_passed,
        weight=50.0 * _PER_STEP,
        params={"command_name": "target"},
    )
    # team1: reward_uprightness_scale 0.007
    upright = RewTerm(func=mdp.upright, weight=0.007 * _PER_STEP)
    # team1: punishment_living 0.05 per step
    living = RewTerm(func=mdp.is_alive, weight=-0.05 * _PER_STEP)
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
        weight=-40.0 * _PER_STEP,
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
