# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""AI Grand Prix Qualifier 1 track — 106B-ported training configuration.

This variant reproduces, inside this repo's manager-based IsaacLab stack, the
environment that trained the successful 106B/Q1 PPO policy
(``106B-Final-Project`` branch ``aigrand``, ``cfg/task/DroneRaceQ1.yaml``):

* **Actions** — collective thrust + body rates through an inner rate loop
  with the Iris-matched closed-loop poles (:class:`mdp.RateControlAction`).
* **Observations** — the exact 27-dim layout of the Q1 policy:
  ``[lin_vel_w | rotmat col-major | ang_vel_w | gate_rpos_b |
  next_gate_pos_g | gate_rotmat_2col_w]`` with training-only Gaussian noise
  emulating MAVLink-reconstructed telemetry.
* **Rewards** — clamped potential progress, gate-index-scaled passage bonus,
  speed-gated alignment, upright / spin / effort shaping, backtrack, crash
  and stall penalties. 106B per-step scales are divided by ``step_dt``
  (0.01 s) because IsaacLab's reward manager integrates ``weight * value * dt``.
* **Domain randomization** — the "effective DR" set: drag, thrust authority,
  inertia, rotor lag, airspeed-thrust, rate-gain scale, action latency
  (resampled every episode), plus randomized starts and spawn velocity jitter.
* **Terminations** — contact collision, 50 m flyaway, 4 s no-progress stall
  early-stop, 40 s timeout.
"""

from drone_racer.randomization import events as randomization
import math

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import GaussianNoiseCfg as Gnoise

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCollectionCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg

from .. import mdp
from ..tracks.track_generator import build_scene_cfg
from drone_racer.assets.seven_in_drone import SEVEN_IN_DRONE  # isort:skip

_TRACK, _ROBOT_POS, _META = build_scene_cfg("qualifier1_6gate.yaml")


@configclass
class DroneRacerSceneCfg(InteractiveSceneCfg):
    """Scene for the AI Grand Prix Qualifier 1 6-gate descent."""

    ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
    track: RigidObjectCollectionCfg = _TRACK
    robot: ArticulationCfg = SEVEN_IN_DRONE.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=SEVEN_IN_DRONE.init_state.replace(pos=_ROBOT_POS),
    )
    collision_sensor: ContactSensorCfg = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", debug_vis=True)
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )

# 106B rewards are tuned per 100 Hz control step; IsaacLab's reward manager
# multiplies each term by step_dt, so the original scales are divided out here.
_STEP_DT = 0.01
_PER_STEP = 1.0 / _STEP_DT


@configclass
class ActionsCfg:
    """CTBR actions matching the Q1 policy's training plant."""

    control_action: mdp.RateControlActionCfg = mdp.RateControlActionCfg()


@configclass
class ObservationsCfg:
    """27-dim policy observation in the exact 106B/Q1 layout."""

    @configclass
    class PolicyCfg(ObsGroup):
        # Order defines the concatenated layout — do not reorder.
        lin_vel_w = ObsTerm(func=mdp.root_lin_vel_w, noise=Gnoise(std=0.05))
        rotmat_cols = ObsTerm(func=mdp.root_rotmat_cols_w)
        ang_vel_w = ObsTerm(func=mdp.root_ang_vel_w, noise=Gnoise(std=0.05))
        gate_rpos_b = ObsTerm(
            func=mdp.target_pos_b, params={"command_name": "target"}, noise=Gnoise(std=0.02)
        )
        next_gate_pos_g = ObsTerm(func=mdp.next_gate_pos_g, params={"command_name": "target"})
        gate_rotmat_2col = ObsTerm(
            func=mdp.target_gate_rotmat_2col_w, params={"command_name": "target"}
        )

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class CommandsCfg:
    """Gate targeting with 106B-matched spawn randomization."""

    target = mdp.GateTargetingCommandCfg(
        asset_name="robot",
        track_name="track",
        randomise_start=None,
        record_fpv=False,
        loop_track=False,
        resampling_time_range=(1e9, 1e9),
        debug_vis=True,
        # 106B init spreads: pos ±0.5 m (+2.5/−1.8 m extra z handled by the
        # pose z range), rpy ±0.25π roll/pitch and ±0.3 rad yaw, plus residual
        # motion covering the deployment handover envelope.
        reset_pose_range={
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
            "z": (-1.8, 2.5),
            "roll": (-0.25, 0.25),
            "pitch": (-0.25, 0.25),
            "yaw": (-0.3, 0.3),
        },
        reset_velocity_range={
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
            "z": (-0.5, 0.5),
            "roll": (-0.2, 0.2),
            "pitch": (-0.2, 0.2),
            "yaw": (-0.2, 0.2),
        },
    )


@configclass
class EventCfg:
    """Systematic domain randomization for the Q1 policy.

    Two complementary layers, both nulled in play by ``_post_init_106b``:

    * **Layer A — CTBR plant DR** (``randomize_dynamics``): the force-model
      parameters of the inner rate loop — drag, thrust authority, inertia,
      rotor lag, airspeed-thrust, rate-loop gain, action latency — resampled
      every episode from the ``dr_*`` ranges on :class:`mdp.RateControlActionCfg`.
    * **Layer B — rigid-body physical DR** (``randomize_mass`` / ``_com`` /
      ``wind_push``): the *body* parameters the 106B/omni_drones ``DroneRace``
      run left at nominal (its ``setup_randomization`` machinery existed but
      was unused). Ported here as standard IsaacLab randomizers so the policy
      is robust to the true mass/CoM/disturbance spread of the physical
      seven-inch airframe. Mass/CoM are drawn once per env at startup (4096
      envs → dense coverage of the range); wind is a recurring gust.
    """

    # --- Plant correction (ALWAYS on, incl. play): force the spawned physics
    # body to the controller-assumed 1.524 kg / (0.0192,0.0192,0.0385) plant.
    # The 7" USD otherwise spawns the un-rescaled 0.5 kg 5" body (~0.83 kg
    # all-up, ~5x-low inertia) and the drone learns to hover. Runs first so
    # mass-scale DR takes the corrected mass as its baseline.
    set_body_physics = EventTerm(
        func=randomization.set_drone_body_physics,
        mode="startup",
        params={"spec_name": "seven_in"},
    )

    # --- Per-env plant randomization across the 5"/7"/9" family ("warp
    # override" DR). Fixed at the seven-inch scale by default (effectively a
    # no-op re-assert of the baseline); the procedural curriculum widens
    # scale_range over stages ("freeze then randomize"). Nulled in play/no-DR.
    randomize_body = EventTerm(
        func=randomization.randomize_drone_body_physics,
        mode="reset",
        params={"scale_range": (1.45, 1.45)},
    )

    # --- Layer A: CTBR plant DR (resampled per episode) ---------------------
    randomize_dynamics = EventTerm(
        func=randomization.randomize_ctbr_dynamics,
        mode="reset",
        params={"action_name": "control_action"},
    )

    # --- Layer B: rigid-body physical DR (ported from omni_drones) ----------
    # Airframe mass spread (build tolerance + battery variation), ±15 %.
    randomize_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "mass_distribution_params": (0.85, 1.15),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )
    # Center-of-mass offset (payload / battery placement), ±2 cm per axis.
    randomize_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "com_range": {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "z": (-0.02, 0.02)},
        },
    )
    # Aerodynamic disturbance (wind gusts / prop wash) as recurring body
    # wrenches; interval so each env sees fresh gusts through an episode.
    wind_push = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="interval",
        interval_range_s=(0.4, 1.2),
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "force_range": (-0.15, 0.15),
            "torque_range": (-0.02, 0.02),
        },
    )

    # Filled in for training by _post_init_106b (106B-matched spawn jitter
    # around the fixed Q1 start pad); None in play.
    reset_base: EventTerm | None = None


@configclass
class RewardsCfg:
    """106B Q1 reward shaping — verbatim winning-run scales / step_dt.

    Source of truth (deep audit 2026-07-21, docs/repo_audit_2026-07-21.md):
    aigp-isaacsim-training-code-q1 branch ``origin/aigrand`` @ 0c92ef6,
    cfg/task/DroneRaceQ1.yaml + drone_race.py:1931-1939/1999-2006. Every
    previously suspected divergence resolved in favor of the values below —
    the 0.02 upright / plain-cos 0.1 alignment / 1.5 crash trio is main-branch
    LEGACY that the winning run had already replaced. Do not "restore" it.
    """

    # 2.0 x clamp(prev_dist - dist, ±1); prev_dist re-anchors to the new gate
    # on passage so no pass-spike leaks in (aigrand:drone_race.py:1802-1803).
    progress = RewTerm(
        func=mdp.progress_clamped,
        weight=2.0 * _PER_STEP,
        params={"command_name": "target", "clamp": 1.0},
    )
    # 15 x 1-indexed gates-passed count; final gate of the 6-gate track pays
    # +90 (aigrand:drone_race.py:1820-1827, yaml reward_gate_passage: 15.0).
    gate_passed = RewTerm(
        func=mdp.gate_passed_scaled,
        weight=15.0 * _PER_STEP,
        params={"command_name": "target"},
    )
    # Miss penalty DISABLED (weight 0, kept for logging): the 106B winning
    # recipe treated misses as diagnostics only — never reward, never terminal
    # (aigrand:drone_race.py:1985-1997, yaml "Misses are diagnostics"). With a
    # -10 penalty, flying near gates under exploration noise (std~0.44) is
    # expected-negative (miss -10 / crash risk) vs safe cruising, so PPO pushes
    # the policy AWAY from gates — measured as monotonic gate_passed decay in
    # both fine-tune runs (0.151->0.034 by 25k) while everything else degraded
    # in lockstep.
    gate_missed = RewTerm(
        func=mdp.gate_missed_penalty,
        weight=0.0,
        params={"command_name": "target"},
    )
    # 0.01 x (up_z + 1) per DroneRaceQ1.yaml reward_upright_scale: 0.01
    # (0.02 is main-branch legacy; audit §1 "upright").
    upright = RewTerm(func=mdp.upright, weight=0.01 * _PER_STEP)
    # -0.005 x clamp_max(sum(w^2), 20), scale hardcoded in the 106B env
    # (aigrand:drone_race.py:1835-1836).
    spin = RewTerm(func=mdp.ang_vel_l2_clamped, weight=-0.005 * _PER_STEP, params={"clamp": 20.0})
    # -0.005 x mean(action^2) (aigrand:drone_race.py:1839, yaml
    # reward_effort_scale: 0.005).
    effort = RewTerm(func=mdp.action_effort_l2, weight=-0.005 * _PER_STEP)
    # The winning run's alignment IS the speed-gated variant at 0.05, ramping
    # 0->full at 2 m/s closing speed — zero in hover (aigrand:drone_race.py:
    # 1854-1865, yaml reward_alignment_scale: 0.05 / alignment_speed_gate: 2.0).
    # Plain cos at 0.1 (mdp.alignment_cos) is main-branch legacy, kept in
    # rewards.py only as an ablation alternative.
    alignment = RewTerm(
        func=mdp.alignment_speed_gated,
        weight=0.05 * _PER_STEP,
        params={"command_name": "target", "speed_gate": 2.0},
    )
    # -0.5 per step loitering behind the previously passed gate (x < -0.05 in
    # its frame, inside the 0.75 m opening column), after >=1 pass
    # (aigrand:drone_race.py:1872-1895, yaml reward_backtrack_penalty: 0.5).
    backtrack = RewTerm(
        func=mdp.backtrack_penalty,
        weight=-0.5 * _PER_STEP,
        params={"command_name": "target", "behind_eps": 0.05},
    )
    # -2.0 once on collision OR >50 m flyaway per yaml reward_crash_penalty:
    # 2.0 — deliberately raised from the legacy 1.5 for the low-authority
    # airspeed-thrust plant ("~one gate bonus of risk-shaping"). Height bounds
    # were diagnostics only, not crashes (aigrand:drone_race.py:1950-1956).
    crash = RewTerm(
        func=mdp.is_terminated_term,
        weight=-2.0 * _PER_STEP,
        params={"term_keys": ["collision", "flyaway"]},
    )
    # -80.0 once on the 400-step/0.05 m no-progress early stop
    # (aigrand:drone_race.py:2003-2006, yaml reward_stall_penalty: 80.0).
    stall = RewTerm(
        func=mdp.is_terminated_term,
        weight=-80.0 * _PER_STEP,
        params={"term_keys": ["stalled"]},
    )


@configclass
class TerminationsCfg:
    """106B terminal conditions: contact, flyaway, stall early-stop, timeout."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    flyaway = DoneTerm(func=mdp.flyaway, params={"command_name": "target", "distance": 50.0})
    collision = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("collision_sensor"), "threshold": 0.01},
    )
    stalled = DoneTerm(
        func=mdp.stalled,
        params={"command_name": "target", "no_progress_steps": 400, "progress_eps": 0.05},
    )
    track_complete = DoneTerm(func=mdp.track_complete, params={"command_name": "target"})


def fixed_start_finetune(cfg: ManagerBasedRLEnvCfg) -> None:
    """Late-stage fine-tune preset: fixed 23 m pad start with 106B jitter.

    Mirrors the 106B lineage's endgame ("turn off curriculum"): call AFTER
    __post_init__ (e.g. via Hydra) once a curriculum-trained checkpoint
    exists. From scratch this setting does not learn (v2 run 2026-07-09:
    210M env steps, zero gates).
    """
    cfg.commands.target.randomise_start = None
    cfg.events.reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-1.8, 2.5),
                "roll": (-0.25, 0.25),
                "pitch": (-0.25, 0.25),
                "yaw": (-0.3, 0.3),
            },
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-0.2, 0.2),
                "pitch": (-0.2, 0.2),
                "yaw": (-0.2, 0.2),
            },
        },
    )


def _disable_dynamics_dr(cfg: ManagerBasedRLEnvCfg) -> None:
    """Null every domain-randomization source: clean plant + clean observations.

    Turns off both DR layers (CTBR plant DR + rigid-body mass/CoM/wind) and the
    observation corruption that emulates MAVLink telemetry noise, leaving a
    deterministic environment. Used by the eval/play config and by the phase-1
    ``noDR`` training variant that verifies the port learns before DR is added.
    """
    cfg.observations.policy.enable_corruption = False
    cfg.events.randomize_dynamics = None
    cfg.events.randomize_body = None
    cfg.events.randomize_mass = None
    cfg.events.randomize_com = None
    cfg.events.wind_push = None
    cfg.actions.control_action.dr_drag_coef_scale = None
    cfg.actions.control_action.dr_t2w_scale = None
    cfg.actions.control_action.dr_inertia_scale = None
    cfg.actions.control_action.dr_tau_up = None
    cfg.actions.control_action.dr_tau_down = None
    cfg.actions.control_action.dr_airspeed_thrust_tw = None
    cfg.actions.control_action.dr_rate_gain_scale = None
    cfg.actions.control_action.dr_action_latency_jitter = None


def _post_init_106b(cfg: ManagerBasedRLEnvCfg, *, is_play: bool, disable_dr: bool = False) -> None:
    # Q1 track heading: all gates face -y (yaw -pi/2). The seven_in USD
    # default orientation is identity (+x), 90 degrees off the racing line —
    # spawn facing down-track like the 106B env did.
    cfg.scene.robot.init_state.rot = (0.7071068, 0.0, 0.0, -0.7071068)

    cfg.decimation = 4
    cfg.sim.dt = 1 / 400  # 100 Hz control, like the 106B env (dt 0.002 x 5 substeps)
    cfg.sim.render_interval = cfg.decimation
    cfg.episode_length_s = 40  # 4000 steps at 100 Hz (DroneRaceQ1 max_episode_length)
    cfg.viewer.eye = (-10.0, -30.0, 35.0)
    cfg.viewer.lookat = (0.0, -80.0, 15.0)

    # Q1 gate geometry (1.5 m flyable opening). Gate centers anchor at prim
    # origin (frame bottom for grand_prix_gate) + 1.36 m — same numeric center
    # the COM anchoring gave for this symmetric asset, now asset-independent.
    #
    # Pass-credit window is the FULL 0.75 inner half-opening, verbatim 106B:
    # the yaml's gate_pass_tolerance_fraction 0.85 never gated credit — it
    # only shaped the gate_deadzone_crossing DIAGNOSTIC (aigrand:
    # drone_race.py:1455-1471, 1790-1795; audit §2.6). Do not shrink to
    # 0.85 x 0.75 = 0.638. Known remaining divergence (commands.py, not here):
    # the port credits on a single-step plane cross with the END-OF-STEP
    # position inside the opening, while 106B used a two-stage detector
    # (interpolated crossing point, +0.5 m exit-margin clearance, -0.05 m
    # cancel, backdoor latch) — see audit §2 items 1-5.
    cfg.commands.target.gate_center_z_offset = 1.36
    cfg.commands.target.gate_size = 1.5
    cfg.commands.target.gate_inner_half_width = 0.75
    cfg.commands.target.gate_inner_half_height = 0.75
    cfg.commands.target.gate_outer_half_width = 1.36
    cfg.commands.target.gate_outer_half_height = 1.36

    if is_play:
        # Deterministic race start (Q1 pad, 23 m behind gate 1), nominal
        # dynamics, clean observations.
        _disable_dynamics_dr(cfg)
        # BUG FIX (2026-07-14 eval diagnostic): with no reset event, episode 2+
        # never restored the drone pose — after the first crash the drone stayed
        # wedged in collision and reset-looped forever (13k collisions/eval).
        # Zero-range reset returns it to the scene init pose (the pad) each episode.
        cfg.events.reset_base = EventTerm(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={"pose_range": {}, "velocity_range": {}},
        )
    else:
        # Random-gate curriculum for from-scratch training. The 106B lineage
        # trained WITH a start curriculum first and only disabled it for
        # late fine-tuning ("turn off curriculum" / "delete curriculum"
        # commits); a fixed 23 m pad start from scratch never passes gate 1
        # (v2 run 2026-07-09: 210M env steps, mean return -61 -> -76, zero
        # gates). Teleport spawns use the fixed gate-relative position and
        # gate-aligned heading with the 106B jitter ranges (CommandsCfg
        # reset_pose_range/reset_velocity_range). For a final fixed-start
        # fine-tune, set randomise_start=None and re-enable this event.
        # 106B WINNING RECIPE (deep-audit 2026-07-13): ALL envs spawn at the
        # fixed pad (23 m behind gate 1, top of the descent) with heavy init
        # jitter, and learn the full descending course as ONE trajectory. The
        # random-gate curriculum used before (randomise_start=True) never
        # teaches the coherent descent line — it trains isolated gate-passes
        # from random mid-course positions, which on a descending track
        # collapses to progress-farming. This fixed-pad start is exactly how
        # q1_policy was trained (drone_race._reset_idx: start_gates=zeros).
        fixed_start_finetune(cfg)
        # Winning recipe used Layer-A CTBR plant DR only. Drop the added
        # Layer-B rigid-body DR (mass/CoM/wind) that the original never used.
        cfg.events.randomize_mass = None
        cfg.events.randomize_com = None
        cfg.events.wind_push = None
        # Phase-1 verification: same task + curriculum, but a deterministic
        # plant with clean observations, so a successful run isolates the
        # ported reward/task from any DR confound. Phase 2 warm-starts from
        # this checkpoint with DR re-enabled (the default DroneRacerEnvCfg).
        if disable_dr:
            _disable_dynamics_dr(cfg)


@configclass
class DroneRacerEnvCfg(ManagerBasedRLEnvCfg):
    """Training configuration: Q1 track, 106B-ported MDP + DR."""

    scene: DroneRacerSceneCfg = DroneRacerSceneCfg(num_envs=4096, env_spacing=0.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        _post_init_106b(self, is_play=False)


@configclass
class DroneRacerEnvCfg_NODR(ManagerBasedRLEnvCfg):
    """Phase-1 verification: Q1 track, 106B-ported MDP, curriculum ON, DR OFF.

    Deterministic plant + clean observations to confirm the ported reward/task
    learns a track-completing policy in isolation. Warm-start the default
    (DR-on) ``DroneRacerEnvCfg`` from this checkpoint for phase 2.
    """

    scene: DroneRacerSceneCfg = DroneRacerSceneCfg(num_envs=4096, env_spacing=0.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        _post_init_106b(self, is_play=False, disable_dr=True)


@configclass
class DroneRacerEnvCfg_PLAY(ManagerBasedRLEnvCfg):
    """Evaluation configuration: nominal dynamics, deterministic Q1 start."""

    scene: DroneRacerSceneCfg = DroneRacerSceneCfg(num_envs=4096, env_spacing=0.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        _post_init_106b(self, is_play=True)
