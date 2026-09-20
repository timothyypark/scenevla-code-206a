# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Q2 course with the REAL gate detector in the observation loop.

Every other Q2 task feeds the policy gate corners projected analytically from
the simulator's true gate poses, with a measured noise model on top. This one
renders the FPV camera and runs the deployed YOLO26 detector on it, so the
target-gate channel of the observation is genuine perception. It exists to
fine-tune an already-flying policy against what the detector actually does —
the correlated close-range dropout a noise model cannot reproduce — and to score
a policy behind the real detector (the number ``fly.py`` measured at 3.9%).

The plant here is the incumbent's own (the plant-morph ``INCUMBENT``), not the
competition plant, so this isolates adapting to the detector from the separate
competition-plant transfer gap: the policy already flies this plant on clean
corners, and the only thing that changes is where the corners come from.
"""

from __future__ import annotations

from drone_racer.randomization import scene as scene_randomization
import math

import os
from dataclasses import asdict

import isaaclab.sim as sim_utils
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from .. import mdp
from ..assets.cameras import AIGP_CAMERA
from . import q2_16gate as q2
from . import qualifier1_106b as q1

# The deployed AI-GP gate keypoint model (ultralytics/640 backend).
MODEL_PATH = os.environ.get("AIGP_YOLO_MODEL", "/home/richik.pal/Desktop/Richik/aigp-q2-grantdev/models/yolo26n-pose-gate.pt")  # override: a fine-tuned detector
# The AI-GP-skinned gate USD the detector was trained to recognise.
SKINNED_GATE = "aigp_gate.usda"
# The official AI-GP competition gate (VADR-TS-004 sec. 3.5; benjfinc, isaac_drone_racer_private
# a96d34e, 2026-09-09): 2700 mm outer, 1500 mm opening, 600 mm band, livery atlas. The gate the
# race is flown through, as opposed to the lap-mined skin the detector was tuned on.
OFFICIAL_GATE = "aigp_physical_qualifier_gate_ben.usda"
# Envs must be spaced (the course is ~200 m) or each FPV camera sees every env's
# geometry piled up; headless training overlaps them at spacing 0.
LIVE_ENV_SPACING = 300.0
LIVE_NUM_ENVS = 48


def _apply_incumbent_plant(cfg) -> None:
    """The plant the Fast8/course lineage was trained on (plant-morph INCUMBENT)."""
    a = cfg.actions.control_action
    a.max_body_rates = (3.0, 3.0, 3.0)
    a.rate_poles = (122.0, 119.6, 42.9)
    a.rate_acc_caps = (165.3, 114.6, 87.4)
    a.thrust_curve = (7.435, 1.537, -0.024)
    a.thrust_to_weight_max = 8.0
    a.action_latency_steps = (0, 0, 0, 0)
    a.action_squash_blend = 0.0


def _apply_85c5605_plant(cfg) -> None:
    """The exact plant model_3645 converged on (commit 85c5605).

    Current base minus the 4 competition-transfer tweaks (commit 8f68483)
    that Grant reported FAILED to converge. The airspeed-thrust blend being
    ENABLED (wmax 0.8, the default) is the piece a latency+drag-only revert
    misses -- model_3645 was trained with it on.
    """
    a = cfg.actions.control_action
    a.action_latency_steps = (1, 1, 2, 1)
    a.drag_coef = 0.0493
    a.airspeed_thrust_wmax = 0.8
    a.dr_airspeed_thrust_tw = (0.95, 1.15)


def _apply_competition_plant(cfg) -> None:
    """Grant's competition-sim calibration (commit 8f68483; post_init_q2's defaults):
    collective latency 2 steps, drag 0.0312, airspeed-thrust blend OFF. The plant
    the race is run on -- and the plant the 85c5605 policies die on at gate 4."""
    a = cfg.actions.control_action
    a.action_latency_steps = (1, 1, 2, 2)
    a.drag_coef = 0.03116865773937913
    a.airspeed_thrust_wmax = 0.0
    a.dr_airspeed_thrust_tw = None


def _attach_live_perception(cfg, blend_warmup_steps: int = 0, ego_noise_m=0.0, ego_noise_tau_s=1.0,
                            ego_model="kf", vio_vel_sigma_mps=0.0, gate_usd=SKINNED_GATE) -> None:
    """Skin the gates, add the FPV camera, and swap the target-gate obs term.

    ``blend_warmup_steps`` > 0 anneals the detector in over training (clean map
    corners -> full detector); 0 runs the detector fully live (for evaluation).
    """
    # 1. AI-GP-skinned gate (the lean headless gate the detector does not fire on).
    for _name, obj in cfg.scene.track.rigid_objects.items():
        obj.spawn.usd_path = obj.spawn.usd_path.rsplit("/", 1)[0] + "/" + gate_usd

    # 2. The FPV camera the detector reads. Intrinsics == AIGP_CAMERA == the
    #    analytic virtual camera, so rendered and projected corners agree.
    cfg.scene.fpv = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/body/fpv",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.1, 0.0, 0.03), rot=_fpv_mount_rot(AIGP_CAMERA.tilt_deg), convention="world"
        ),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, horizontal_aperture=12.0 * AIGP_CAMERA.width / AIGP_CAMERA.fx),
        width=640, height=360,
    )

    # 3. Space the envs and kill debug overlays that pollute the render.
    cfg.scene.env_spacing = LIVE_ENV_SPACING
    if hasattr(cfg.commands, "target"):
        cfg.commands.target.debug_vis = False
    if hasattr(cfg.scene, "collision_sensor"):
        cfg.scene.collision_sensor.debug_vis = False

    # 4. Target gate = live detector; look-ahead gate stays analytic (never
    #    detected at deploy). Same camera params the analytic term uses.
    cam = {k: getattr(AIGP_CAMERA, k) for k in ("fx", "fy", "cx", "cy", "width", "height", "tilt_deg")}
    cfg.observations.policy.gate_uv = ObsTerm(
        func=mdp.gate_corners_live,
        params={
            "command_name": "target", "coordinate_limit": 1.0, "angular_fallback_blend": 0.0,
            "gate_attr": "target_gate_inner_corners_w",
            "camera_name": "fpv",
            "model_path": MODEL_PATH,
            # Explicit so a hydra override can tune them; hold_steps=0 forces the
            # clean map fallback (isolates the plant from the detector).
            "conf": 0.25,
            "keypoint_conf": 0.15,
            "hold_steps": 2,
            "associate": True,
            "assoc_tol": 0.15, "assoc_mode": "deploy", "assoc_ratio": 0.35, "assoc_ratio_per_s": 0.0, "assoc_ratio_max": 1.0, "detector_rate_hz": 30.0, "hold_s": 0.1,
            "detector_blend_warmup_steps": blend_warmup_steps,
            # Idea 3: the map fallback (and the association projections) placed
            # through a drifting ego estimate, as at deploy (OpenVINS+KF ~0.45 m RMSE).
            "ego_noise_m": ego_noise_m,
            "ego_noise_tau_s": ego_noise_tau_s,
            "ego_noise_key": "ego",
            # "kf": VIO+KF fix-and-drift (velocity-error random walk between
            # fixes, snapped on every associated detection); 0 m/s = exact ego.
            "ego_model": ego_model,
            "vio_vel_sigma_mps": vio_vel_sigma_mps,
            "vio_sigma_warmup_steps": 0,
            "vio_vel_tau_s": 1.5,
            "vio_vel_bound_mps": 0.9,
            "fix_residual_frac": 0.3,
            "fix_residual_m": 0.1,
            **cam,
        },
    )
    # The look-ahead gate is placed through the SAME ego estimate.
    nxt = cfg.observations.policy.next_gate_uv.params
    # (kf: any positive value makes the term consume the error the live term
    # publishes under the shared key; the magnitude is then irrelevant)
    nxt["ego_noise_m"] = 1.0 if ego_model == "kf" else ego_noise_m
    nxt["ego_noise_tau_s"] = ego_noise_tau_s
    nxt["ego_noise_key"] = "ego"


@configclass
class DroneRacerEnvCfg_Q2Live(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Live-perception fine-tune env, built on the PLAY cfg (the race as raced).

    Deliberately NOT on the Q2 training cfg: its lineup start (level, near rest,
    1.5 m before a random gate) is a state model_3645 never learned -- every
    fine-tune that began there started from ~0-gate rollouts (diag V1-V5,
    docs/live_perception_experiments.md E21). The Play cfg's deterministic pad
    start is where the policy scores 100%, so iteration 0 reproduces the
    competent policy; mid-course coverage comes from the replay buffer,
    self-seeded with states this policy survives (replay_buffer_frac override).
    Sensor noise (IMU corruption, detector) stays on; dynamics DR stays off.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        # Fixed plant isolates the perception change. Keep the IMU/velocity
        # corruption the base policy trained under; only the gate source changes.
        q1._disable_dynamics_dr(self)
        self.observations.policy.enable_corruption = True
        _apply_85c5605_plant(self)
        # Anneal the detector in over ~the first ~200 iterations (6144 steps each).
        _attach_live_perception(self, blend_warmup_steps=100_000)
        # Reward keeping the gate in frame (gate_in_camera in [0,1]); the
        # detector goes blind nose-down, so this is the team's sim-to-real fix.
        self.rewards.gate_in_view = RewTerm(
            func=mdp.gate_in_camera, weight=0.2 * q2.PER_STEP,
            params={"command_name": "target"},
        )
        self.scene.num_envs = LIVE_NUM_ENVS


@configclass
class DroneRacerEnvCfg_Q2Live_PLAY(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Pad-start evaluation behind the real detector."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_85c5605_plant(self)
        _attach_live_perception(self)
        self.scene.num_envs = LIVE_NUM_ENVS


# ---------------------------------------------------------------------------
# False gates (Richik's experiment): extra detector-visible gates between the
# real ones, denser on the sharp turns, faded out over training.
# ---------------------------------------------------------------------------
from .false_gates import attach_false_gates  # noqa: E402

# Legs whose entry turn exceeds 40 deg or that descend steeply into the gate
# (leg table from q2_17gate_official.yaml: 3->4 +60, 7->8 -44, 10->11 +62,
# 11->12 -12 deg grade into the gate-12 loss, 14->15 -78, 16->17 +40).
SHARP_LEGS = ((3, 4), (7, 8), (10, 11), (11, 12), (14, 15), (16, 17))
GENTLE_LEGS = tuple(
    (a, a + 1) for a in range(1, 17) if (a, a + 1) not in SHARP_LEGS
)


def _attach_false_gates_matrix(
    cfg, active_until_step: int = 40_000, fade_end_step: int = 100_000, mode: str = "collection"
) -> None:
    """One false gate mid-leg everywhere, two (1/3, 2/3) on the sharp legs.

    Active for the first ``active_until_step`` policy steps, then the fraction
    of episodes that carry them fades linearly to zero by ``fade_end_step`` so
    the last stretch of the fine-tune (and every evaluation) is aid-free. The
    false gates live in their own scene collections (never scored, no
    colliders); the PLAY cfgs never attach them.
    """
    attach_false_gates(
        cfg, legs=GENTLE_LEGS, per_leg=1, usd=SKINNED_GATE, mode=mode,
        scene_name="false_gates_gentle", event_name="place_false_gates_gentle",
        active_until_step=active_until_step, fade_end_step=fade_end_step,
        independent_per_gate=True,
    )
    attach_false_gates(
        cfg, legs=SHARP_LEGS, per_leg=2, usd=SKINNED_GATE, mode=mode,
        scene_name="false_gates_sharp", event_name="place_false_gates_sharp",
        active_until_step=active_until_step, fade_end_step=fade_end_step,
        independent_per_gate=True,
    )


@configclass
class DroneRacerEnvCfg_Q2LiveFG(DroneRacerEnvCfg_Q2Live):
    """Live-perception training cfg + annealed false gates (arms C / D)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _attach_false_gates_matrix(self)


@configclass
class DroneRacerEnvCfg_Q2_85c(q2.DroneRacerEnvCfg_Q2):
    """The plain Q2 training env on the exact 85c5605 plant (no camera, no live
    term): the environment model_3645 converged in, for diagnosing what the
    live-perception training cfg adds. Analytic corners as in Q2-v12."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_85c5605_plant(self)


@configclass
class DroneRacerEnvCfg_Q2_85c_PLAY(q2.DroneRacerEnvCfg_Q2_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_85c5605_plant(self)


# ---------------------------------------------------------------------------
# Arm E: the "last fix" memory channel (Richik's Idea 1, deploy-realisable).
# ---------------------------------------------------------------------------
def _attach_last_fix(cfg, max_age_s: float = 3.0) -> None:
    """Append mdp.last_fix_corners (13-D) to the policy observation, LAST.

    Observation groups concatenate terms in attribute-insertion order, so a
    term added here lands after ``next_gate_uv`` -- the layout
    ``scripts/expand_input.py --n-new 13 --policy-dim 33`` widens the
    foundation for (zero columns: the widened policy is bit-identical to the
    source until it learns to use the channel).
    """
    cfg.observations.policy.last_fix = ObsTerm(
        func=mdp.last_fix_corners, params={"command_name": "target", "max_age_s": max_age_s}
    )


@configclass
class DroneRacerEnvCfg_Q2LiveFix(DroneRacerEnvCfg_Q2Live):
    """Live-perception fine-tune env + the last-fix channel (46-D policy obs)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _attach_last_fix(self)


@configclass
class DroneRacerEnvCfg_Q2LiveFix_PLAY(DroneRacerEnvCfg_Q2Live_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _attach_last_fix(self)


@configclass
class DroneRacerEnvCfg_Q2LiveComp_PLAY(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Live perception on the COMPETITION plant (post_init_q2's defaults: latency
    (1,1,2,2), drag 0.0312, airspeed-thrust blend off -- Grant's competition-sim
    calibration, commit 8f68483), i.e. the 85c5605 revert NOT applied. Scores
    how the live-perception policies transfer to the plant the race is run on."""

    def __post_init__(self) -> None:
        super().__post_init__()
        q1._disable_dynamics_dr(self)
        _attach_live_perception(self)
        self.scene.num_envs = LIVE_NUM_ENVS


@configclass
class DroneRacerEnvCfg_Q2LiveComp(DroneRacerEnvCfg_Q2Live):
    """Live-perception fine-tune env on the COMPETITION plant (plant transfer, E33+)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_competition_plant(self)


@configclass
class DroneRacerEnvCfg_Q2LiveOfficial_PLAY(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Live perception on the OFFICIAL competition gate asset (85c5605 plant): does the
    deployed detector fire on the real livery, and does the lap still complete?"""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_85c5605_plant(self)
        _attach_live_perception(self, gate_usd=OFFICIAL_GATE)
        self.scene.num_envs = LIVE_NUM_ENVS


# ---------------------------------------------------------------------------
# Arm F: memory of the FUTURE gates perception has seen (Richik, 2026-09-10).
# ---------------------------------------------------------------------------
def _attach_future_seen(cfg, n_future: int = 2, max_age_s: float = 3.0) -> None:
    """Append mdp.future_gates_seen (n_future x 13 dims) to the policy observation, LAST."""
    cfg.observations.policy.future_seen = ObsTerm(
        func=mdp.future_gates_seen,
        params={"command_name": "target", "n_future": n_future, "max_age_s": max_age_s},
    )


@configclass
class DroneRacerEnvCfg_Q2LiveFuture(DroneRacerEnvCfg_Q2Live):
    """Live-perception fine-tune env + last sightings of the next two gates (59-D policy obs)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _attach_future_seen(self)


@configclass
class DroneRacerEnvCfg_Q2LiveFuture_PLAY(DroneRacerEnvCfg_Q2Live_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _attach_future_seen(self)


VISUAL_DR_TEXTURES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "textures", "visual_dr")


def _attach_visual_dr(cfg) -> None:
    """Glare, textured backgrounds, glossy gates and exposure swings on the rendered FPV frames.

    A distant sun is added (off to low and blinding), the dome's brightness and tint vary, every environment's
    course is ringed by textured walls and floor, gate materials change gloss and emission, and RTX exposure /
    lens flares vary. Frames only: dynamics and observations are untouched. See mdp/visual_dr.py.
    """
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.managers import EventTermCfg as EventTerm

    cfg.scene.sun = AssetBaseCfg(
        prim_path="/World/Sun",
        spawn=sim_utils.DistantLightCfg(intensity=2500.0, angle=0.8, color=(1.0, 0.97, 0.9)),
    )
    tex = {"texture_dir": VISUAL_DR_TEXTURES}
    cfg.events.vis_backdrops_setup = EventTerm(func=scene_randomization.setup_visual_backdrops, mode="startup", params=tex)
    cfg.events.vis_backdrops = EventTerm(func=scene_randomization.randomize_backdrops, mode="interval", interval_range_s=(3.0, 6.0),
                                         is_global_time=True, params=tex)
    cfg.events.vis_lighting = EventTerm(func=scene_randomization.randomize_lighting, mode="interval", interval_range_s=(2.0, 4.0),
                                        is_global_time=True, params=tex)
    cfg.events.vis_gate_gloss = EventTerm(func=scene_randomization.randomize_gate_gloss, mode="interval", interval_range_s=(3.0, 6.0),
                                          is_global_time=True, params={})
    cfg.events.vis_exposure = EventTerm(func=scene_randomization.randomize_camera_exposure, mode="interval", interval_range_s=(2.0, 5.0),
                                        is_global_time=True, params={})


@configclass
class DroneRacerEnvCfg_Q2LiveCompOfficial_PLAY(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Live perception on the COMPETITION plant with the OFFICIAL gate livery (the race as raced)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        q1._disable_dynamics_dr(self)
        _attach_live_perception(self, gate_usd=OFFICIAL_GATE)
        self.scene.num_envs = LIVE_NUM_ENVS


# ---------------------------------------------------------------------------
# GatePoseNet-MG as the target-gate channel (team perception net, 2026-09-11)
# ---------------------------------------------------------------------------
def _attach_gpn_perception(cfg, gate_usd=SKINNED_GATE) -> None:
    """The live env (skin, FPV camera, spacing), but ``gate_uv`` from GatePoseNet-MG."""
    _attach_live_perception(cfg, gate_usd=gate_usd)
    cam = {k: getattr(AIGP_CAMERA, k) for k in ("fx", "fy", "cx", "cy", "width", "height", "tilt_deg")}
    cfg.observations.policy.gate_uv = ObsTerm(
        func=mdp.gate_corners_gpn,
        params={"command_name": "target", "gate_attr": "target_gate_inner_corners_w",
                "camera_name": "fpv", "vio_vel_sigma_mps": 0.0, **cam},
    )
    # the look-ahead gate stays map-projected; with the GPN channel publishing the KF
    # error (only when vio_vel_sigma_mps > 0) it drifts like the flown estimate
    nxt = cfg.observations.policy.next_gate_uv.params
    nxt["ego_noise_m"] = 0.0


@configclass
class DroneRacerEnvCfg_Q2LiveCompGPN_PLAY(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Competition plant, OFFICIAL livery, target corners from GatePoseNet-MG."""

    def __post_init__(self) -> None:
        super().__post_init__()
        q1._disable_dynamics_dr(self)
        _attach_gpn_perception(self, gate_usd=OFFICIAL_GATE)
        self.scene.num_envs = LIVE_NUM_ENVS


@configclass
class DroneRacerEnvCfg_Q2LiveCompGPN(DroneRacerEnvCfg_Q2Live):
    """Fine-tune env: competition plant, official livery, GatePoseNet-MG target channel."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_competition_plant(self)
        _attach_gpn_perception(self, gate_usd=OFFICIAL_GATE)


@configclass
class DroneRacerEnvCfg_Q2LiveCompOfficialVisDR_PLAY(DroneRacerEnvCfg_Q2LiveCompOfficial_PLAY):
    """H7's race setting (competition plant, official livery, live detector) under visual randomisation."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _attach_visual_dr(self)


def _fpv_mount_rot(tilt_deg: float) -> tuple[float, float, float, float]:
    """FPV camera mount quaternion (w, x, y, z), world convention: pitched up by ``tilt_deg`` about the body y axis."""
    if tilt_deg == 20.0:
        return (0.9848, 0.0, -0.1736, 0.0)
    half = math.radians(tilt_deg) / 2.0
    return (math.cos(half), 0.0, -math.sin(half), 0.0)
