# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""AI Grand Prix PHYSICAL qualifier course (VADR-TS-004 v00.01).

The 10-gate, 2-lap course digitised from the organisers' drawing
(``tracks/aigp_physical_2lap.yaml``, built by
``tools/build_aigp_physical_track.py`` -- read its header for the one open
assumption, the drawing scale). Gates are the official 2700/1500 mm
competition asset standing on the floor; the drone starts level in the start
box heading at G9; two laps = 22 passes with G0 (the stacked double gate) as
start/finish. Everything else -- observations, rewards, terminations, the
pad-start reset, the live-perception path -- is the Q2 PLAY configuration.

Plant: the 85c5605 plant (where the foundation policy completes) for the
first fine-tunes; a competition-plant variant for transfer work.
"""

from __future__ import annotations

import math
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from drone_racer.randomization.presets import attach_scene_randomization
from maps.track_generator import build_scene_cfg

from .. import mdp
from . import q2_16gate as q2
from . import qualifier1_106b as q1_106b
from .q2_live_perception import (
    LIVE_NUM_ENVS,
    OFFICIAL_GATE,
    _apply_85c5605_plant,
    _apply_competition_plant,
    _attach_live_perception,
)

# Course-scale curriculum (E49): the same course generated at a larger drawing scale has Q2-like
# leg lengths; stages select the file through the environment before the module is imported.
TRACK_YAML = os.environ.get("Q3_TRACK_YAML", "aigp_costa_mesa_2lap_splits.yaml")
TRACK, ROBOT_POS, TRACK_META = build_scene_cfg(TRACK_YAML)


def _virtual_gate_indices(track_yaml: str) -> tuple[int, ...]:
    import yaml

    from maps.track_generator import TRACKS_DIR

    with open(os.path.join(TRACKS_DIR, track_yaml)) as f:
        gates = yaml.safe_load(f)["gates"]
    order = sorted(gates, key=lambda k: int(k))
    return tuple(i for i, k in enumerate(order) if gates[k].get("virtual"))


VIRTUAL_GATES = _virtual_gate_indices(TRACK_YAML)


def _gate_xy(track_yaml: str, gate_id: str) -> tuple[float, float]:
    """Env-local (x, y) of the first gate with this id in the track YAML."""
    import yaml

    from maps.track_generator import TRACKS_DIR

    with open(os.path.join(TRACKS_DIR, track_yaml)) as f:
        gates = yaml.safe_load(f)["gates"]
    for k in sorted(gates, key=lambda q: int(q)):
        if gates[k].get("id") == gate_id:
            return (float(gates[k]["pos"][0]), float(gates[k]["pos"][1]))
    raise KeyError(f"no gate {gate_id} in {track_yaml}")


# Pass window for the shadow gates: wider than a real opening (0.75 m half). They exist to shape
# the reward through the two hard turns, and E55/queue 6 died at the G0 turnaround with the real
# window -- the drone has to thread a 1.5 m square while climbing 1.4 m and turning 180 deg.
SHADOW_HALF = float(os.environ.get("Q3_SHADOW_HALF", "1.25"))
# RSI rail from the minimum-time line (tools/build_physical_rail.py); must match TRACK_YAML.
RAIL_JSON = os.environ.get(
    "Q3_RAIL_JSON",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "maps",
        "aigp_physical_rail.json",
    ),
)


def _start_yaw_deg(track_yaml: str, default: float) -> float:
    """Start heading from the track file (``robot_init_yaw_deg``), else the v7 drawing's value."""
    import yaml

    from maps.track_generator import TRACKS_DIR

    with open(os.path.join(TRACKS_DIR, track_yaml)) as f:
        return float(yaml.safe_load(f).get("robot_init_yaw_deg", default))


START_YAW_DEG = _start_yaw_deg(
    TRACK_YAML, -78.2
)  # v7 drawing: the start box heading points at G9
OPENING_CENTRE_Z = (
    1.35  # official gate: 1.5 m opening centred 1.35 m above the frame bottom
)


def _add_pillars(cfg, track_yaml: str) -> int:
    """Spawn the track file's ``obstacles`` as static collidable cylinders (the contestant map's orange circles).

    They are scene props, not gates: a separate prim per obstacle, so the gate collection the command term indexes
    is untouched. Static (no rigid body), so they cost nothing to simulate and a drone that hits one terminates on
    the usual collision contact.
    """
    import yaml

    from maps.track_generator import TRACKS_DIR

    with open(os.path.join(TRACKS_DIR, track_yaml)) as f:
        obstacles = yaml.safe_load(f).get("obstacles") or []
    for i, o in enumerate(obstacles):
        r = float(o.get("radius", 0.25))
        h = float(o.get("height", 3.0))
        x, y = float(o["pos"][0]), float(o["pos"][1])
        setattr(
            cfg.scene,
            f"pillar_{i}",
            AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Pillar_{i}",
                spawn=sim_utils.CylinderCfg(
                    radius=r,
                    height=h,
                    axis="Z",
                    collision_props=sim_utils.CollisionPropertiesCfg(
                        collision_enabled=True
                    ),
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.95, 0.45, 0.1), roughness=0.7
                    ),
                ),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(x, y, 0.5 * h)),
            ),
        )
    return len(obstacles)


def _apply_physical_track(cfg) -> None:
    """Swap the Q2 course for the physical qualifier course."""
    cfg.scene.track = TRACK
    if getattr(cfg.events, "randomize_gates", None) is not None:
        cfg.events.randomize_gates.params["fixed_indices"] = tuple(VIRTUAL_GATES)
        cfg.events.randomize_gates.params["scale_origin"] = (*ROBOT_POS[:2], 0.0)
    if os.environ.get("AIGP_SPAWN_PILLARS", "0") == "1":
        n = _add_pillars(cfg, TRACK_YAML)
        print(f"[q3] spawned {n} pillars from {TRACK_YAML}", flush=True)
    cfg.scene.robot.init_state.pos = tuple(ROBOT_POS)
    half = 0.5 * math.radians(START_YAW_DEG)
    cfg.scene.robot.init_state.rot = (
        math.cos(half),
        0.0,
        0.0,
        math.sin(half),
    )  # level, heading at G9
    cfg.commands.target.gate_center_z_offset = OPENING_CENTRE_Z
    cfg.episode_length_s = float(TRACK_META.get("episode_length_s") or 45.0)
    # Shadow gates are reward targets, not frames: crossing one backwards does not end the episode.
    if VIRTUAL_GATES and getattr(cfg.terminations, "reverse_gate", None) is not None:
        cfg.terminations.reverse_gate.params["exempt_gates"] = VIRTUAL_GATES
    cfg.commands.target.gate_inner_half_override = tuple(
        (i, SHADOW_HALF) for i in VIRTUAL_GATES
    )
    # Soft speed cap, OFF by default: env.rewards.speed_cap.weight=-0.5 (params.cap_mps sets the cap).
    cfg.rewards.speed_cap = RewTerm(
        func=mdp.speed_over_cap, weight=0.0, params={"cap_mps": 6.0}
    )
    # Heading toward the target, OFF by default: env.rewards.heading_target.weight=1.0 switches it on.
    cfg.rewards.heading_target = RewTerm(
        func=mdp.heading_to_target, weight=0.0, params={"command_name": "target"}
    )
    # 106B speed-gated alignment (pays heading toward the gate only while closing on it), OFF by default.
    cfg.rewards.align_gate = RewTerm(
        func=mdp.alignment_speed_gated,
        weight=0.0,
        params={"command_name": "target", "speed_gate": 2.0},
    )
    # Local speed limit around the G0 double gate, OFF by default: env.rewards.speed_cap_g0.weight=-0.5.
    g0_xy = None
    for _double_id in (
        "G0",
        "G9-upper",
        "G9",
        "G0-upper",
    ):  # the stacked gate is named per course
        try:
            g0_xy = _gate_xy(TRACK_YAML, _double_id)
            break
        except KeyError:
            continue
    if g0_xy is not None:
        cfg.rewards.speed_cap_g0 = RewTerm(
            func=mdp.speed_over_cap_near,
            weight=0.0,
            params={"centre_xy": g0_xy, "radius_m": 4.0, "cap_mps": 4.5},
        )


def _apply_line_rail(cfg) -> None:
    """Start episodes ON the minimum-time line (RSI) instead of lined up at rest.

    The rail (tools/build_physical_rail.py) lays the optimised racing line over the whole
    2-lap race sequence: position, velocity (point-mass profile x0.85), flatness attitude
    (tilt <= 40 deg) and body rates, labelled with the target gate at every sample. Resets draw
    uniformly over target gates (a quarter of rail resets on the pad, at rest), so the policy
    practises the G0 turnaround and the G3 hook at the speed and attitude the line flies them;
    the rail also seeds every replay bucket, and the self replay buffer takes over as the
    policy earns its own states (competence-annealed, E22 replay 0.5).
    """
    t = cfg.commands.target
    t.gate_lineup_distance = None
    t.rail_json = RAIL_JSON
    t.rail_uniform_gate_sampling = True
    t.rail_start_pad_frac = 0.25
    t.replay_buffer_frac = 0.5
    # Dense line reward, OFF by default: set env.rewards.line_track.weight to switch it on.
    cfg.rewards.line_track = RewTerm(
        func=mdp.line_tracking,
        weight=0.0,
        params={
            "command_name": "target",
            "rail_json": RAIL_JSON,
            "sigma_m": 1.0,
            "speed_sigma_mps": 4.0,
            "speed_weight": 0.5,
        },
    )


@configclass
class DroneRacerEnvCfg_Q3Phys(q2.DroneRacerEnvCfg_Q2):
    """FROM-SCRATCH training cfg for the physical course (85c5605 plant).

    The Q2 training scaffolding -- gate-lineup starts 1.5 m in front of a
    uniformly random gate plus the self-seeded replay buffer -- on the physical
    track. Every warm start from the Q2 racer stalls at the second gate
    (E44-E49: its launch profile is full-tilt 13 m/s within 2 s and it dives
    into the floor after G0, on legs a third of Q2's length), and the course
    scale curriculum did not move it, so the course is learned natively the way
    model_3645 learned Q2: a random policy solves "cross the gate 1.5 m ahead"
    often enough for a gradient, and the replay buffer grows the curriculum
    outward from wherever the policy actually survived.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_85c5605_plant(self)
        _apply_physical_track(self)


@configclass
class DroneRacerEnvCfg_Q3Phys_PLAY(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Headless, analytic corners, 85c5605 plant: fast fine-tuning and evaluation."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_85c5605_plant(self)
        _apply_physical_track(self)


@configclass
class DroneRacerEnvCfg_Q3PhysLive_PLAY(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Live perception (real detector on the OFFICIAL gate livery), 85c5605 plant."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_85c5605_plant(self)
        _apply_physical_track(self)
        _attach_live_perception(self, gate_usd=OFFICIAL_GATE)
        self.scene.num_envs = LIVE_NUM_ENVS


@configclass
class DroneRacerEnvCfg_Q3PhysComp_PLAY(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Headless, analytic corners, COMPETITION plant."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_competition_plant(self)
        _apply_physical_track(self)


@configclass
class DroneRacerEnvCfg_Q3PhysLiveComp_PLAY(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Physical course, COMPETITION plant, live perception on the OFFICIAL gate."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_competition_plant(self)
        _apply_physical_track(self)
        _attach_live_perception(self, gate_usd=OFFICIAL_GATE)
        self.scene.num_envs = LIVE_NUM_ENVS


@configclass
class DroneRacerEnvCfg_Q3PhysRail(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Fine-tuning cfg: PLAY (race) cfg + optimal-line RSI rail + replay buffer, 85c5605 plant."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_85c5605_plant(self)
        _apply_physical_track(self)
        _apply_line_rail(self)


@configclass
class DroneRacerEnvCfg_Q3PhysCompRail(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Fine-tuning cfg: PLAY (race) cfg + optimal-line RSI rail + replay buffer, COMPETITION plant."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_competition_plant(self)
        _apply_physical_track(self)
        _apply_line_rail(self)


@configclass
class DroneRacerEnvCfg_Q3PhysLiveCompRail(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Live-perception fine-tune on the physical course: COMPETITION plant, pad + RSI rail + replay starts (as
    CompRail), the target gate from the real detector on the official (Ben's) gate, annealed in over training, and a
    reward for keeping the gate in frame (the detector goes blind when the gate leaves the image)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_competition_plant(self)
        _apply_physical_track(self)
        _apply_line_rail(self)
        self.observations.policy.enable_corruption = True
        _attach_live_perception(
            self, blend_warmup_steps=100_000, gate_usd=OFFICIAL_GATE
        )
        self.rewards.gate_in_view = RewTerm(
            func=mdp.gate_in_camera,
            weight=0.2 * q2.PER_STEP,
            params={"command_name": "target"},
        )
        self.scene.num_envs = LIVE_NUM_ENVS


@configclass
class DroneRacerEnvCfg_Q3PhysCompCam_PLAY(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Competition plant, ANALYTIC corners, but with the FPV camera attached: video recording only.

    _attach_live_perception is used purely for the camera and the gate livery; the observation terms it swaps in are
    put back, so the policy flies exactly as in Comp-Play and the recording shows that flight.
    """

    def __post_init__(self) -> None:
        import copy

        super().__post_init__()
        _apply_competition_plant(self)
        _apply_physical_track(self)
        keep_gate = copy.deepcopy(self.observations.policy.gate_uv)
        keep_next = copy.deepcopy(self.observations.policy.next_gate_uv)
        _attach_live_perception(self, gate_usd=OFFICIAL_GATE)
        self.observations.policy.gate_uv = keep_gate
        self.observations.policy.next_gate_uv = keep_next


def _apply_robust_randomisation(cfg) -> None:
    """Randomise what a NEW drone and a real estimator will change, around the current plant.

    Rigid body (the 106B terms, re-enabled and widened): mass x0.75-1.25 with inertia recomputed, centre of mass
    +-3 cm, recurring gusts of +-0.4 N / +-0.04 N m. Actuators: thrust-to-weight x0.80-1.20, drag x0.70-1.30,
    inertia x0.75-1.25, latency jitter -1..+2 steps, motor lag 0.10-0.30 s (rate gain keeps 0.7-1.9x). Gates
    placed from the map drift like a visual-inertial estimate: 0.45 m, 1.5 s correlation on both gate inputs.
    Sensor noise on gravity, body rates and velocity is already on in these training configs.
    """
    ev = q1_106b.EventCfg()
    cfg.events.randomize_mass = ev.randomize_mass
    cfg.events.randomize_mass.params["mass_distribution_params"] = (0.75, 1.25)
    cfg.events.randomize_com = ev.randomize_com
    cfg.events.randomize_com.params["com_range"] = {
        "x": (-0.03, 0.03),
        "y": (-0.03, 0.03),
        "z": (-0.03, 0.03),
    }
    cfg.events.wind_push = ev.wind_push
    cfg.events.wind_push.params["force_range"] = (-0.4, 0.4)
    cfg.events.wind_push.params["torque_range"] = (-0.04, 0.04)
    a = cfg.actions.control_action
    a.dr_t2w_scale = (0.80, 1.20)
    a.dr_drag_coef_scale = (0.70, 1.30)
    a.dr_inertia_scale = (0.75, 1.25)
    a.dr_action_latency_jitter = (-1, 2)
    a.dr_tau_up = (0.10, 0.30)
    a.dr_tau_down = (0.10, 0.30)
    for term in (cfg.observations.policy.gate_uv, cfg.observations.policy.next_gate_uv):
        term.params["ego_noise_m"] = 0.45
        term.params["ego_noise_tau_s"] = 1.5


@configclass
class DroneRacerEnvCfg_Q3PhysRailRobust(DroneRacerEnvCfg_Q3PhysRail):
    """Line-rail training on the 85c plant with race-robustness randomisation."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_robust_randomisation(self)


@configclass
class DroneRacerEnvCfg_Q3PhysCompRailRobust(DroneRacerEnvCfg_Q3PhysCompRail):
    """Line-rail training on the COMPETITION plant with race-robustness randomisation."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_robust_randomisation(self)


@configclass
class DroneRacerEnvCfg_Q3PhysRobust_PLAY(DroneRacerEnvCfg_Q3Phys_PLAY):
    """Pad-start evaluation under the same randomisation, 85c plant."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_robust_randomisation(self)


@configclass
class DroneRacerEnvCfg_Q3PhysCompRobust_PLAY(DroneRacerEnvCfg_Q3PhysComp_PLAY):
    """Pad-start evaluation under the same randomisation, competition plant."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_robust_randomisation(self)


@configclass
class DroneRacerEnvCfg_Q3PhysLiveVisDR_PLAY(DroneRacerEnvCfg_Q3PhysLive_PLAY):
    """Physical course, live detector (official livery), 85c plant, under visual randomisation."""

    def __post_init__(self) -> None:
        super().__post_init__()
        attach_scene_randomization(self)


@configclass
class DroneRacerEnvCfg_Q3PhysLiveCompVisDR_PLAY(DroneRacerEnvCfg_Q3PhysLiveComp_PLAY):
    """Physical course, live detector (official livery), competition plant, under visual randomisation."""

    def __post_init__(self) -> None:
        super().__post_init__()
        attach_scene_randomization(self)


# --- Relative-gate-pose actor: the pilot's view of the course ---------------------------------------------------------
# The image-corner actor cannot be cloned from the learning-free pilot (it flies 1 gate): the pilot steers on position
# relative to the gates, which the corners only encode indirectly. These swap ONLY the policy group for
# gravity / body rates / velocity + mdp.gate_geometry_ego (target and next gate centre and facing in the body frame,
# fix-valid, fix-age; perfect fix by default). The critic group is unchanged, so a corner-policy checkpoint's critic fits.
@configclass
class DroneRacerEnvCfg_Q3PhysCompRailRelPose(DroneRacerEnvCfg_Q3PhysCompRail):
    """CompRail (competition plant, rail resets) with the relative-gate-pose actor observation."""

    def __post_init__(self) -> None:
        super().__post_init__()
        from .q2_relpose import RelPoseObservationsCfg

        self.observations.policy = RelPoseObservationsCfg.PolicyCfg()


@configclass
class DroneRacerEnvCfg_Q3PhysCompRelPose_PLAY(DroneRacerEnvCfg_Q3PhysComp_PLAY):
    """Pad-start evaluation of the relative-gate-pose actor on the competition plant."""

    def __post_init__(self) -> None:
        super().__post_init__()
        from .q2_relpose import RelPoseObservationsCfg

        self.observations.policy = RelPoseObservationsCfg.PolicyCfg()
