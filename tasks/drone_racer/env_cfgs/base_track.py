# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Shared drone racer environment configuration.

All track variants share the same MDP components (actions, observations, events,
commands, rewards, terminations).  Each variant only differs in its scene —
specifically, the track layout and robot spawn position, both driven by a YAML
file under ``tasks/drone_racer/tracks/``.

Variant modules (``a2rl_v*.py``) import the helpers from this module and
override only the scene-level parameters.
"""

from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCollectionCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, ImuCfg, TiledCameraCfg
from isaaclab.utils import configclass

from .. import mdp
from ..track_generator import generate_track_from_yaml

from assets.seven_in_drone import SEVEN_IN_DRONE  # isort:skip
from assets.seven_in_physics import SEVEN_IN_CAMERA_OFFSET_POS  # isort:skip

_TRACKS_DIR = os.path.join(os.path.dirname(__file__), "..", "tracks")


def _resolve_track(yaml_filename: str) -> str:
    """Return the absolute path to a track YAML inside the tracks/ directory."""
    return os.path.join(_TRACKS_DIR, yaml_filename)


def build_scene_cfg(
    track_yaml: str,
    robot_pos_override: tuple | None = None,
) -> tuple:
    """Build a DroneRacerSceneCfg from a track YAML file.

    Returns the generated track config, the robot init pos, and the full
    track metadata dict so callers can read optional per-track overrides
    (``episode_length_s``, ``gate_size``, etc.).

    Args:
        track_yaml: Filename (not full path) of the YAML track file.
        robot_pos_override: If given, overrides the YAML's ``robot_init_pos``.

    Returns:
        Tuple of ``(track_collection_cfg, robot_init_pos_tuple, metadata_dict)``.
    """
    track_cfg, meta = generate_track_from_yaml(_resolve_track(track_yaml))
    robot_pos = robot_pos_override or meta["robot_init_pos"]
    return track_cfg, robot_pos, meta


# ---------------------------------------------------------------------------
# Default scene (base 7-gate track)
# ---------------------------------------------------------------------------
_BASE_TRACK, _BASE_ROBOT_POS, _BASE_META = build_scene_cfg("base_7gate.yaml")


@configclass
class DroneRacerSceneCfg(InteractiveSceneCfg):
    """Scene configuration for the base 7-gate drone racer environment."""

    ground = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    track: RigidObjectCollectionCfg = _BASE_TRACK

    robot: ArticulationCfg = SEVEN_IN_DRONE.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=SEVEN_IN_DRONE.init_state.replace(pos=_BASE_ROBOT_POS),
    )

    collision_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", debug_vis=True
    )
    imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/body", debug_vis=False)
    tiled_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/body/camera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=SEVEN_IN_CAMERA_OFFSET_POS,
            rot=(1.0, 0.0, 0.0, 0.0),
            convention="world",
        ),
        data_types=["rgb"],
        spawn=sim_utils.FisheyeCameraCfg(),
        width=1000,
        height=1000,
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )


# ---------------------------------------------------------------------------
# Shared MDP configs — every track variant uses these unchanged
# ---------------------------------------------------------------------------


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    control_action: mdp.ControlActionCfg = mdp.ControlActionCfg(use_motor_model=False)


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Policy observations: state + gate target + previous action."""

        position = ObsTerm(func=mdp.root_pos_w)
        attitude = ObsTerm(func=mdp.root_quat_w)
        lin_vel = ObsTerm(func=mdp.root_lin_vel_b)
        ang_vel = ObsTerm(func=mdp.root_ang_vel_b)
        target_pos_b = ObsTerm(func=mdp.target_pos_b, params={"command_name": "target"})
        next_gate_pos_g = ObsTerm(func=mdp.next_gate_pos_g, params={"command_name": "target"})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Privileged critic observations (camera, IMU)."""

        image = ObsTerm(func=mdp.image)
        imu_ang_vel = ObsTerm(func=mdp.imu_ang_vel)
        imu_lin_acc = ObsTerm(func=mdp.imu_lin_acc)
        imu_att = ObsTerm(func=mdp.imu_orientation)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """Configuration for randomization and reset events."""

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-3.5, -1.5),
                "y": (-0.5, 0.5),
                "z": (1.5, 0.5),
                "roll": (-0.0, 0.0),
                "pitch": (-0.0, 0.0),
                "yaw": (-0.0, 0.0),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    push_robot = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="interval",
        interval_range_s=(0.0, 0.2),
        params={
            "force_range": (-0.1, 0.1),
            "torque_range": (-0.05, 0.05),
        },
    )


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    target = mdp.GateTargetingCommandCfg(
        asset_name="robot",
        track_name="track",
        randomise_start=None,
        record_fpv=False,
        resampling_time_range=(1e9, 1e9),
        debug_vis=True,
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    terminating = RewTerm(func=mdp.is_terminated, weight=-500.0)
    ang_vel_l2 = RewTerm(func=mdp.ang_vel_l2, weight=-0.0001)
    progress = RewTerm(func=mdp.progress, weight=20.0, params={"command_name": "target"})
    gate_passed = RewTerm(func=mdp.gate_passed, weight=400.0, params={"command_name": "target"})
    lookat_next = RewTerm(func=mdp.lookat_next_gate, weight=0.1, params={"command_name": "target", "std": 0.5})


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    flyaway = DoneTerm(func=mdp.flyaway, params={"command_name": "target", "distance": 20.0})
    collision = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("collision_sensor"), "threshold": 0.01},
    )


# ---------------------------------------------------------------------------
# Helper to construct Train / Play env cfgs from a scene
# ---------------------------------------------------------------------------


def _common_post_init(
    cfg: ManagerBasedRLEnvCfg,
    *,
    is_play: bool = False,
    track_meta: dict | None = None,
) -> None:
    """Shared __post_init__ logic for all drone racer env configs.

    Args:
        cfg: The environment config being initialised.
        is_play: If True, disables push events (evaluation mode).
            If False, enables randomised starts and disables deterministic reset.
        track_meta: Optional metadata dict from :func:`build_scene_cfg`.
            Supports per-track overrides for ``episode_length_s`` and
            ``gate_size``.
    """
    meta = track_meta or {}

    cfg.scene.imu = None
    cfg.scene.tiled_camera = None
    cfg.observations.critic = None

    if is_play:
        cfg.events.push_robot = None
    else:
        cfg.events.reset_base = None
        cfg.commands.target.randomise_start = True

    cfg.decimation = 4
    cfg.episode_length_s = meta.get("episode_length_s") or 20
    cfg.viewer.eye = (-10.0, -10.0, 10.0)
    cfg.viewer.lookat = (0.0, 0.0, 0.0)
    cfg.sim.dt = 1 / 400
    cfg.sim.render_interval = cfg.decimation

    gate_size = meta.get("gate_size")
    if gate_size is not None:
        cfg.commands.target.gate_size = gate_size

    for key, val in meta.get("gate_geometry", {}).items():
        setattr(cfg.commands.target, key, val)


# ---------------------------------------------------------------------------
# Base track env configs (v0)
# ---------------------------------------------------------------------------


@configclass
class DroneRacerEnvCfg(ManagerBasedRLEnvCfg):
    """Training configuration for the base 7-gate drone racer."""

    scene: DroneRacerSceneCfg = DroneRacerSceneCfg(num_envs=4096, env_spacing=0.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        _common_post_init(self, track_meta=_BASE_META)


@configclass
class DroneRacerEnvCfg_PLAY(ManagerBasedRLEnvCfg):
    """Evaluation configuration for the base 7-gate drone racer."""

    scene: DroneRacerSceneCfg = DroneRacerSceneCfg(num_envs=4096, env_spacing=0.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        _common_post_init(self, is_play=True, track_meta=_BASE_META)
