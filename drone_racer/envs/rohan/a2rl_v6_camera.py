# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""A2RL 13-gate camera track (variant 6).

Full A2RL track layout with pinhole camera, IMU, and dome light background.
Gate positions are origin-centred relative to init_x=10, init_y=34.
Includes a stacked gate pair (gates 8/12) for 3-D course variation.
"""

from dataclasses import replace

import isaaclab.sim as sim_utils
import torch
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

from drone_racer import mdp
from drone_racer.tracks.track_generator import generate_track

from drone_racer.assets.five_in_drone import FIVE_IN_DRONE  # isort:skip

_GATE_USD = "assets/gate/gate_rebuilt_v2.usd"


def _gate_transform(yaw: float) -> float:
    return yaw + (1 / 2) * torch.pi


_init_x = 10
_init_y = 34

_fu, _fv = 286.1049216472548, 379.74681979953806
_cu, _cv = 298.6928654543223, 259.9514882177658
_width = 640
_height = 480
_focal_length = 24.0
_x_aperture = _focal_length * _width / _fu
_y_aperture = _focal_length * _height / _fv
_bg_file = "park_music_stage_4k.exr"


@configclass
class DroneRacerSceneCfg(InteractiveSceneCfg):
    track: RigidObjectCollectionCfg = generate_track(
        track_config={
            "1": {
                "pos": (14.0 - _init_x, 34.0 - _init_y, 0.0),
                "yaw": _gate_transform((1 / 2) * torch.pi + torch.pi),
            },
            "2": {
                "pos": (20.0 - _init_x, 30.0 - _init_y, 0.0),
                "yaw": _gate_transform((1 / 4) * torch.pi + torch.pi),
            },
            "3": {
                "pos": (21.0 - _init_x, 22.0 - _init_y, 0.0),
                "yaw": _gate_transform((1 / 6) * torch.pi + torch.pi),
            },
            "4": {
                "pos": (21.0 - _init_x, 14.0 - _init_y, 0.0),
                "yaw": _gate_transform(-(1 / 6) * torch.pi + torch.pi),
            },
            "5": {
                "pos": (19.0 - _init_x, 6.0 - _init_y, 0.0),
                "yaw": _gate_transform((4 / 9) * torch.pi),
            },
            "6": {
                "pos": (14.0 - _init_x, 14.0 - _init_y, 0.0),
                "yaw": _gate_transform((1 / 2) * torch.pi),
            },
            "7": {
                "pos": (9.0 - _init_x, 6.0 - _init_y, 0.0),
                "yaw": _gate_transform(-(1 / 10) * torch.pi + torch.pi),
            },
            "8": {
                "pos": (9.0 - _init_x, 6.0 - _init_y, 2.75),
                "yaw": _gate_transform(-(1 / 10) * torch.pi),
            },
            "9": {
                "pos": (8.0 - _init_x, 14.0 - _init_y, 0.0),
                "yaw": _gate_transform((1 / 10) * torch.pi),
            },
            "10": {
                "pos": (6.0 - _init_x, 22.0 - _init_y, 0.0),
                "yaw": _gate_transform(-(1 / 10) * torch.pi),
            },
            "11": {
                "pos": (8.0 - _init_x, 30.0 - _init_y, 0.0),
                "yaw": _gate_transform(-(1 / 4) * torch.pi),
            },
            "12": {
                "pos": (8.0 - _init_x, 30.0 - _init_y, 2.75),
                "yaw": _gate_transform(-(1 / 4) * torch.pi),
            },
            "13": {
                "pos": (8.0 - _init_x, 30.0 - _init_y, 0.0),
                "yaw": _gate_transform(-(1 / 4) * torch.pi),
            },
        },
        gate_usd_path=_GATE_USD,
        semantic_tags=[("class", "gate")],
    )

    robot: ArticulationCfg = replace(
        FIVE_IN_DRONE,
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=replace(FIVE_IN_DRONE.init_state, pos=(0.0, 0.0, 0.0)),
    )

    collision_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", debug_vis=True
    )
    imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/body", debug_vis=False)
    tiled_camera: TiledCameraCfg | None = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/body/camera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.14, 0.0, 0.05), rot=(1.0, 0.0, 0.0, 0.0), convention="world"
        ),
        data_types=["rgb", "semantic_segmentation"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=_focal_length,
            focus_distance=400,
            horizontal_aperture=_x_aperture,
            vertical_aperture=_y_aperture,
            clipping_range=(0.1, 20.0),
        ),
        width=_width,
        height=_height,
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(
            color=(0.75, 0.75, 0.75),
            intensity=3000.0,
            texture_file=f"assets/scenes/{_bg_file}",
        ),
    )


@configclass
class ActionsCfg:
    control_action: mdp.ControlActionCfg = mdp.ControlActionCfg(use_motor_model=False)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        position = ObsTerm(func=mdp.root_pos_w)
        attitude = ObsTerm(func=mdp.root_quat_w)
        lin_vel = ObsTerm(func=mdp.root_lin_vel_b)
        ang_vel = ObsTerm(func=mdp.root_ang_vel_b)
        target_pos_b = ObsTerm(func=mdp.target_pos_b, params={"command_name": "target"})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        image = ObsTerm(func=mdp.image)
        imu_ang_vel = ObsTerm(func=mdp.imu_ang_vel)
        imu_lin_acc = ObsTerm(func=mdp.imu_lin_acc)
        imu_att = ObsTerm(func=mdp.imu_orientation)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg | None = CriticCfg()


@configclass
class EventCfg:
    reset_base: EventTerm | None = EventTerm(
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
    push_robot: EventTerm | None = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="interval",
        interval_range_s=(0.0, 0.2),
        params={"force_range": (-0.1, 0.1), "torque_range": (-0.05, 0.05)},
    )


@configclass
class CommandsCfg:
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
    terminating = RewTerm(func=mdp.is_terminated, weight=-500.0)
    ang_vel_l2 = RewTerm(func=mdp.ang_vel_l2, weight=-0.0001)
    progress = RewTerm(
        func=mdp.progress, weight=20.0, params={"command_name": "target"}
    )
    gate_passed = RewTerm(
        func=mdp.gate_passed, weight=400.0, params={"command_name": "target"}
    )
    lookat_next = RewTerm(
        func=mdp.lookat_next_gate,
        weight=0.1,
        params={"command_name": "target", "std": 0.5},
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    flyaway = DoneTerm(
        func=mdp.flyaway, params={"command_name": "target", "distance": 20.0}
    )
    collision = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("collision_sensor"), "threshold": 0.01},
    )


@configclass
class DroneRacerEnvCfg(ManagerBasedRLEnvCfg):
    scene: DroneRacerSceneCfg = DroneRacerSceneCfg(num_envs=4096, env_spacing=0.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        self.scene.tiled_camera = None
        self.observations.critic = None
        self.events.reset_base = None
        self.commands.target.randomise_start = True
        self.decimation = 4
        self.episode_length_s = 20
        self.viewer.eye = (-10.0, -10.0, 10.0)
        self.viewer.lookat = (0.0, 0.0, 0.0)
        self.sim.dt = 1 / 400
        self.sim.render_interval = self.decimation
        self.scene_bg = _bg_file


@configclass
class DroneRacerEnvCfg_PLAY(ManagerBasedRLEnvCfg):
    scene: DroneRacerSceneCfg = DroneRacerSceneCfg(num_envs=4096, env_spacing=0.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        self.observations.critic = None
        self.events.push_robot = None
        self.decimation = 4
        self.episode_length_s = 20
        self.viewer.eye = (-10.0, -10.0, 10.0)
        self.viewer.lookat = (0.0, 0.0, 0.0)
        self.sim.dt = 1 / 400
        self.sim.render_interval = self.decimation
        self.scene_bg = _bg_file
