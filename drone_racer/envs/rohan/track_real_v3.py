# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

import math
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

fu, fv = 1148.288174, 1149.21078
cu, cv = 927.087343, 600.245242

K = torch.tensor([[fu, 0.0, cu], [0.0, fv, cv], [0.0, 0.0, 1.0]])

width = 1920
height = 1080

focal_length = 24.0
x_aperture = focal_length * width / fu
y_aperture = focal_length * height / fv


def f2m(*feet):
    return tuple(round(ft * 0.3048, 4) for ft in feet)


# Clockwise winding with an added invisible waypoint (gate 6) between gates 5 and 7.
_TRACK = {
    "1": {"pos": f2m(72.0, 71.20, 4.921), "yaw": -math.pi / 2},
    "2": {"pos": f2m(68.0, 39.0, 4.921), "yaw": -math.pi / 2},
    "3": {"pos": f2m(44.0, 17.0, 4.921), "yaw": math.pi},
    "4": {"pos": f2m(12.0, 40.0, 4.921), "yaw": math.pi / 2},
    "5": {"pos": f2m(18.0, 70.0, 4.921), "yaw": math.pi / 4},
    "6": {"pos": f2m(43.0, 77.1417, 4.921), "yaw": 0, "visible": False},
    "7": {"pos": f2m(43.0, 86.0, 4.921), "yaw": math.pi},
    "8": {"pos": f2m(13.5, 106.0, 4.921), "yaw": math.pi / 2},
    "9": {"pos": f2m(24.0, 129.0, 4.921), "yaw": math.pi / 4},
    "10": {"pos": f2m(44.3, 147.7, 13.7795), "yaw": math.pi / 2},
    "11": {"pos": f2m(44.3, 147.7, 4.921), "yaw": -math.pi / 2},
    "12": {"pos": f2m(71.0, 110.0, 4.921), "yaw": -math.pi / 2},
}


@configclass
class DroneRacerSceneCfg(InteractiveSceneCfg):
    track: RigidObjectCollectionCfg = generate_track(_TRACK)

    robot: ArticulationCfg = replace(
        FIVE_IN_DRONE,
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            joint_pos={".*": 0.0},
            joint_vel={
                "m1_joint": 200.0,
                "m2_joint": -200.0,
                "m3_joint": 200.0,
                "m4_joint": -200.0,
            },
        ),
    )

    collision_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", debug_vis=True
    )
    imu: ImuCfg | None = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/body", debug_vis=False)
    tiled_camera: TiledCameraCfg | None = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/body/camera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.14, 0.0, 0.05),
            rot=(0.7071068, 0.0, 0.7071068, 0.0),
            convention="ros",
        ),
        data_types=["rgb", "semantic_segmentation"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=focal_length,
            focus_distance=400,
            horizontal_aperture=x_aperture,
            vertical_aperture=y_aperture,
            clipping_range=(0.1, 40.0),
        ),
        width=width,
        height=height,
    )
    tp_camera: TiledCameraCfg | None = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/body/tp_camera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(-2.0, 0.0, 1.0),
            rot=(0.9659258, 0.0, 0.2588190, 0.0),
            convention="world",
        ),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400,
            horizontal_aperture=36.0,
            vertical_aperture=20.25,
            clipping_range=(0.1, 40.0),
        ),
        width=640,
        height=360,
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/Light/dome",
        spawn=sim_utils.DomeLightCfg(
            color=(0.6, 0.6, 0.65),
            intensity=400.0,
            texture_file="assets/scenes/ludwikowice_farmland_4k.exr",
        ),
    )
    light_flood_1 = AssetBaseCfg(
        prim_path="/World/Light/flood_1",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 18.0)),
        spawn=sim_utils.SphereLightCfg(
            color=(1.0, 0.95, 0.85), intensity=400000.0, radius=0.5
        ),
    )
    light_flood_2 = AssetBaseCfg(
        prim_path="/World/Light/flood_2",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(52.0, 0.0, 18.0)),
        spawn=sim_utils.SphereLightCfg(
            color=(1.0, 0.95, 0.85), intensity=400000.0, radius=0.5
        ),
    )
    light_flood_3 = AssetBaseCfg(
        prim_path="/World/Light/flood_3",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 60.0, 18.0)),
        spawn=sim_utils.SphereLightCfg(
            color=(0.88, 0.92, 1.0), intensity=400000.0, radius=0.5
        ),
    )
    light_flood_4 = AssetBaseCfg(
        prim_path="/World/Light/flood_4",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(52.0, 60.0, 18.0)),
        spawn=sim_utils.SphereLightCfg(
            color=(0.85, 0.90, 1.0), intensity=400000.0, radius=0.5
        ),
    )
    light_flood_5 = AssetBaseCfg(
        prim_path="/World/Light/flood_5",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(26.0, 120.0, 18.0)),
        spawn=sim_utils.SphereLightCfg(
            color=(1.0, 0.95, 0.90), intensity=400000.0, radius=0.5
        ),
    )

    # Obstacle poles at real-world coordinates (meters): 6 poles on a 52m x 120m grid.
    obstacle_0 = AssetBaseCfg(
        prim_path="/World/Obstacles/pole_0",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=1.187,
            height=3.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.1, 0.1)),
        ),
    )
    obstacle_1 = AssetBaseCfg(
        prim_path="/World/Obstacles/pole_1",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(52.0, 0.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=1.187,
            height=3.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.1, 0.1)),
        ),
    )
    obstacle_2 = AssetBaseCfg(
        prim_path="/World/Obstacles/pole_2",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 60.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=1.187,
            height=3.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.1, 0.1)),
        ),
    )
    obstacle_3 = AssetBaseCfg(
        prim_path="/World/Obstacles/pole_3",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(52.0, 60.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=1.187,
            height=3.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.1, 0.1)),
        ),
    )
    obstacle_4 = AssetBaseCfg(
        prim_path="/World/Obstacles/pole_4",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 120.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=1.187,
            height=3.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.1, 0.1)),
        ),
    )
    obstacle_5 = AssetBaseCfg(
        prim_path="/World/Obstacles/pole_5",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(52.0, 120.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=1.187,
            height=3.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.1, 0.1)),
        ),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    control_action: mdp.ControlActionCfg = mdp.ControlActionCfg(use_motor_model=False)


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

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
        """Observations for critic group."""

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
    """Configuration for events."""

    reset_base: EventTerm | None = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                # x mirrored: 25.603 - 4.44 = 21.163; yaw mirrored: pi - (-1.365) = -1.777
                "x": (21.163, 21.163),
                "y": (23.97, 23.97),
                "z": (1.5, 1.5),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (-1.777, -1.777),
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
        reset_pose_range={
            "x": (-5.0, 5.0),
            "y": (-5.0, 5.0),
            "z": (-1.0, 1.0),
            "roll": (-math.pi / 4, math.pi / 4),
            "pitch": (-math.pi / 4, math.pi / 4),
            "yaw": (-math.pi / 4, math.pi / 4),
        },
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    terminating = RewTerm(func=mdp.is_terminated, weight=-500.0)
    ang_vel_l2 = RewTerm(func=mdp.ang_vel_l2, weight=-0.005)
    progress = RewTerm(
        func=mdp.progress, weight=25.0, params={"command_name": "target"}
    )
    gate_passed = RewTerm(
        func=mdp.gate_passed, weight=400.0, params={"command_name": "target"}
    )
    lookat_next = RewTerm(
        func=mdp.lookat_next_gate,
        weight=2.0,
        params={"command_name": "target", "std": 0.5},
    )
    push_through = RewTerm(
        func=mdp.gate_push_through,
        weight=3.0,
        params={"command_name": "target", "near_threshold": 2.0, "min_vel": 0.5},
    )
    # forward_speed = RewTerm(func=mdp.forward_speed, weight=4.0, params={"command_name": "target"})
    # approach_alignment = RewTerm(func=mdp.gate_approach_alignment, weight=0.25, params={"command_name": "target"})
    # height = RewTerm(func=mdp.min_height, weight=0.5, params={"threshold": 0.5})
    time_penalty = RewTerm(func=mdp.is_alive, weight=-1.5)


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    flyaway = DoneTerm(
        func=mdp.flyaway, params={"command_name": "target", "distance": 50.0}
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
        self.scene.imu = None
        self.observations.critic = None
        self.events.reset_base = None
        self.commands.target.randomise_start = True
        self.scene.tiled_camera = None
        self.scene.tp_camera = None

        self.decimation = 4
        self.episode_length_s = 40
        # track center: X≈26m, Y≈60m
        self.viewer.eye = (26.0, -15.0, 80.0)
        self.viewer.lookat = (26.0, 60.0, 3.0)
        self.sim.dt = 1 / 400
        self.sim.render_interval = self.decimation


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
        self.scene.imu = None
        self.observations.critic = None
        self.events.push_robot = None

        self.decimation = 4
        self.episode_length_s = 40
        self.viewer.eye = (26.0, -15.0, 80.0)
        self.viewer.lookat = (26.0, 60.0, 3.0)
        self.sim.dt = 1 / 400
        self.sim.render_interval = self.decimation
        self.scene_bg = "c1"
