# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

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


@configclass
class DroneRacerSceneCfg(InteractiveSceneCfg):
    # 10-gate oval — single level, counterclockwise.
    #
    #       8 ←← 7 ←← 6
    #      /               \
    #     9                 5
    #      \               /
    #      10                4
    #      /               \
    #     1 →→ 2 →→ 3
    #
    #  Gate positions (all z=0, no stacking):
    #   1  (-4, -6)   heading +X   yaw = 0
    #   2  ( 0, -6)   heading +X   yaw = 0
    #   3  ( 4, -6)   heading +X   yaw = 0
    #   4  ( 9, -3)   heading NE   yaw = π/4
    #   5  ( 9,  3)   heading NW   yaw = 3π/4
    #   6  ( 4,  6)   heading -X   yaw = π
    #   7  ( 0,  6)   heading -X   yaw = π
    #   8  (-4,  6)   heading -X   yaw = π
    #   9  (-9,  3)   heading SW   yaw = 5π/4
    #  10  (-9, -3)   heading SE   yaw = 7π/4
    track: RigidObjectCollectionCfg = generate_track(
        gate_usd_path="assets/gate/gate_rebuilt_v2.usd",
        semantic_tags=[("class", "gate")],
        track_config={
            "1": {"pos": (-4.0, -6.0, 0.0), "yaw": 0.0},
            "2": {"pos": (0.0, -6.0, 0.0), "yaw": 0.0},
            "3": {"pos": (4.0, -6.0, 0.0), "yaw": 0.0},
            "4": {"pos": (9.0, -3.0, 0.0), "yaw": (1 / 4) * torch.pi},
            "5": {"pos": (9.0, 3.0, 0.0), "yaw": (3 / 4) * torch.pi},
            "6": {"pos": (4.0, 6.0, 0.0), "yaw": torch.pi},
            "7": {"pos": (0.0, 6.0, 0.0), "yaw": torch.pi},
            "8": {"pos": (-4.0, 6.0, 0.0), "yaw": torch.pi},
            "9": {"pos": (-9.0, 3.0, 0.0), "yaw": (5 / 4) * torch.pi},
            "10": {"pos": (-9.0, -3.0, 0.0), "yaw": (7 / 4) * torch.pi},
        },
    )

    # robot
    robot: ArticulationCfg = replace(FIVE_IN_DRONE, prim_path="{ENV_REGEX_NS}/Robot")

    # sensors
    collision_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", debug_vis=True
    )
    imu: ImuCfg | None = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/body", debug_vis=False)
    tiled_camera: TiledCameraCfg | None = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/body/camera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.14, 0.0, 0.05), rot=(1.0, 0.0, 0.0, 0.0), convention="world"
        ),
        data_types=["rgb", "semantic_segmentation"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=focal_length,
            focus_distance=400,
            horizontal_aperture=x_aperture,
            vertical_aperture=y_aperture,
            clipping_range=(0.1, 25.0),
        ),
        width=width,
        height=height,
    )

    # ── lighting ────────────────────────────────────────────────────────────
    # HDR background (interior/industrial for contrast with outdoor tracks)
    dome_light = AssetBaseCfg(
        prim_path="/World/Light/dome",
        spawn=sim_utils.DomeLightCfg(
            color=(0.9, 0.9, 1.0),
            intensity=800.0,
            texture_file="assets/scenes/snowy_forest_path_02_4k.exr",
        ),
    )

    # Harsh warm key light — simulates strong afternoon sun from one side
    light_key = AssetBaseCfg(
        prim_path="/World/Light/key",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(12.0, -8.0, 8.0)),
        spawn=sim_utils.SphereLightCfg(
            color=(1.0, 0.65, 0.2), intensity=80000.0, radius=0.3
        ),
    )

    # Cool fill light from the opposite side — creates mixed colour temperature
    light_fill = AssetBaseCfg(
        prim_path="/World/Light/fill",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-12.0, 8.0, 6.0)),
        spawn=sim_utils.SphereLightCfg(
            color=(0.3, 0.5, 1.0), intensity=40000.0, radius=0.3
        ),
    )

    # Overhead harsh white — bleaches out colour, challenges auto-exposure
    light_overhead = AssetBaseCfg(
        prim_path="/World/Light/overhead",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 10.0)),
        spawn=sim_utils.SphereLightCfg(
            color=(1.0, 1.0, 1.0), intensity=60000.0, radius=0.5
        ),
    )

    # Low back-light — creates strong silhouettes/lens flare situations
    light_back = AssetBaseCfg(
        prim_path="/World/Light/back",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 14.0, 2.0)),
        spawn=sim_utils.SphereLightCfg(
            color=(1.0, 0.9, 0.6), intensity=50000.0, radius=0.2
        ),
    )

    # Coloured accent — green tint from the ground side, adds colour noise
    light_accent = AssetBaseCfg(
        prim_path="/World/Light/accent",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-5.0, -12.0, 1.5)),
        spawn=sim_utils.SphereLightCfg(
            color=(0.2, 1.0, 0.4), intensity=25000.0, radius=0.3
        ),
    )

    # ── ground plane (adds reflections and shadows) ──────────────────────────
    ground = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    # ── visual obstacles ─────────────────────────────────────────────────────
    # Tall pylons at the centre — visible from all angles as distractors
    obstacle_pylon_a = AssetBaseCfg(
        prim_path="/World/Obstacles/pylon_a",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(0.3, 0.3, 4.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.1, 0.1)),
        ),
    )
    obstacle_pylon_b = AssetBaseCfg(
        prim_path="/World/Obstacles/pylon_b",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(2.0, 2.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(0.3, 0.3, 3.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.1, 0.9)),
        ),
    )
    obstacle_pylon_c = AssetBaseCfg(
        prim_path="/World/Obstacles/pylon_c",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-2.0, 2.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(0.3, 0.3, 3.5),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.8, 0.1)),
        ),
    )

    # Wide low boxes outside the oval — background clutter
    obstacle_box_r = AssetBaseCfg(
        prim_path="/World/Obstacles/box_r",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(13.0, 0.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(2.0, 1.0, 1.5),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.6, 0.6)),
        ),
    )
    obstacle_box_l = AssetBaseCfg(
        prim_path="/World/Obstacles/box_l",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-13.0, 0.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(2.0, 1.0, 1.5),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.6, 0.6)),
        ),
    )
    obstacle_box_top = AssetBaseCfg(
        prim_path="/World/Obstacles/box_top",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 10.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(4.0, 1.0, 2.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.3, 0.6)),
        ),
    )
    obstacle_box_bot = AssetBaseCfg(
        prim_path="/World/Obstacles/box_bot",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -10.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(4.0, 1.0, 2.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.3, 0.6)),
        ),
    )

    # Cylinders at oval corners — irregular silhouettes
    obstacle_cyl_tr = AssetBaseCfg(
        prim_path="/World/Obstacles/cyl_tr",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(11.0, 8.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=0.4,
            height=5.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.7, 0.3)),
        ),
    )
    obstacle_cyl_tl = AssetBaseCfg(
        prim_path="/World/Obstacles/cyl_tl",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-11.0, 8.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=0.4,
            height=5.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.7, 0.3)),
        ),
    )
    obstacle_cyl_br = AssetBaseCfg(
        prim_path="/World/Obstacles/cyl_br",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(11.0, -8.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=0.4,
            height=4.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.7, 0.3, 0.2)),
        ),
    )
    obstacle_cyl_bl = AssetBaseCfg(
        prim_path="/World/Obstacles/cyl_bl",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-11.0, -8.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=0.4,
            height=4.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.7, 0.3, 0.2)),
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

    # observation groups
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
                "x": (-6.0, -5.0),
                "y": (-6.5, -5.5),
                "z": (1.5, 1.5),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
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
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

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
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    flyaway = DoneTerm(
        func=mdp.flyaway, params={"command_name": "target", "distance": 25.0}
    )
    collision = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("collision_sensor"), "threshold": 0.01},
    )


@configclass
class DroneRacerEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene: DroneRacerSceneCfg = DroneRacerSceneCfg(num_envs=4096, env_spacing=0.0)
    # MDP settings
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

        self.decimation = 4
        self.episode_length_s = 30
        self.viewer.eye = (0.0, -22.0, 14.0)
        self.viewer.lookat = (0.0, 0.0, 0.0)
        self.sim.dt = 1 / 400
        self.sim.render_interval = self.decimation


@configclass
class DroneRacerEnvCfg_PLAY(ManagerBasedRLEnvCfg):
    # Scene settings
    scene: DroneRacerSceneCfg = DroneRacerSceneCfg(num_envs=4096, env_spacing=0.0)
    # MDP settings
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
        self.episode_length_s = 30
        self.viewer.eye = (0.0, -22.0, 14.0)
        self.viewer.lookat = (0.0, 0.0, 0.0)
        self.sim.dt = 1 / 400
        self.sim.render_interval = self.decimation
        self.scene_bg = "c1"
