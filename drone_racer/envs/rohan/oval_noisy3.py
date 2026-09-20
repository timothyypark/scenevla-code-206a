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
    # Wide irregular 12-gate circuit — counterclockwise.
    # All gates at z=0. Track extents: x ∈ [-19, 19], y ∈ [-15, 15] (~38 m × 30 m)
    #
    # Turn analysis (all left turns = CCW, sum = 360°):
    #   1  heading   0° (E)         →  15° turn
    #   2  heading  15°             →  30° turn
    #   3  heading  45° (NE)        →  30° turn
    #   4  heading  75°             →  30° turn
    #   5  heading 105°             →  30° turn
    #   6  heading 135° (NW)        →  30° turn
    #   7  heading 165°             →  15° turn
    #   8  heading 180° (W)         →  30° turn
    #   9  heading 210°             →  45° turn
    #  10  heading 255°             →  45° turn
    #  11  heading 300°             →  30° turn
    #  12  heading 330°             →  30° turn (back to 0°)
    track: RigidObjectCollectionCfg = generate_track(
        gate_usd_path="assets/gate/gate_rebuilt_v2.usd",
        semantic_tags=[("class", "gate")],
        track_config={
            "1": {"pos": (-10.0, -13.0, 0.0), "yaw": 0.0},
            "2": {"pos": (0.0, -15.0, 0.0), "yaw": (1 / 12) * torch.pi},
            "3": {"pos": (10.0, -12.0, 0.0), "yaw": (1 / 4) * torch.pi},
            "4": {"pos": (17.0, -5.0, 0.0), "yaw": (5 / 12) * torch.pi},
            "5": {"pos": (19.0, 4.0, 0.0), "yaw": (7 / 12) * torch.pi},
            "6": {"pos": (15.0, 12.0, 0.0), "yaw": (3 / 4) * torch.pi},
            "7": {"pos": (5.0, 15.0, 0.0), "yaw": (11 / 12) * torch.pi},
            "8": {"pos": (-5.0, 15.0, 0.0), "yaw": torch.pi},
            "9": {"pos": (-14.0, 11.0, 0.0), "yaw": (7 / 6) * torch.pi},
            "10": {"pos": (-19.0, 2.0, 0.0), "yaw": (17 / 12) * torch.pi},
            "11": {"pos": (-16.0, -8.0, 0.0), "yaw": (5 / 3) * torch.pi},
            "12": {"pos": (-12.0, -14.0, 0.0), "yaw": (11 / 6) * torch.pi},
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
            clipping_range=(0.1, 40.0),
        ),
        width=width,
        height=height,
    )

    # ── lighting — warehouse/outdoor field aesthetic ──────────────────────
    # Dark ambient (overcast sky / warehouse ceiling)
    dome_light = AssetBaseCfg(
        prim_path="/World/Light/dome",
        spawn=sim_utils.DomeLightCfg(
            color=(0.6, 0.6, 0.65),
            intensity=400.0,
            texture_file="assets/scenes/ludwikowice_farmland_4k.exr",
        ),
    )
    # Overhead industrial floodlights — high-intensity sphere lights at 10-14 m
    light_flood_1 = AssetBaseCfg(
        prim_path="/World/Light/flood_1",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(8.0, -8.0, 12.0)),
        spawn=sim_utils.SphereLightCfg(
            color=(1.0, 0.95, 0.85), intensity=200000.0, radius=0.4
        ),
    )
    light_flood_2 = AssetBaseCfg(
        prim_path="/World/Light/flood_2",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-8.0, 8.0, 12.0)),
        spawn=sim_utils.SphereLightCfg(
            color=(1.0, 0.95, 0.85), intensity=180000.0, radius=0.4
        ),
    )
    light_flood_3 = AssetBaseCfg(
        prim_path="/World/Light/flood_3",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 14.0)),
        spawn=sim_utils.SphereLightCfg(
            color=(0.88, 0.92, 1.0), intensity=220000.0, radius=0.5
        ),
    )
    light_flood_4 = AssetBaseCfg(
        prim_path="/World/Light/flood_4",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(17.0, 5.0, 11.0)),
        spawn=sim_utils.SphereLightCfg(
            color=(0.85, 0.90, 1.0), intensity=130000.0, radius=0.35
        ),
    )
    light_flood_5 = AssetBaseCfg(
        prim_path="/World/Light/flood_5",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-17.0, -5.0, 11.0)),
        spawn=sim_utils.SphereLightCfg(
            color=(0.85, 0.90, 1.0), intensity=130000.0, radius=0.35
        ),
    )
    light_flood_6 = AssetBaseCfg(
        prim_path="/World/Light/flood_6",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(3.0, 16.0, 10.0)),
        spawn=sim_utils.SphereLightCfg(
            color=(1.0, 0.82, 0.45), intensity=90000.0, radius=0.3
        ),
    )
    light_flood_7 = AssetBaseCfg(
        prim_path="/World/Light/flood_7",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-3.0, -16.0, 10.0)),
        spawn=sim_utils.SphereLightCfg(
            color=(1.0, 0.82, 0.45), intensity=90000.0, radius=0.3
        ),
    )
    # Low ground-level accent / security lights — harsh side lighting
    light_sec_r = AssetBaseCfg(
        prim_path="/World/Light/sec_r",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(21.0, -13.0, 1.5)),
        spawn=sim_utils.SphereLightCfg(
            color=(1.0, 0.35, 0.1), intensity=30000.0, radius=0.2
        ),
    )
    light_sec_l = AssetBaseCfg(
        prim_path="/World/Light/sec_l",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-21.0, 13.0, 1.5)),
        spawn=sim_utils.SphereLightCfg(
            color=(0.3, 0.55, 1.0), intensity=25000.0, radius=0.2
        ),
    )

    # ── structural columns — thick, tall, scattered inside and around track ─
    # Interior columns (inside the oval flight path)
    col_int_a = AssetBaseCfg(
        prim_path="/World/Columns/int_a",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(5.0, -4.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=0.85,
            height=9.0,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.55, 0.55, 0.55)
            ),
        ),
    )
    col_int_b = AssetBaseCfg(
        prim_path="/World/Columns/int_b",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-5.0, 5.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=0.95,
            height=11.0,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.50, 0.50, 0.52)
            ),
        ),
    )
    col_int_c = AssetBaseCfg(
        prim_path="/World/Columns/int_c",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(2.0, 9.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=0.75,
            height=8.0,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.60, 0.48, 0.38)
            ),
        ),
    )
    col_int_d = AssetBaseCfg(
        prim_path="/World/Columns/int_d",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-3.0, -6.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=1.05,
            height=12.0,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.45, 0.45, 0.48)
            ),
        ),
    )
    # Perimeter columns — structural boundary posts
    col_per_e = AssetBaseCfg(
        prim_path="/World/Columns/per_e",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(22.0, 0.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=0.70,
            height=8.0,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.35, 0.35, 0.40)
            ),
        ),
    )
    col_per_w = AssetBaseCfg(
        prim_path="/World/Columns/per_w",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-22.0, 0.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=0.70,
            height=8.0,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.35, 0.35, 0.40)
            ),
        ),
    )
    col_per_n = AssetBaseCfg(
        prim_path="/World/Columns/per_n",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 18.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=0.70,
            height=8.0,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.35, 0.35, 0.40)
            ),
        ),
    )
    col_per_s = AssetBaseCfg(
        prim_path="/World/Columns/per_s",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -18.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=0.70,
            height=8.0,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.35, 0.35, 0.40)
            ),
        ),
    )
    col_per_tr = AssetBaseCfg(
        prim_path="/World/Columns/per_tr",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(18.0, 15.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=0.65,
            height=7.0,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.55, 0.30, 0.15)
            ),
        ),
    )
    col_per_tl = AssetBaseCfg(
        prim_path="/World/Columns/per_tl",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-18.0, 15.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=0.65,
            height=7.0,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.55, 0.30, 0.15)
            ),
        ),
    )
    col_per_br = AssetBaseCfg(
        prim_path="/World/Columns/per_br",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(18.0, -15.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=0.65,
            height=7.0,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.55, 0.30, 0.15)
            ),
        ),
    )
    col_per_bl = AssetBaseCfg(
        prim_path="/World/Columns/per_bl",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-18.0, -15.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=0.65,
            height=7.0,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.55, 0.30, 0.15)
            ),
        ),
    )

    # ── large containers and crates — outside the oval ────────────────────
    container_a = AssetBaseCfg(
        prim_path="/World/Containers/a",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(23.0, -7.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(6.0, 2.5, 2.5),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.20, 0.25, 0.22)
            ),
        ),
    )
    container_b = AssetBaseCfg(
        prim_path="/World/Containers/b",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-23.0, 7.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(6.0, 2.5, 2.5),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.20, 0.25, 0.22)
            ),
        ),
    )
    container_c = AssetBaseCfg(
        prim_path="/World/Containers/c",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(6.0, -19.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(5.0, 2.0, 2.5),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.55, 0.28, 0.10)
            ),
        ),
    )
    container_d = AssetBaseCfg(
        prim_path="/World/Containers/d",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-6.0, 19.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(5.0, 2.0, 2.5),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.55, 0.28, 0.10)
            ),
        ),
    )
    # Stacked crates (taller footprint = single tall box)
    crates_a = AssetBaseCfg(
        prim_path="/World/Containers/crates_a",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(21.0, 13.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(2.0, 2.0, 4.5),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.40, 0.28, 0.18)
            ),
        ),
    )
    crates_b = AssetBaseCfg(
        prim_path="/World/Containers/crates_b",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-21.0, -12.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(2.0, 2.0, 4.5),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.40, 0.28, 0.18)
            ),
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
                "x": (-12.0, -11.0),
                "y": (-14.0, -13.0),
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
        func=mdp.flyaway, params={"command_name": "target", "distance": 35.0}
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

        self.decimation = 4
        self.episode_length_s = 40
        self.viewer.eye = (0.0, -30.0, 20.0)
        self.viewer.lookat = (0.0, 0.0, 0.0)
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
        self.viewer.eye = (0.0, -30.0, 20.0)
        self.viewer.lookat = (0.0, 0.0, 0.0)
        self.sim.dt = 1 / 400
        self.sim.render_interval = self.decimation
        self.scene_bg = "c1"
