# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

# Noisy variant of drone_racer_env_cfg_gatetest.py designed for visual domain
# randomization. Adds static distractor obstacles, very low ambient + high-contrast
# clashing-colour lights, and HDRI background swapping (via randomize_dome_light_texture
# event) to maximise appearance variation in collected camera data.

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


# Camera intrinsics (same as gatetest)
fu, fv = 1148.288174, 1149.21078
cu, cv = 927.087343, 600.245242

K = torch.tensor([[fu, 0.0, cu], [0.0, fv, cv], [0.0, 0.0, 1.0]])

width = 1920
height = 1080
focal_length = 24.0
x_aperture = focal_length * width / fu
y_aperture = focal_length * height / fv

# All available HDRI backgrounds – cycled by the randomize_bg event at runtime.
_BG_TEXTURES = [
    "assets/scenes/cedar_bridge_2_4k.exr",
    "assets/scenes/ludwikowice_farmland_4k.exr",
    "assets/scenes/park_music_stage_4k.exr",
    "assets/scenes/rogland_clear_night_4k.exr",
    "assets/scenes/snowy_forest_path_02_4k.exr",
    "assets/scenes/studio_wizja_01_4k.exr",
    "assets/scenes/wooden_studio_11_4k.exr",
]


@configclass
class DroneRacerSceneCfg(InteractiveSceneCfg):
    # track (identical layout to gatetest)
    track: RigidObjectCollectionCfg = generate_track(
        gate_usd_path="assets/gate/gate_rebuilt_v2.usd",
        semantic_tags=[("class", "gate")],
        track_config={
            "1": {"pos": (0.0, 0.0, 1.0), "yaw": 0.0},
            "2": {"pos": (10.0, 5.0, 0.0), "yaw": 0.0},
            "3": {"pos": (10.0, -5.0, 0.0), "yaw": (5 / 4) * torch.pi},
            "4": {"pos": (-5.0, -5.0, 2.5), "yaw": torch.pi},
            "5": {"pos": (-5.0, -5.0, 0.0), "yaw": 0.0},
            "6": {"pos": (5.0, 0.0, 0.0), "yaw": (1 / 2) * torch.pi},
            "7": {"pos": (0.0, 5.0, 0.0), "yaw": torch.pi},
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
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=focal_length,
            focus_distance=400,
            horizontal_aperture=x_aperture,
            vertical_aperture=y_aperture,
            clipping_range=(0.1, 20.0),
        ),
        width=width,
        height=height,
    )

    # -------------------------------------------------------------------------
    # LIGHTING  –  dark ambient + extreme clashing point sources
    #
    # Design intent: very low base illumination so most of the scene is near-
    # black; a handful of point/directional lights with strongly mismatched
    # colours and extreme angles create pools of orange/purple/red that cast
    # hard shadows across gate apertures and cause frequent over-/under-exposure
    # in the FPV camera.  Background HDRI is swapped every ~20-60 sim-seconds
    # via the randomize_bg EventTerm (virtually zero step-budget cost).
    # -------------------------------------------------------------------------

    # Extremely dim HDRI dome – barely lifts the darkest shadows (IBL only).
    # Starting texture; the randomize_bg event swaps it at runtime.
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(
            color=(0.6, 0.6, 0.65),
            intensity=250.0,
            texture_file="assets/scenes/rogland_clear_night_4k.exr",
        ),
    )

    # Grazing "sun" – almost horizontal (≈8° elevation), very narrow angle so
    # shadows are knife-sharp and long; washes out one side of every gate.
    # Quaternion (w,x,y,z): ~82° rotation around X, putting the ray nearly flat.
    sun_graze = AssetBaseCfg(
        prim_path="/World/SunGraze",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(0.996, 0.087, 0.0, 0.0),
        ),
        spawn=sim_utils.DistantLightCfg(
            color=(1.0, 0.80, 0.45),
            intensity=14000.0,
            angle=0.8,
        ),
    )

    # Deep orange floodlight – positioned BEHIND gates 2/3 relative to typical
    # drone approach, so it backlights the gate structure and washes the aperture.
    flood_orange = AssetBaseCfg(
        prim_path="/World/FloodOrange",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(14.0, -10.0, 3.0)),
        spawn=sim_utils.SphereLightCfg(
            color=(1.0, 0.38, 0.02),
            intensity=120000.0,
            radius=0.3,
            treat_as_point=True,
        ),
    )

    # Cold purple floodlight – opponent colour to orange, comes from the opposite
    # diagonal corner; together they cancel colour cues and confuse white-balance.
    flood_purple = AssetBaseCfg(
        prim_path="/World/FloodPurple",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-9.0, 8.0, 5.0)),
        spawn=sim_utils.SphereLightCfg(
            color=(0.45, 0.05, 1.0),
            intensity=90000.0,
            radius=0.3,
            treat_as_point=True,
        ),
    )

    # Bottom-up red disk – sits just above floor level, lights gate legs and
    # ground platform from below (unnatural direction that stresses normal-map
    # assumptions in any visual detector).
    under_red = AssetBaseCfg(
        prim_path="/World/UnderRed",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(3.0, -1.0, 0.15)),
        spawn=sim_utils.DiskLightCfg(
            color=(1.0, 0.02, 0.08),
            intensity=18000.0,
            radius=2.5,
        ),
    )

    # -------------------------------------------------------------------------
    # VISUAL OBSTACLES  (no physics – collision_props / rigid_props / mass_props
    # all None so they are pure render geometry and cannot terminate episodes)
    # Placed near but not on the flight path to appear in FPV camera frames.
    # -------------------------------------------------------------------------

    # Slender vertical pillar beside gate 2
    pillar_gate2 = AssetBaseCfg(
        prim_path="/World/Obstacles/PillarGate2",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(11.0, 7.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(0.25, 0.25, 5.0),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.55, 0.55, 0.6), metallic=0.4, roughness=0.3
            ),
            collision_props=None,
            rigid_props=None,
            mass_props=None,
        ),
    )

    # Slender vertical pillar beside gate 3 / 4 corner
    pillar_corner = AssetBaseCfg(
        prim_path="/World/Obstacles/PillarCorner",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-6.5, -7.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(0.25, 0.25, 4.5),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.5, 0.4, 0.3), metallic=0.1, roughness=0.7
            ),
            collision_props=None,
            rigid_props=None,
            mass_props=None,
        ),
    )

    # Wide low wall running behind gate 3 – creates strong background texture
    wall_behind_3 = AssetBaseCfg(
        prim_path="/World/Obstacles/WallBehind3",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(10.0, -9.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(8.0, 0.3, 2.5),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.35, 0.32, 0.28), metallic=0.0, roughness=0.9
            ),
            collision_props=None,
            rigid_props=None,
            mass_props=None,
        ),
    )

    # Overhead gantry bar spanning the centre of the track
    gantry_bar = AssetBaseCfg(
        prim_path="/World/Obstacles/GantryBar",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(3.0, 0.0, 5.5)),
        spawn=sim_utils.CuboidCfg(
            size=(18.0, 0.18, 0.18),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.15, 0.15, 0.15), metallic=0.9, roughness=0.1
            ),
            collision_props=None,
            rigid_props=None,
            mass_props=None,
        ),
    )

    # Floating marker cube near gate 6 – bright red for high contrast
    marker_gate6 = AssetBaseCfg(
        prim_path="/World/Obstacles/MarkerGate6",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(6.5, 1.5, 3.8)),
        spawn=sim_utils.CuboidCfg(
            size=(0.6, 0.6, 0.6),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.85, 0.08, 0.08), metallic=0.0, roughness=0.5
            ),
            collision_props=None,
            rigid_props=None,
            mass_props=None,
        ),
    )

    # Floating marker cube near gate 7 – bright yellow
    marker_gate7 = AssetBaseCfg(
        prim_path="/World/Obstacles/MarkerGate7",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(1.5, 6.5, 3.2)),
        spawn=sim_utils.CuboidCfg(
            size=(0.6, 0.6, 0.6),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.95, 0.85, 0.05), metallic=0.0, roughness=0.5
            ),
            collision_props=None,
            rigid_props=None,
            mass_props=None,
        ),
    )

    # Large reflective sphere near track centre – creates lens-flare-like specular
    sphere_centre = AssetBaseCfg(
        prim_path="/World/Obstacles/SphereCentre",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(2.0, -2.0, 3.5)),
        spawn=sim_utils.SphereCfg(
            radius=0.5,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.7, 0.7, 0.75), metallic=0.95, roughness=0.05
            ),
            collision_props=None,
            rigid_props=None,
            mass_props=None,
        ),
    )

    # Smaller matte sphere near gate 1 start
    sphere_start = AssetBaseCfg(
        prim_path="/World/Obstacles/SphereStart",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-1.5, 1.5, 2.5)),
        spawn=sim_utils.SphereCfg(
            radius=0.35,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.1, 0.55, 0.9), metallic=0.0, roughness=0.8
            ),
            collision_props=None,
            rigid_props=None,
            mass_props=None,
        ),
    )

    # Vertical cylinder pole near gate 5 – adds thin occluder in FOV
    pole_gate5 = AssetBaseCfg(
        prim_path="/World/Obstacles/PoleGate5",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-3.5, -3.0, 0.0)),
        spawn=sim_utils.CylinderCfg(
            radius=0.12,
            height=4.0,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.2, 0.6, 0.2), metallic=0.2, roughness=0.6
            ),
            collision_props=None,
            rigid_props=None,
            mass_props=None,
        ),
    )

    # Wide flat platform on the ground – provides textured ground plane variation
    ground_platform = AssetBaseCfg(
        prim_path="/World/Obstacles/GroundPlatform",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(3.0, 0.0, -0.05)),
        spawn=sim_utils.CuboidCfg(
            size=(22.0, 16.0, 0.1),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.22, 0.20, 0.18), metallic=0.0, roughness=0.95
            ),
            collision_props=None,
            rigid_props=None,
            mass_props=None,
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

    # Stronger perturbations than base gatetest to induce more varied camera angles
    push_robot: EventTerm | None = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="interval",
        interval_range_s=(0.0, 0.15),
        params={
            "force_range": (-0.25, 0.25),
            "torque_range": (-0.1, 0.1),
        },
    )

    # Swap the dome-light HDRI texture every 20-60 sim-seconds.
    # Fires per-env but only env 0 triggers the actual USD write (one global
    # dome light is shared), so the render cost is a single attribute set.
    randomize_bg = EventTerm(
        func=mdp.randomize_dome_light_texture,
        mode="interval",
        interval_range_s=(20.0, 60.0),
        params={
            "light_prim_path": "/World/DomeLight",
            "texture_files": _BG_TEXTURES,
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
        func=mdp.flyaway, params={"command_name": "target", "distance": 20.0}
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
        # Disable IMU and Tiled Camera for RL training
        self.scene.imu = None
        self.scene.tiled_camera = None

        # MDP settings
        self.observations.critic = None
        self.events.reset_base = None
        self.commands.target.randomise_start = True

        # general settings
        self.decimation = 4
        self.episode_length_s = 20
        # viewer settings
        self.viewer.eye = (-10.0, -10.0, 10.0)
        self.viewer.lookat = (0.0, 0.0, 0.0)
        # simulation settings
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
        # Disable IMU; keep camera active for data collection
        self.scene.imu = None

        # MDP settings
        self.observations.critic = None

        # Disable push robot events during play/data collection
        self.events.push_robot = None

        # general settings
        self.decimation = 4
        self.episode_length_s = 20
        # viewer settings
        self.viewer.eye = (-10.0, -10.0, 10.0)
        self.viewer.lookat = (0.0, 0.0, 0.0)
        # simulation settings
        self.sim.dt = 1 / 400
        self.sim.render_interval = self.decimation
        self.scene_bg = "c1"
