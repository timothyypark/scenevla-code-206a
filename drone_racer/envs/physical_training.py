# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Physical Archer B2 training candidate on the primary-source handoff course.

Airborne handoff, measured body, recorded RC profile, frozen physical response,
paired camera calibration, and ideal detector/state estimator. Competition
plant, camera, detector statistics, and checkpoints are deliberately separate.
"""

import math
from dataclasses import replace

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from drone_racer import mdp
from drone_racer.assets.archer_b2 import ARCHER_B2
from drone_racer.envs.physical_handoff import CONTRACT, INITIAL_POSITION, TRACK
from drone_racer.mdp.physical_actions import PhysicalRateActionCfg
from drone_racer.mdp.physical_observations import PhysicalObservations


@configclass
class PhysicalSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
    track = TRACK
    robot = replace(
        ARCHER_B2,
        init_state=replace(
            ARCHER_B2.init_state,
            pos=INITIAL_POSITION,
            rot=(
                math.cos(CONTRACT["finish_line"][2] / 2),
                0.0,
                0.0,
                math.sin(CONTRACT["finish_line"][2] / 2),
            ),
        ),
    )
    collision_sensor = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/body",
        history_length=10,
        update_period=0.002,
    )
    light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=1500)
    )


@configclass
class PhysicalActionsCfg:
    control_action = PhysicalRateActionCfg()


@configclass
class PhysicalCommandsCfg:
    target = mdp.GateTargetingCommandCfg(
        asset_name="robot",
        track_name="track",
        resampling_time_range=(1e9, 1e9),
        gate_size=1.5,
        gate_center_z_offset=1.35,
        gate_inner_half_width=0.75,
        gate_inner_half_height=0.75,
        gate_outer_half_width=1.35,
        gate_outer_half_height=1.35,
        course_stations=CONTRACT["course_stations"],
        gate_alternatives=tuple(tuple(pair) for pair in CONTRACT["gate_alternatives"]),
        loop_track=True,
        laps_to_complete=CONTRACT["laps_to_complete"],
        finish_line=tuple(CONTRACT["finish_line"]),
        randomise_start=True,
        gate_lineup_distance=2.5,
        pad_start_frac=0.25,
        replay_buffer_frac=0.0,
        rail_json=None,
        reset_pose_range={
            "x": (-0.3, 0.3),
            "y": (-0.2, 0.2),
            "z": (-0.15, 0.15),
            "roll": (-0.05, 0.05),
            "pitch": (-0.05, 0.05),
            "yaw": (-0.15, 0.15),
        },
        reset_velocity_range={
            "x": (-0.1, 0.1),
            "y": (-0.1, 0.1),
            "z": (-0.1, 0.1),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        },
        debug_vis=False,
    )


@configclass
class PhysicalObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # Isaac accepts ManagerTermBase classes; the upstream annotation lists
        # only an already-instantiated callable.
        physical = ObsTerm(func=PhysicalObservations, params={"timing_role": "clean"})  # ty: ignore[invalid-argument-type]

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        pose_in_gate = ObsTerm(func=mdp.root_pose_g, params={"command_name": "target"})
        next_gate = ObsTerm(
            func=mdp.next_gate_pose_g, params={"command_name": "target"}
        )
        velocity = ObsTerm(func=mdp.root_lin_vel_b)
        rate = ObsTerm(func=mdp.root_ang_vel_b)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class PhysicalEventsCfg:
    reset_robot = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {}, "velocity_range": {}},
    )


@configclass
class PhysicalRewardsCfg:
    # Isaac integrates reward weights over step_dt=0.02. Event/progress weights
    # below are scaled to preserve the stated per-event/per-metre rewards.
    progress = RewTerm(
        func=mdp.progress_side_routed,
        weight=2.0 / 0.02,
        params={"command_name": "target", "drone_half_width": 0.243},
    )
    gate = RewTerm(
        func=mdp.gate_passed_flat, weight=10.0 / 0.02, params={"command_name": "target"}
    )
    crash = RewTerm(
        func=mdp.is_terminated_term,  # ty: ignore[invalid-argument-type]
        weight=-20.0 / 0.02,
        params={"term_keys": ["contact", "floor", "tilt", "flyaway"]},
    )
    stalled = RewTerm(
        func=mdp.is_terminated_term,  # ty: ignore[invalid-argument-type]
        weight=-5.0 / 0.02,
        params={"term_keys": ["stalled"]},
    )
    living = RewTerm(func=mdp.is_alive, weight=-0.05)
    bounds = RewTerm(func=mdp.action_bound_violation, weight=-0.1)


@configclass
class PhysicalTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"threshold": 0.1, "sensor_cfg": SceneEntityCfg("collision_sensor")},
    )
    floor = DoneTerm(func=mdp.below_floor, params={"minimum_height": 0.25})
    tilt = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": math.radians(75)})
    flyaway = DoneTerm(
        func=mdp.flyaway, params={"distance": 40.0, "command_name": "target"}
    )
    stalled = DoneTerm(
        func=mdp.stalled,  # ty: ignore[invalid-argument-type]
        params={
            "command_name": "target",
            "no_progress_steps": 250,
            "progress_eps": 0.05,
        },
    )
    complete = DoneTerm(func=mdp.track_complete, params={"command_name": "target"})


@configclass
class PhysicalTrainingEnvCfg(ManagerBasedRLEnvCfg):
    scene: PhysicalSceneCfg = PhysicalSceneCfg(num_envs=1024, env_spacing=80.0)
    actions: PhysicalActionsCfg = PhysicalActionsCfg()
    commands: PhysicalCommandsCfg = PhysicalCommandsCfg()
    observations: PhysicalObservationsCfg = PhysicalObservationsCfg()
    events: PhysicalEventsCfg = PhysicalEventsCfg()
    rewards: PhysicalRewardsCfg = PhysicalRewardsCfg()
    terminations: PhysicalTerminationsCfg = PhysicalTerminationsCfg()

    def __post_init__(self) -> None:
        self.decimation = 10
        self.sim.dt = 0.002
        self.sim.gravity = (0.0, 0.0, -9.80665)
        self.sim.render_interval = self.decimation
        self.episode_length_s = 90.0


@configclass
class PhysicalTrainingDREnvCfg(PhysicalTrainingEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions.control_action.domain_randomization = True
        self.observations.policy.physical.params["timing_role"] = "train"


@configclass
class PhysicalEvaluationEnvCfg(PhysicalTrainingEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.commands.target.gate_lineup_distance = None
        self.commands.target.randomise_start = None
        self.commands.target.pad_start_frac = 0.0
