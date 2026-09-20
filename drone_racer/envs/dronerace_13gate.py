# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""13-gate winding LOOP — the track q1_policy.npz was actually trained on.

Ported from aigrand ``cfg/task/DroneRace.yaml`` (13 gates, gate 13 == gate 1
loop closure; gates 7/8 and 11/12 stacked). Reuses the track-agnostic 106B
observation/action/reward/termination components and the verified plant fix
(``set_body_physics``); swaps in the 13-gate scene and enables ``loop_track``.
Use the PLAY variant to confirm the trained policy chains all gates.
"""

from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCollectionCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
import isaaclab.sim as sim_utils

from ..tracks.track_generator import build_scene_cfg
from . import qualifier1_106b as q1
from drone_racer.assets.seven_in_drone import SEVEN_IN_DRONE  # isort:skip

_TRACK, _ROBOT_POS, _META = build_scene_cfg("dronerace_13gate_loop.yaml")


@configclass
class DroneRacerScene13Cfg(InteractiveSceneCfg):
    """Scene for the 13-gate loop track."""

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


def _post_init_13gate(cfg: ManagerBasedRLEnvCfg, *, is_play: bool) -> None:
    # Reuse the 106B plant fix, CTBR timing, DR wiring, obs corruption toggle.
    q1._post_init_106b(cfg, is_play=is_play)
    # 13-gate loop specifics. a2rl gate: prim origin at frame bottom, opening
    # center +1.25 m (its COM is NOT at the opening — anchoring at COM steered
    # the policy into the frame: 0 gates, immediate collisions).
    cfg.commands.target.gate_center_z_offset = 1.25
    cfg.commands.target.loop_track = True
    cfg.commands.target.gate_size = 1.25
    cfg.commands.target.gate_inner_half_width = 1.25
    cfg.commands.target.gate_inner_half_height = 1.25
    cfg.commands.target.gate_outer_half_width = 1.25
    cfg.commands.target.gate_outer_half_height = 1.25
    # Gate 1 yaw = pi (opening normal -x) -> spawn facing -x. quat(yaw=pi)=(0,0,0,1).
    cfg.scene.robot.init_state.rot = (0.0, 0.0, 0.0, 1.0)
    cfg.episode_length_s = 40


@configclass
class DroneRacerEnvCfg_13GATE(ManagerBasedRLEnvCfg):
    """Training config on the 13-gate loop (correct q1_policy track)."""

    scene: DroneRacerScene13Cfg = DroneRacerScene13Cfg(num_envs=4096, env_spacing=0.0)
    observations: q1.ObservationsCfg = q1.ObservationsCfg()
    actions: q1.ActionsCfg = q1.ActionsCfg()
    commands: q1.CommandsCfg = q1.CommandsCfg()
    events: q1.EventCfg = q1.EventCfg()
    rewards: q1.RewardsCfg = q1.RewardsCfg()
    terminations: q1.TerminationsCfg = q1.TerminationsCfg()

    def __post_init__(self) -> None:
        _post_init_13gate(self, is_play=False)


@configclass
class DroneRacerEnvCfg_13GATE_PLAY(ManagerBasedRLEnvCfg):
    """Eval config on the 13-gate loop."""

    scene: DroneRacerScene13Cfg = DroneRacerScene13Cfg(num_envs=4096, env_spacing=0.0)
    observations: q1.ObservationsCfg = q1.ObservationsCfg()
    actions: q1.ActionsCfg = q1.ActionsCfg()
    commands: q1.CommandsCfg = q1.CommandsCfg()
    events: q1.EventCfg = q1.EventCfg()
    rewards: q1.RewardsCfg = q1.RewardsCfg()
    terminations: q1.TerminationsCfg = q1.TerminationsCfg()

    def __post_init__(self) -> None:
        _post_init_13gate(self, is_play=True)
