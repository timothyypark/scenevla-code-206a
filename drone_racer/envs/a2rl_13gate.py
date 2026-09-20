# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""A2RL v6 13-gate track (rohan f1203e0) on the 106B-ported MDP.

Same recipe as :mod:`dronerace_13gate` — track-agnostic 106B observation /
action / reward / termination components plus the plant fix — but on the
rebuilt-gate A2RL layout (``tracks/a2rl_v6_13gate.yaml``) and the "a2rl"
vehicle spec, so the A2RL line tunes independently of the AIGP one.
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

_TRACK, _ROBOT_POS, _META = build_scene_cfg("a2rl_v6_13gate.yaml")


@configclass
class DroneRacerSceneA2RL13Cfg(InteractiveSceneCfg):
    """Scene for the A2RL v6 13-gate track."""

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


def _post_init_a2rl_13gate(cfg: ManagerBasedRLEnvCfg, *, is_play: bool) -> None:
    # Reuse the 106B plant fix, CTBR timing, DR wiring, obs corruption toggle.
    q1._post_init_106b(cfg, is_play=is_play)
    # A2RL vehicle line (separate from "aigp" even while numerically identical
    # today — system-id's plant.yaml re-centers only the AIGP spec).
    cfg.events.set_body_physics.params = {"spec_name": "a2rl"}
    # Rebuilt A2RL gate (gate_a2rl_rebuilt.usd): prim origin at frame bottom,
    # opening centre +1.35 m. Pass/keypoint geometry comes from the track YAML
    # (inner halves 0.75, outer halves 1.35 — measured, audit F3).
    cfg.commands.target.gate_center_z_offset = 1.35
    cfg.commands.target.loop_track = True
    cfg.commands.target.gate_size = _META["gate_size"]
    for key, val in _META["gate_geometry"].items():
        setattr(cfg.commands.target, key, val)
    # Gate 1 world yaw = 0 (opening normal +x) -> spawn facing +x (identity).
    cfg.scene.robot.init_state.rot = (1.0, 0.0, 0.0, 0.0)
    if not is_play:
        # The Q1 pad z jitter (-1.8, +2.5) was tuned for a 28.4 m pad; here the
        # spawn is 1.35 m AGL and would sample underground. Original DroneRace
        # used a +/-0.1 m z spread (DroneRace.yaml init_pos_spread).
        cfg.events.reset_base.params["pose_range"]["z"] = (-0.1, 0.1)
    cfg.episode_length_s = 40


@configclass
class DroneRacerEnvCfg_A2RL13(ManagerBasedRLEnvCfg):
    """Training config on the A2RL v6 13-gate track ("a2rl" vehicle)."""

    scene: DroneRacerSceneA2RL13Cfg = DroneRacerSceneA2RL13Cfg(num_envs=4096, env_spacing=0.0)
    observations: q1.ObservationsCfg = q1.ObservationsCfg()
    actions: q1.ActionsCfg = q1.ActionsCfg()
    commands: q1.CommandsCfg = q1.CommandsCfg()
    events: q1.EventCfg = q1.EventCfg()
    rewards: q1.RewardsCfg = q1.RewardsCfg()
    terminations: q1.TerminationsCfg = q1.TerminationsCfg()

    def __post_init__(self) -> None:
        _post_init_a2rl_13gate(self, is_play=False)


@configclass
class DroneRacerEnvCfg_A2RL13_PLAY(ManagerBasedRLEnvCfg):
    """Eval config on the A2RL v6 13-gate track."""

    scene: DroneRacerSceneA2RL13Cfg = DroneRacerSceneA2RL13Cfg(num_envs=4096, env_spacing=0.0)
    observations: q1.ObservationsCfg = q1.ObservationsCfg()
    actions: q1.ActionsCfg = q1.ActionsCfg()
    commands: q1.CommandsCfg = q1.CommandsCfg()
    events: q1.EventCfg = q1.EventCfg()
    rewards: q1.RewardsCfg = q1.RewardsCfg()
    terminations: q1.TerminationsCfg = q1.TerminationsCfg()

    def __post_init__(self) -> None:
        _post_init_a2rl_13gate(self, is_play=True)
