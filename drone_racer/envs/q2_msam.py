# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Q2 track from the MegaSaM reconstruction of 10 complete laps.

Same MDP as :mod:`q2_16gate` — only the gate geometry differs — so this is the
A/B against the cakeflight map the Q2 line trains on today
(``tracks/q2_17gate_msam.yaml`` vs ``tracks/q2_16gate.yaml``).

Why it exists: ten independently reconstructed laps agree on gate positions to
~1.3 m, and all ten disagree with the cakeflight map by 7.4 m mean. Two metric
anchors resting on different physics — the 2.7 m gate through the pilot's PnP
(5.80 m/unit, pooled over ~3k ranges) and IMU gravity (5.66) — agree with each
other to ~2% and put that map ~18% oversized, which is what the growing
per-gate error along the course indicates.

Which map is actually right is not settled by agreement alone: ten runs of one
method share whatever bias the method has. Train both and compare gate-pass
rates; that is what this task is for.
"""

from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCollectionCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
import isaaclab.sim as sim_utils

from ..tracks import build_scene_cfg
from . import q2_16gate as q2
from . import qualifier1_106b as q1
from drone_racer.assets.seven_in_drone import SEVEN_IN_DRONE  # isort:skip

_TRACK, _ROBOT_POS, _META = build_scene_cfg("q2_17gate_msam.yaml")


@configclass
class DroneRacerSceneQ2MsamCfg(InteractiveSceneCfg):
    """Q2 scene on the MegaSaM gate map (Station 22 slab carried over)."""

    ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
    track: RigidObjectCollectionCfg = _TRACK
    robot: ArticulationCfg = SEVEN_IN_DRONE.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=SEVEN_IN_DRONE.init_state.replace(pos=_ROBOT_POS),
    )
    # Same Station 22 slab as the cakeflight scene (triangulated from r003);
    # restated rather than referenced because @configclass turns these into
    # dataclass fields, which are not readable off the class.
    station22 = AssetBaseCfg(
        prim_path="/World/Station22",
        spawn=sim_utils.CuboidCfg(
            size=(3.0, 0.5, 22.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.12, 0.12, 0.12)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(4.53, 27.14, 11.0), rot=(0.9902, 0.0, 0.0, -0.1395)),
    )
    collision_sensor: ContactSensorCfg = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", debug_vis=True)
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )


@configclass
class DroneRacerEnvCfg_Q2_MSAM(ManagerBasedRLEnvCfg):
    """Training config on the MegaSaM Q2 map (state teacher)."""

    scene: DroneRacerSceneQ2MsamCfg = DroneRacerSceneQ2MsamCfg(num_envs=4096, env_spacing=0.0)
    observations: q1.ObservationsCfg = q1.ObservationsCfg()
    actions: q1.ActionsCfg = q1.ActionsCfg()
    commands: q1.CommandsCfg = q1.CommandsCfg()
    events: q1.EventCfg = q1.EventCfg()
    rewards: q1.RewardsCfg = q1.RewardsCfg()
    terminations: q1.TerminationsCfg = q1.TerminationsCfg()

    def __post_init__(self) -> None:
        q2._post_init_q2(self, is_play=False)


@configclass
class DroneRacerEnvCfg_Q2_MSAM_PLAY(DroneRacerEnvCfg_Q2_MSAM):
    """Eval config on the MegaSaM Q2 map."""

    def __post_init__(self) -> None:
        q2._post_init_q2(self, is_play=True)
