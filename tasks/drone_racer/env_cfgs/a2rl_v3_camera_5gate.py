# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""A2RL 5-gate camera track (variant 3).

Same gate layout as v2, intended for camera-based policy training.

.. note::
    Camera and IMU sensors are currently disabled in ``__post_init__``.
    Enable them when camera-based policy training is ready.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCollectionCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, ImuCfg, TiledCameraCfg
from isaaclab.utils import configclass

from .base_track import (
    ActionsCfg,
    CommandsCfg,
    EventCfg,
    ObservationsCfg,
    RewardsCfg,
    TerminationsCfg,
    _common_post_init,
    build_scene_cfg,
)

from assets.seven_in_drone import SEVEN_IN_DRONE  # isort:skip

_TRACK, _ROBOT_POS, _META = build_scene_cfg("a2rl_v3_camera_5gate.yaml")


@configclass
class DroneRacerSceneCfg(InteractiveSceneCfg):
    """Scene for the A2RL 5-gate camera track."""

    ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
    track: RigidObjectCollectionCfg = _TRACK
    robot: ArticulationCfg = SEVEN_IN_DRONE.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=SEVEN_IN_DRONE.init_state.replace(pos=_ROBOT_POS),
    )
    collision_sensor: ContactSensorCfg = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", debug_vis=True)
    imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/body", debug_vis=False)
    tiled_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/body/camera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.14, 0.0, 0.05), rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
        data_types=["rgb"],
        spawn=sim_utils.FisheyeCameraCfg(),
        width=1000,
        height=1000,
    )
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )


@configclass
class DroneRacerEnvCfg(ManagerBasedRLEnvCfg):
    """Training configuration for the A2RL 5-gate camera track."""

    scene: DroneRacerSceneCfg = DroneRacerSceneCfg(num_envs=4096, env_spacing=0.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        _common_post_init(self, track_meta=_META)


@configclass
class DroneRacerEnvCfg_PLAY(ManagerBasedRLEnvCfg):
    """Evaluation configuration for the A2RL 5-gate camera track."""

    scene: DroneRacerSceneCfg = DroneRacerSceneCfg(num_envs=4096, env_spacing=0.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        _common_post_init(self, is_play=True, track_meta=_META)
