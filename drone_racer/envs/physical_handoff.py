# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Primary-source physical course for geometry and scoring qualification.

The inherited Q2 control plant is retained only for geometry diagnostics here.
It is not a calibrated Archer B2 plant and must not be promoted as one.
"""

import math
from pathlib import Path

import yaml
from isaaclab.utils import configclass

from ..tracks.track_generator import build_scene_cfg
from .q2_16gate import DroneRacerEnvCfg_Q2_PLAY

TRACK_NAME = "aigp_handoff.yaml"
TRACK, INITIAL_POSITION, METADATA = build_scene_cfg(TRACK_NAME)
CONTRACT = yaml.safe_load(
    (Path(__file__).parents[1] / "tracks" / TRACK_NAME).read_text()
)


@configclass
class PhysicalCourseGeometryCfg(DroneRacerEnvCfg_Q2_PLAY):
    """Fixed primary-source course, two laps, either opening at the stack."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.track = TRACK
        self.scene.robot.init_state.pos = INITIAL_POSITION
        yaw = CONTRACT["finish_line"][2]
        self.scene.robot.init_state.rot = (
            math.cos(yaw / 2),
            0.0,
            0.0,
            math.sin(yaw / 2),
        )
        self.episode_length_s = 90.0
        target = self.commands.target
        target.gate_center_z_offset = 1.35
        target.gate_inner_half_width = target.gate_inner_half_height = 0.75
        target.gate_outer_half_width = target.gate_outer_half_height = 1.35
        target.course_stations = CONTRACT["course_stations"]
        target.gate_alternatives = tuple(
            tuple(pair) for pair in CONTRACT["gate_alternatives"]
        )
        target.loop_track = True
        target.laps_to_complete = CONTRACT["laps_to_complete"]
        target.finish_line = tuple(CONTRACT["finish_line"])
        target.randomise_start = None
        target.gate_lineup_distance = None
        target.replay_buffer_frac = 0.0
        target.rail_json = None
        target.record_fpv = False
