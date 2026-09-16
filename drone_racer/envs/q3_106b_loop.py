# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""106B 13-gate winding loop, flown with the Q2 task (image corners, AIGP plant).

``tracks/dronerace_13gate_loop.yaml`` is the course ``checkpoints/q1_policy.npz`` was trained on
(aigrand ``cfg/task/DroneRace.yaml``): ~20 m across, z 1-3 m, gate 13 == gate 1, and -- the reason
it is here -- gates 7/8 and 11/12 are VERTICALLY STACKED pairs crossed in opposite directions.
That is the physical qualifier's G0 turnaround, twice, on a course a policy has already completed.

The physical-course task (:mod:`.q3_physical`) dies at exactly that maneuver (E56: S0 passed in
1-8% of episodes, G0 upper in ~1%), so the open question is whether the maneuver is beyond our
observation and plant or only beyond our current recipe. Everything here except the track and its
gate geometry is the Q2 configuration, so the comparison is clean.
"""

from __future__ import annotations

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from .. import mdp
from ..tracks.track_generator import build_scene_cfg
from . import q2_16gate as q2
from .q2_live_perception import _apply_85c5605_plant, _apply_competition_plant

TRACK_YAML = "dronerace_13gate_loop.yaml"
TRACK, ROBOT_POS, TRACK_META = build_scene_cfg(TRACK_YAML)
GATE_HALF = 1.25        # a2rl 2.5 m gate: opening half-width and the pass window
OPENING_CENTRE_Z = 1.25  # prim origin is the frame bottom; the opening centre is 1.25 m above it


def _apply_loop_track(cfg) -> None:
    """Swap the Q2 course for the 106B 13-gate loop."""
    cfg.scene.track = TRACK
    cfg.scene.robot.init_state.pos = tuple(ROBOT_POS)
    # Gate 1 yaw = pi (opening normal -x), so the drone spawns facing -x.
    cfg.scene.robot.init_state.rot = (0.0, 0.0, 0.0, 1.0)
    t = cfg.commands.target
    t.gate_center_z_offset = OPENING_CENTRE_Z
    t.loop_track = True
    t.gate_size = GATE_HALF
    t.gate_inner_half_width = GATE_HALF
    t.gate_inner_half_height = GATE_HALF
    t.gate_outer_half_width = GATE_HALF
    t.gate_outer_half_height = GATE_HALF
    cfg.episode_length_s = float(TRACK_META.get("episode_length_s") or 40.0)
    # Soft speed cap, OFF by default: env.rewards.speed_cap.weight=-0.5 (params.cap_mps sets the cap).
    cfg.rewards.speed_cap = RewTerm(func=mdp.speed_over_cap, weight=0.0, params={"cap_mps": 6.0})


@configclass
class DroneRacerEnvCfg_Q3Loop(q2.DroneRacerEnvCfg_Q2):
    """Training: Q2 scaffolding (gate-lineup starts + self replay buffer) on the 13-gate loop."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_85c5605_plant(self)
        _apply_loop_track(self)


@configclass
class DroneRacerEnvCfg_Q3Loop_PLAY(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Eval / fine-tune: pad start, analytic corners, 85c5605 plant."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_85c5605_plant(self)
        _apply_loop_track(self)


@configclass
class DroneRacerEnvCfg_Q3LoopComp_PLAY(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Eval / fine-tune on the COMPETITION plant."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_competition_plant(self)
        _apply_loop_track(self)
