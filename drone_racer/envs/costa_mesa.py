"""Costa Mesa diagnostic Isaac task using Rohan's adapted reward and Alex's plant.

Learning rollouts remain on actual Betaflight; this task verifies geometry,
reward parity and Richik's scene components with PhysX on the same course.
"""

import math
from typing import Any

import torch
import yaml
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat

from drone_racer.envs.physical_training import (
    PhysicalActionsCfg,
    PhysicalCommandsCfg,
    PhysicalEventsCfg,
    PhysicalObservationsCfg,
    PhysicalSceneCfg,
    PhysicalTerminationsCfg,
)
from drone_racer.randomization.presets import attach_scene_randomization
from maps.course import TRACK as TRACK_PATH
from maps.crossing import opening_crossing
from maps.track_generator import build_scene_cfg
from train.rewards import reward_terms


def costa_mesa_reward(env: Any) -> torch.Tensor:
    """Score the current interval before command advancement, exactly once."""
    command = env.command_manager.get_term("target")
    robot = env.scene["robot"]
    indices = command.next_gate_idx.long()
    ids = torch.arange(env.num_envs, device=env.device)
    target = command.track.data.object_link_pos_w[ids, indices].clone()
    target[:, 2] += command.cfg.gate_center_z_offset
    rotation = matrix_from_quat(command.track.data.object_quat_w[ids, indices])
    previous = command.previous_pos
    state = robot.data.root_state_w
    before = torch.einsum("bi,bij->bj", previous - target, rotation)
    after = torch.einsum("bi,bij->bj", state[:, :3] - target, rotation)
    half = torch.tensor(0.75, device=env.device)
    crossed, passed = opening_crossing(before, after, half, half)
    failed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in ("contact", "floor", "tilt", "flyaway", "stalled"):
        failed |= env.termination_manager.get_term(name)
    alive = ~failed & ~env.termination_manager.get_term("complete")
    terms = reward_terms(
        previous,
        state,
        target,
        rotation,
        passed,
        crossed & ~passed,
        failed,
        alive,
        env.action_manager.action,
        env.step_dt,
    )
    env.extras["rohan_reward_terms"] = terms
    # RewardManager multiplies by dt; the shared function already integrated it.
    return torch.stack(tuple(terms.values())).sum(0) / env.step_dt


@configclass
class CostaMesaRewardsCfg:
    race = RewardTermCfg(func=costa_mesa_reward, weight=1.0)


@configclass
class CostaMesaEnvCfg(ManagerBasedRLEnvCfg):
    scene: PhysicalSceneCfg = PhysicalSceneCfg(num_envs=16, env_spacing=80.0)
    actions: PhysicalActionsCfg = PhysicalActionsCfg()
    commands: PhysicalCommandsCfg = PhysicalCommandsCfg()
    observations: PhysicalObservationsCfg = PhysicalObservationsCfg()
    events: PhysicalEventsCfg = PhysicalEventsCfg()
    rewards: CostaMesaRewardsCfg = CostaMesaRewardsCfg()
    terminations: PhysicalTerminationsCfg = PhysicalTerminationsCfg()

    def __post_init__(self) -> None:
        self.decimation = 10
        self.sim.dt = 0.002
        self.sim.gravity = (0.0, 0.0, -9.81)
        self.sim.render_interval = self.decimation
        contract = yaml.safe_load(TRACK_PATH.read_text())
        self.scene.track, position, _ = build_scene_cfg(TRACK_PATH.name)
        self.scene.robot.init_state.pos = tuple(position)
        yaw = math.radians(contract["robot_init_yaw_deg"])
        self.scene.robot.init_state.rot = (
            math.cos(yaw / 2),
            0.0,
            0.0,
            math.sin(yaw / 2),
        )
        target = self.commands.target
        target.course_stations = 24
        target.gate_alternatives = ()
        target.loop_track = False
        target.laps_to_complete = 0
        target.finish_line = ()
        target.randomise_start = None
        target.gate_lineup_distance = None
        target.pad_start_frac = 0.0
        self.episode_length_s = 120.0
        attach_scene_randomization(self)
