# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""MDP reward functions for drone racing.

Provides reward terms based on position error, gate progress, gate passage,
heading alignment, and angular velocity penalties.

Perf notes:
- All reward functions use batched PyTorch tensor ops (no Python loops over envs).
- torch.jit.script is not applied because these functions access env/asset
  Python objects that are not scriptable. The torch ops themselves are already
  fused GPU kernels.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import RigidObject
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def progress(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Frame-to-frame progress toward the target gate.

    Positive when the drone moves closer to the gate between consecutive
    steps, negative when it moves away. Computed as the difference in
    L2 distance: ``prev_distance - current_distance``.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Signed distance delta per environment (m). Shape: ``(num_envs,)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]

    target_pos = env.command_manager.get_term(command_name).command[:, :3]
    previous_pos = env.command_manager.get_term(command_name).previous_pos
    current_pos = asset.data.root_pos_w

    prev_distance = torch.norm(previous_pos - target_pos, dim=1)
    current_distance = torch.norm(current_pos - target_pos, dim=1)

    return prev_distance - current_distance


def gate_passed(
    env: ManagerBasedRLEnv,
    command_name: str | None = None,
) -> torch.Tensor:
    """Discrete reward/penalty for gate passage events.

    Returns +1 when the drone passes through the gate correctly, -1 when
    it crosses the gate plane but misses the opening, and 0 otherwise.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term tracking gate passage state.

    Returns:
        Reward signal in {-1, 0, +1} per environment. Shape: ``(num_envs,)``.
    """
    missed = (-1.0) * env.command_manager.get_term(command_name).gate_missed
    passed = (1.0) * env.command_manager.get_term(command_name).gate_passed
    return missed + passed


def lookat_next_gate(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Exponential heading alignment reward toward the next gate.

    Computes the angle between the drone's body x-axis (forward direction)
    and the vector pointing to the next gate, then returns
    ``exp(-angle / std)`` so that perfect alignment yields 1.0.

    Args:
        env: The RL environment instance.
        std: Decay rate (radians) for the exponential shaping.
        command_name: Name of the command term providing the target gate pose.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Heading reward in (0, 1] per environment. Shape: ``(num_envs,)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]

    drone_pos = asset.data.root_pos_w
    drone_att = asset.data.root_quat_w
    next_gate_pos = env.command_manager.get_term(command_name).command[:, :3]

    vec_to_gate = math_utils.normalize(next_gate_pos - drone_pos)
    # Perf note: expand() is a zero-copy view, so re-creating the base tensor
    # each call costs only the torch.tensor() kernel launch (~0.5us on GPU).
    # Caching would save that but adds state management complexity — not worth it
    # since the quat_apply and normalize dominate at ~5-10us each.
    x_axis = torch.tensor([1.0, 0.0, 0.0], device=asset.device).expand(env.num_envs, 3)
    drone_x_axis = math_utils.normalize(math_utils.quat_apply(drone_att, x_axis))

    dot = (drone_x_axis * vec_to_gate).sum(dim=1).clamp(-1.0, 1.0)
    angle = torch.acos(dot)
    return torch.exp(-angle / std)


def ang_vel_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Squared L2 penalty on body-frame angular velocity.

    Penalises excessive rotation rates to encourage smoother flight.

    Args:
        env: The RL environment instance.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Sum of squared angular velocity components per env. Shape: ``(num_envs,)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b), dim=1)


# ---------------------------------------------------------------------------
# 106B-ported reward terms (AI Grand Prix Q1 shaping)
#
# These reproduce, term for term, the reward that trained the winning Q1
# policy. Source of truth (deep audit 2026-07-21): repo
# aigp-isaacsim-training-code-q1, branch origin/aigrand @ 0c92ef6 —
# cfg/task/DroneRaceQ1.yaml scales + drone_race.py:1931-1939/1999-2006
# (NOT the older main-branch drone_race.py, whose legacy scales differ:
# upright 0.02, plain-cos alignment 0.1, crash 1.5).
#   progress (clamped, potential-based) + gate passage scaled by gate index
#   + upright + spin penalty + effort penalty
#   + closing-speed-gated alignment + backtrack penalty
#   + crash/stall penalties (via is_terminated weights on the corresponding
#   termination terms).
# All 106B terms are raw per-100Hz-step values (no dt multiplication there);
# the env cfg divides each weight by step_dt to cancel IsaacLab's
# ``weight * value * dt`` integration.
# ---------------------------------------------------------------------------


def progress_clamped(
    env: ManagerBasedRLEnv,
    command_name: str,
    clamp: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Frame-to-frame progress toward the target gate, clamped to ``±clamp``.

    106B: ``2.0 * clamp(prev_dist - dist, ±1)`` (aigrand:drone_race.py:1802-1803).
    The clamp bounds the reward spike when the target gate switches after a
    passage; both distances are measured to the CURRENT target, matching the
    106B re-anchor of ``prev_dist`` to the new gate on target switch
    (``distance_after``), so no pass-spike leaks in.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_term(command_name)
    target_pos = cmd.command[:, :3]
    prev_distance = torch.norm(cmd.previous_pos - target_pos, dim=1)
    current_distance = torch.norm(asset.data.root_pos_w - target_pos, dim=1)
    return (prev_distance - current_distance).clamp(-clamp, clamp)


def gate_passed_scaled(
    env: ManagerBasedRLEnv,
    command_name: str,
) -> torch.Tensor:
    """Gate-passage bonus scaled by the 1-indexed count of gates passed.

    Later gates pay more, so finishing the track is strictly the
    highest-reward event; the final gate of a 6-gate track pays 6x the base
    bonus. Matches 106B ``gate_idx_for_bonus = clamp_min(gate_indices +
    track_completed, 1)`` (aigrand:drone_race.py:1820-1827) — this command's
    ``gates_passed_count`` is incremented before rewards run, so it equals the
    same 1-indexed count on the passing step.
    """
    cmd = env.command_manager.get_term(command_name)
    passed = cmd.gate_passed.float()
    return passed * cmd.gates_passed_count.float().clamp_min(1.0)


def gate_missed_penalty(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """1.0 on the step the drone crosses the target gate's plane but MISSES the opening.

    In the winning 106B recipe misses are DIAGNOSTICS ONLY — never reward,
    never terminal (aigrand:drone_race.py:1985-1997; DroneRaceQ1.yaml comment
    "Misses are diagnostics") — so the env cfg keeps this at weight 0.0 for
    logging. A negative weight would close the progress-farming escape hatch
    of blowing past the plane outside the 1.5 m opening, but measured runs
    (2026-07 fine-tunes) show it instead pushes PPO away from gates entirely.
    """
    return env.command_manager.get_term(command_name).gate_missed.float()


def upright(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Uprightness shaping: ``up_z + 1`` in ``[0, 2]``.

    106B ``reward_up`` (aigrand:drone_race.py:1830-1833); the winning scale is
    0.01 per DroneRaceQ1.yaml ``reward_upright_scale`` (0.02 is main-branch
    legacy).
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    rotmat = math_utils.matrix_from_quat(asset.data.root_quat_w)
    return rotmat[:, 2, 2] + 1.0


def ang_vel_l2_clamped(
    env: ManagerBasedRLEnv,
    clamp: float = 20.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Squared angular velocity, clamped.

    106B ``reward_spin = -0.005 * clamp_max(sum(w_i^2), 20)``
    (aigrand:drone_race.py:1835-1836). Body vs world frame is immaterial —
    the squared norm is rotation-invariant.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b), dim=1).clamp_max(clamp)


def action_effort_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Mean squared last applied action over the 4 dims.

    106B ``reward_effort = -0.005 * mean(action^2)`` (aigrand:drone_race.py:1839).
    """
    return env.action_manager.action.square().mean(dim=-1)


def action_bound_violation(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Discourage latent actions from wasting authority in tanh saturation."""
    excess = (env.action_manager.action.abs() - 1.0).clamp_min(0.0)
    return excess.square().sum(dim=-1)


def alignment_cos(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Plain heading alignment: ``cos(fwd, dir_to_gate).clamp_min(0)``.

    This is the pre-Q1 main-branch legacy shaping (scale 0.1, no speed gate).
    The winning Q1 run did NOT use it — it used :func:`alignment_speed_gated`
    at 0.05 (aigrand:drone_race.py:1854-1865). Kept as a clearly named
    alternative for ablations; it is farmable by hovering aligned in place.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    target_pos = env.command_manager.get_term(command_name).command[:, :3]

    gate_dir = math_utils.normalize(target_pos - asset.data.root_pos_w)
    x_axis = torch.tensor([1.0, 0.0, 0.0], device=asset.device).expand(env.num_envs, 3)
    fwd = math_utils.normalize(math_utils.quat_apply(asset.data.root_quat_w, x_axis))
    return (fwd * gate_dir).sum(dim=1).clamp(-1.0, 1.0).clamp_min(0.0)


def alignment_speed_gated(
    env: ManagerBasedRLEnv,
    command_name: str,
    speed_gate: float = 2.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Heading alignment toward the gate, gated on closing speed (106B verbatim).

    Pays ``cos(angle).clamp_min(0)`` ramped linearly from 0 at standstill to
    full at ``speed_gate`` m/s of closing speed — hovering aligned pays
    nothing (the farmable local optimum :func:`alignment_cos` suffers from).
    Matches aigrand:drone_race.py:1854-1865: closing speed is the ±1 m-clamped
    per-step distance delta over dt (the same clamped delta the progress term
    uses), and the ramp is ``clamp(closing_speed / speed_gate, 0, 1)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_term(command_name)
    target_pos = cmd.command[:, :3]

    prev_distance = torch.norm(cmd.previous_pos - target_pos, dim=1)
    current_distance = torch.norm(asset.data.root_pos_w - target_pos, dim=1)
    closing_speed = (prev_distance - current_distance).clamp(-1.0, 1.0) / env.step_dt
    ramp = (closing_speed / speed_gate).clamp(0.0, 1.0)
    return alignment_cos(env, command_name, asset_cfg) * ramp


def backtrack_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    behind_eps: float = 0.05,
    half_width: float = 0.75,
    half_height: float = 0.75,
) -> torch.Tensor:
    """1.0 while loitering in the back-side opening column of the previous gate.

    Punishes the overshoot → U-turn → re-cross pattern. 106B
    ``reward_backtrack_penalty = -0.5`` per step while behind the
    previously-passed gate's plane by more than ``behind_eps`` inside its
    0.75 m inner-opening column (aigrand:drone_race.py:1872-1895). Only active
    once at least one gate has been passed this episode — where the 106B
    ``clamp_min(0)`` previous-gate index and this ``(idx - 1) % G`` differ
    (no gate passed yet), the ``has_passed`` gate zeroes both.
    """
    cmd = env.command_manager.get_term(command_name)
    track = cmd.track
    env_ids = cmd.env_ids

    prev_idx = (cmd.next_gate_idx - 1) % cmd.num_gates
    prev_gate_pos = cmd._gate_center_w(track.data.object_link_pos_w[env_ids, prev_idx])
    prev_gate_quat = track.data.object_quat_w[env_ids, prev_idx]

    drone_pos = cmd.robot.data.root_pos_w
    rel = math_utils.quat_apply(
        math_utils.quat_inv(prev_gate_quat), drone_pos - prev_gate_pos
    )

    has_passed = cmd.gates_passed_count > 0
    behind = rel[:, 0] < -behind_eps
    in_column = (rel[:, 1].abs() < half_width) & (rel[:, 2].abs() < half_height)
    return (has_passed & behind & in_column).float()


# ---------------------------------------------------------------------------
# EECS106B-team1 reward terms
#
# The winning team1 run (airobotics-ucberkeley/EECS106B-team1,
# omni_drones/envs/drone_race/drone_race.py:1024-1146 + cfg/task/DroneRace.yaml)
# is not the 106B/aigrand scheme with different numbers -- three of its terms
# have no counterpart above, and those three are the ones this repo's Q2 runs
# were missing. Same per-step convention: the env cfg divides each weight by
# step_dt to cancel IsaacLab's ``weight * value * dt``.
# ---------------------------------------------------------------------------


def progress_side_routed(
    env: ManagerBasedRLEnv,
    command_name: str,
    approach_distance: float = 2.0,
    drone_half_width: float = 0.25,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Progress toward the gate, or toward a way AROUND it when past its plane.

    team1's progress term aims at the gate centre only while the drone is on
    the approach side. Once it is through or beyond the plane without a credit
    (gate-frame ``x > 0``), the target becomes a routing waypoint: one gate
    half-width clear of the frame laterally, ``approach_distance`` in front of
    the plane, on whichever side of the gate the drone is nearer. Distance to
    THAT is what progress pays for.

    This is the term that makes overshoots recoverable. Aiming a
    monotonically-decreasing-distance reward at the centre of a gate the drone
    has already sailed past pays it to fly back through the frame -- exactly
    the U-turn that :func:`backtrack_penalty` then has to tax. The routing
    point instead pays for the only legal recovery there is: get out to the
    side, get back in front, re-approach.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.
        approach_distance: How far in front of the gate plane the routing
            waypoint sits, in meters (team1: 2.0).
        drone_half_width: Half the drone's width, added to the gate's outer
            half-width so the waypoint clears the frame (team1: 0.25).
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Per-step distance closed on the routed target. Shape: ``(num_envs,)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_term(command_name)
    gate_pos, gate_quat = cmd.command[:, :3], cmd.command[:, 3:7]
    drone_pos = asset.data.root_pos_w

    local = math_utils.quat_apply(math_utils.quat_inv(gate_quat), drone_pos - gate_pos)
    lateral = cmd.cfg.gate_outer_half_width + drone_half_width
    # Both candidate waypoints, in the gate frame then in world.
    offsets = torch.tensor(
        [[-approach_distance, lateral, 0.0], [-approach_distance, -lateral, 0.0]],
        device=drone_pos.device,
    ).expand(env.num_envs, -1, -1)
    waypoints = gate_pos.unsqueeze(1) + math_utils.quat_apply(
        gate_quat.unsqueeze(1).expand(-1, 2, -1).reshape(-1, 4), offsets.reshape(-1, 3)
    ).reshape(env.num_envs, 2, 3)
    nearer = torch.norm(drone_pos.unsqueeze(1) - waypoints, dim=-1).argmin(dim=1)
    routing_point = waypoints[
        torch.arange(env.num_envs, device=drone_pos.device), nearer
    ]

    past_plane = (local[:, 0] > 0.0).unsqueeze(-1)
    target = torch.where(past_plane, routing_point, gate_pos)
    return torch.norm(cmd.previous_pos - target, dim=1) - torch.norm(
        drone_pos - target, dim=1
    )


def gate_passed_flat(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """1.0 on the step a gate is threaded, 0 otherwise — passes only.

    team1's ``gate_reward`` pays for passages and says nothing about misses;
    the cost of going around a gate is ``punishment_around_gate``, delivered
    once, inside :func:`worst_crash_penalty`'s max. Using the ±1
    :func:`gate_passed` here instead would charge a miss twice, at -50 from
    this term on top of the -30 from that one, which both overstates the cost
    and breaks the max-not-sum rule the crash penalties are built on.
    """
    return env.command_manager.get_term(command_name).gate_passed.float()


def inverted(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """``min(up_z, 0)``: zero while upright, down to -1 fully inverted.

    team1's uprightness term is ``clamp_max(up_z, 0.0)`` -- a penalty for being
    upside-down and nothing else. It is NOT :func:`upright`'s ``up_z + 1``,
    which pays a standing bonus for every level step; at team1's 0.007 scale
    that bonus would be worth more over a long episode than a gate, and paying
    to stay level is the reward shape that produces a hovering policy. Applied
    with a POSITIVE weight, since the value it returns is already negative.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    rotmat = math_utils.matrix_from_quat(asset.data.root_quat_w)
    return rotmat[:, 2, 2].clamp_max(0.0)


def worst_crash_penalty(
    env: ManagerBasedRLEnv,
    floor: float = 40.0,
    flyaway: float = 40.0,
    around_gate: float = 30.0,
    gate_crash: float = 20.0,
    backward: float = 20.0,
) -> torch.Tensor:
    """The single most expensive crash of the step, as a positive magnitude.

    team1 stacks its five crash punishments and takes the ``max``, not the sum
    (drone_race.py:1141-1146). The distinction is real: a drone that clips the
    frame on its way into the ground triggers both, and summing would make
    that compound failure cost 60 while either alone costs 40 -- a gradient
    that ranks ways of crashing rather than crashing against not crashing.
    Every crash costs what the worst part of it costs.

    Magnitudes are team1's ``punishment_*`` scales. Apply with a NEGATIVE
    weight. Reads the termination manager, which IsaacLab computes before
    rewards in the same step, so the flags are current.

    The around-gate cost is read from the COMMAND term, not the termination
    manager, because going around a gate is no longer terminal — it still costs,
    but it no longer ends the episode (see the Q2 TerminationsCfg).

    Args:
        env: The RL environment instance.
        floor: Cost of descending through the floor plane.
        flyaway: Cost of ending the episode too far from the target gate.
        around_gate: Cost of crossing the gate plane outside its opening.
        gate_crash: Cost of a contact collision.
        backward: Cost of crossing any gate plane in reverse.

    Returns:
        Penalty magnitude, ``0`` where nothing crashed. Shape: ``(num_envs,)``.
    """
    terminations = env.termination_manager
    return (
        torch.stack(
            [
                floor * terminations.get_term("floor").float(),
                flyaway * terminations.get_term("flyaway").float(),
                around_gate
                * env.command_manager.get_term("target").gate_missed.float(),
                gate_crash * terminations.get_term("collision").float(),
                backward * terminations.get_term("reverse_gate").float(),
            ]
        )
        .max(dim=0)
        .values
    )


def gate_in_camera(
    env: ManagerBasedRLEnv,
    command_name: str,
    gate_attr: str = "target_gate_inner_corners_w",
    tilt_deg: float = 20.0,
    fx: float = 320.0,
    fy: float = 320.0,
    cx: float = 320.0,
    cy: float = 180.0,
    width: int = 640,
    height: int = 360,
) -> torch.Tensor:
    """Fraction of the active gate's corners visible in the camera frustum.

    Returns a value in [0, 1]: 1.0 when all four corners are in-frame,
    0.0 when none are.  Used as a reward to discourage sustained nose-down
    flight that blinds the onboard detector — the primary sim-to-real
    failure mode observed in competition-sim deployment (8/10 crashes
    occurred with zero gate visibility).

    The projection uses the same analytic pinhole + body-camera rotation as
    the observation, with no noise — the reward asks whether the gate WOULD
    be visible, not whether the noisy detector happened to see it.
    """
    from drone_racer.mdp.observations import points_to_body_frame
    from drone_racer.utils.gate_keypoint_projector import (
        body_camera_rotation,
        pinhole_project,
    )

    n = env.num_envs
    corners_w = getattr(env.command_manager.get_term(command_name), gate_attr)
    corners_b = points_to_body_frame(env, corners_w).reshape(n, 4, 3)
    R_bc = body_camera_rotation(tilt_deg).to(
        device=corners_b.device, dtype=corners_b.dtype
    )
    p_cam = corners_b @ R_bc
    _, _, visible = pinhole_project(p_cam, fx, fy, cx, cy, width, height)
    return visible.float().mean(dim=-1)


def fast_finish(
    env: ManagerBasedRLEnv, term_key: str = "track_complete"
) -> torch.Tensor:
    """Pay for FINISHING EARLY: the fraction of the episode still unspent.

    The episode deadline is a binary instrument — a lap either fits inside it
    or does not — and that makes it a poor teacher of speed. Set above the
    policy's lap it applies no pressure at all; set below it, nothing completes
    and the reward for finishing is never once collected. Measured on this
    task: a policy lapping 22.82 s scored 98.4% completion at a 30 s deadline
    and 0.0% at 22 s, with nothing in between to climb.

    This is the continuous version. On the step the course is completed it pays
    ``1 - t/T``, so a lap finished in half the episode is worth twice one that
    finishes at the buzzer, and every second saved is worth the same amount as
    every other second. Being continuous, it gives PPO a gradient rather than a
    cliff to fall off.

    It also cannot be gamed by dying, which is what rules out the obvious
    alternative of a large living penalty. A crash pays this term exactly zero:
    the bonus is conditioned on the completion termination, so the only way to
    collect it is to fly the whole course, and the only way to collect more of
    it is to fly the whole course faster. There is no shortcut through the
    floor.

    Args:
        env: The RL environment instance.
        term_key: Termination term that marks a completed course.

    Returns:
        Unspent episode fraction on the completing step, 0 elsewhere.
        Shape: ``(num_envs,)``.
    """
    completed = env.termination_manager.get_term(term_key).float()
    remaining = 1.0 - (env.episode_length_buf.float() / env.max_episode_length)
    return completed * remaining.clamp(0.0, 1.0)


class line_tracking(ManagerTermBase):
    """Per-step reward for being ON the minimum-time line, at its speed, for the CURRENT target.

    The line (``tools/optimize_physical_line.py``, laid over the race by
    ``tools/build_physical_rail.py``) is the same file RSI spawns from, so the states this term
    pays for are exactly the states the policy is started in. Samples are indexed by the target
    gate they were flying at, and the reward compares the drone with the nearest sample of its
    OWN target -- no progress bookkeeping, no way to farm it by sitting on an earlier leg.

    ``exp(-(d/sigma)^2)`` for the position, multiplied into ``exp(-(dv/sigma_v)^2)`` for the speed
    with weight ``speed_weight``. Speed is the half that matters on this course: the legs are short
    and the plant's body rates cap at 1.65 rad/s, so every sharp turn has to be flown slowly, and
    a policy trained on Q2's long fast legs arrives at them at 12-17 m/s.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        import json

        with open(cfg.params["rail_json"]) as f:
            rail = json.load(f)
        dev = env.device
        pos = torch.tensor(rail["p_enu"], dtype=torch.float32, device=dev)
        spd = torch.linalg.vector_norm(
            torch.tensor(rail["v_enu"], dtype=torch.float32, device=dev), dim=-1
        )
        tgt = torch.tensor(rail["next_gate"], dtype=torch.long, device=dev)
        cmd = env.command_manager.get_term(cfg.params["command_name"])
        n_gates = cmd.num_gates
        counts = torch.bincount(tgt, minlength=n_gates)
        width = int(counts.max().item())
        self._pos = torch.zeros((n_gates, width, 3), device=dev)
        self._spd = torch.zeros((n_gates, width), device=dev)
        self._mask = torch.zeros((n_gates, width), dtype=torch.bool, device=dev)
        for g in range(n_gates):
            m = tgt == g
            n = int(m.sum().item())
            if n == 0:
                continue
            self._pos[g, :n] = pos[m]
            self._spd[g, :n] = spd[m]
            self._mask[g, :n] = True
        print(
            f"[line] tracking reward: {int(self._mask.sum().item())} line samples over "
            f"{int((self._mask.any(dim=1)).sum().item())} of {n_gates} targets",
            flush=True,
        )

    def __call__(
        self,
        env,
        command_name: str,
        rail_json: str,
        sigma_m: float = 1.0,
        speed_sigma_mps: float = 4.0,
        speed_weight: float = 0.5,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        cmd = env.command_manager.get_term(command_name)
        asset = env.scene[asset_cfg.name]
        gi = cmd.next_gate_idx.long().clamp(0, self._pos.shape[0] - 1)
        ref = self._pos[gi]  # (N, S, 3), env-local
        pos = (asset.data.root_pos_w - env.scene.env_origins).unsqueeze(1)
        d = torch.linalg.vector_norm(pos - ref, dim=-1)
        d = torch.where(self._mask[gi], d, torch.full_like(d, 1.0e6))
        d_min, idx = d.min(dim=1)
        near = torch.exp(-((d_min / sigma_m) ** 2))
        speed = torch.linalg.vector_norm(asset.data.root_lin_vel_w, dim=-1)
        v_ref = self._spd[gi].gather(1, idx.unsqueeze(1)).squeeze(1)
        match = torch.exp(-(((speed - v_ref) / speed_sigma_mps) ** 2))
        has_line = self._mask[gi].any(dim=1)
        return torch.where(
            has_line,
            near * ((1.0 - speed_weight) + speed_weight * match),
            torch.zeros_like(near),
        )


def speed_over_cap(
    env, cap_mps: float = 6.0, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Squared speed above a cap, ``relu(|v| - cap)^2`` (use with a negative weight).

    A policy trained on Q2's long legs launches to 13 m/s within 2 s; on a compact course (legs of
    8-13 m, turns of 40-180 deg, body rates capped at 1.65/1.30 rad/s) that speed makes every
    later turn physically impossible, and the sparse gate reward never teaches it to brake. The
    square keeps the cost negligible just over the cap and dominant well over it.
    """
    speed = torch.linalg.vector_norm(
        env.scene[asset_cfg.name].data.root_lin_vel_w, dim=-1
    )
    return torch.clamp(speed - cap_mps, min=0.0) ** 2


def heading_to_target(
    env, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Horizontal heading toward the target gate, ``(1 + cos(yaw error)) / 2`` in [0, 1].

    Unclamped on purpose: turning from 170 deg off to 120 deg off earns reward, so a drone whose
    target is behind it (the physical course's G0 turnaround, where S0 and G0 upper sit 110-170
    deg off the nose) is paid to yaw toward it. Only the horizontal plane counts -- pitch and roll
    carry the thrust vector and must stay free. Pair with the stall termination so hovering
    aligned cannot be farmed.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    target = env.command_manager.get_term(command_name).command[:, :3]
    to_gate = target - asset.data.root_pos_w
    x_axis = torch.tensor([1.0, 0.0, 0.0], device=asset.device).expand(env.num_envs, 3)
    fwd = math_utils.quat_apply(asset.data.root_quat_w, x_axis)
    fwd_xy = torch.nn.functional.normalize(fwd[:, :2], dim=1, eps=1e-6)
    gate_xy = torch.nn.functional.normalize(to_gate[:, :2], dim=1, eps=1e-6)
    cos = (fwd_xy * gate_xy).sum(dim=1).clamp(-1.0, 1.0)
    return 0.5 * (1.0 + cos)


def speed_over_cap_near(
    env,
    centre_xy: tuple[float, float] = (0.0, 0.0),
    radius_m: float = 4.0,
    cap_mps: float = 4.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``relu(|v| - cap)^2`` only within ``radius_m`` (horizontal) of ``centre_xy`` (env-local metres).

    A local speed limit: the physical course's G0 double gate needs a slow, tight up-and-over, and the
    lap-2 entry into it comes off a fast straight, while every other leg is flyable at the global cap.
    """
    asset = env.scene[asset_cfg.name]
    pos = asset.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    centre = torch.tensor(centre_xy, dtype=pos.dtype, device=pos.device)
    inside = torch.linalg.vector_norm(pos - centre, dim=-1) < radius_m
    speed = torch.linalg.vector_norm(asset.data.root_lin_vel_w, dim=-1)
    return torch.where(
        inside, torch.clamp(speed - cap_mps, min=0.0) ** 2, torch.zeros_like(speed)
    )


def forward_speed(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Velocity component projected onto the vector toward the next gate.

    Rewards the drone for moving directly toward the next gate. Returns a
    scalar per environment equal to ``dot(velocity, unit_vec_to_gate)``.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Projected speed toward gate per environment (m/s). Shape: ``(num_envs,)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    target = env.command_manager.get_term(command_name).command[:, :3]
    vel = asset.data.root_lin_vel_w
    to_gate = torch.nn.functional.normalize(target - asset.data.root_pos_w, dim=1)
    return (vel * to_gate).sum(dim=1)


def min_height(
    env: ManagerBasedRLEnv,
    threshold: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward for staying above a minimum height.

    Returns ``max(0, z - threshold)`` per environment, encouraging the drone
    to remain above the given altitude.

    Args:
        env: The RL environment instance.
        threshold: Minimum height in metres below which no reward is given.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Height excess above threshold, clipped at 0. Shape: ``(num_envs,)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.clamp(asset.data.root_pos_w[:, 2] - threshold, min=0.0)


def gate_push_through(
    env: ManagerBasedRLEnv,
    command_name: str,
    near_threshold: float = 2.0,
    min_vel: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Constant reward when near a gate, on the approach side, moving through it.

    Breaks hover equilibrium without biasing the race line — any approach angle
    that produces enough normal-direction velocity earns the same flat reward
    per step.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.
        near_threshold: Distance (m) along gate normal within which the reward activates.
        min_vel: Minimum velocity (m/s) along gate normal required to earn reward.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Binary reward (0 or 1) per environment. Shape: ``(num_envs,)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_term(command_name)

    next_gate = cmd.command  # (num_envs, 7): pos + quat
    _, _, yaw = math_utils.euler_xyz_from_quat(next_gate[:, 3:7])
    normal_xy = torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=1)  # (num_envs, 2)

    rel_pos_xy = asset.data.root_pos_w[:, :2] - next_gate[:, :2]
    projection = (rel_pos_xy * normal_xy).sum(dim=1)  # signed distance along normal
    vel_normal = (asset.data.root_lin_vel_w[:, :2] * normal_xy).sum(dim=1)

    near = projection.abs() < near_threshold
    approach_side = projection < 0.0  # drone hasn't crossed yet
    pushing = vel_normal > min_vel

    return (near & approach_side & pushing).float()


def gate_approach_alignment(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward for aligning velocity with the gate normal on approach.

    Computes the dot product between the drone's normalised velocity and the
    gate's normal vector, rewarding approaches that are perpendicular to the
    gate plane.

    Args:
        env: The RL environment instance.
        command_name: Name of the command term providing the target gate pose.
        asset_cfg: Scene entity configuration identifying the robot asset.

    Returns:
        Alignment reward in [-1, 1] per environment. Shape: ``(num_envs,)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_term(command_name)

    gate_quat = cmd.command[:, 3:7]
    gate_normal = math_utils.quat_apply(
        gate_quat,
        torch.tensor([1.0, 0.0, 0.0], device=asset.device).expand(env.num_envs, 3),
    )
    vel = torch.nn.functional.normalize(asset.data.root_lin_vel_w, dim=1)
    return (vel * gate_normal).sum(dim=1)
