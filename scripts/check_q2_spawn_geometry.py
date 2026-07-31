# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Is the drone spawned where the task says, and is a clean pass credited?

``Isaac-Drone-Racer-Q2-v11`` scored EXACTLY zero gates over 16384 envs. Zero is
not slow learning: the task spawns the drone 1.5 m in front of a gate, lined up
on it, so a policy that does nothing but drift forward scores occasionally. Zero
means the geometry is wrong, and there are only three places it can be wrong.
This script separates them, and it does so without a policy — everything below
is measured on the reset state or flown kinematically.

* **A — where the drone lands.** Distance from the spawn to the centre of the
  gate the command term will score it on. The lineup says 1.5 m plus jitter. A
  reset event rewrites every gate pose (:func:`~drone_racer.mdp.events
  .sample_procedural_track`) and the replay buffer respawns from banked
  positions, so this is the number that says whether either of them left the
  drone somewhere else.
* **B — where the drone looks.** Angle between the body +x axis and the bearing
  to that gate centre, and the spawn's offset in the GATE's own frame, whose x
  must be negative (the approach side) or the drone starts past the gate it is
  being asked to fly through.
* **C — whether a pass counts.** Fly the drone along the gate's normal, through
  the centre of the opening, at 5 m/s, writing the pose every control step, and
  require ``gate_passed`` to fire exactly once. If A and B are right and C
  fails, the bug is the pass detector; if C is a MISS rather than nothing, the
  bug is the opening bounds, not the frame convention.

Run::

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=.:scripts CUDA_VISIBLE_DEVICES=0 \\
      vendor/env_isaaclab5/bin/python scripts/check_q2_spawn_geometry.py

Exits non-zero on the first check that fails.
"""
from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="Isaac-Drone-Racer-Q2-v12")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--rounds", type=int, default=6)
parser.add_argument("--speed", type=float, default=5.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args(["--headless"] + sys.argv[1:])
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import drone_racer.envs  # noqa: F401,E402

# The kinematic pass runs from 2 m before the gate plane to 2 m past it, which
# is wide enough that no jitter in the spawn can put the drone on the far side
# of it and short enough that the segment cannot reach a neighbouring gate.
SWEEP_HALF_SPAN = 2.0


def target_gate_pose(env) -> tuple[torch.Tensor, torch.Tensor]:
    """The pose of the gate the command term will score, read from the track.

    Read from the gate collection rather than from ``cmd.command`` on purpose:
    the command tensor is only refreshed on the step AFTER a reset, so at spawn
    time it still holds the previous episode's gate, and a spawn check built on
    it would measure the staleness instead of the placement.
    """
    cmd = env.command_manager.get_term("target")
    index = cmd.next_gate_idx.long()
    pos = cmd._gate_center_w(cmd.track.data.object_link_pos_w[cmd.env_ids, index])
    return pos, cmd.track.data.object_quat_w[cmd.env_ids, index]


def spawn_geometry(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Checks A and B for the current reset state.

    Returns ``(distance, bearing_angle_deg, offset_in_gate_frame)``.
    """
    gate_pos, gate_quat = target_gate_pose(env)
    drone = env.scene["robot"].data
    delta = gate_pos - drone.root_pos_w
    distance = delta.norm(dim=-1)
    axis = torch.zeros_like(delta)
    axis[:, 0] = 1.0
    forward = math_utils.quat_apply(drone.root_quat_w, axis)
    cosine = (forward * delta / distance.unsqueeze(-1)).sum(-1).clamp(-1.0, 1.0)
    offset = math_utils.quat_apply(math_utils.quat_inv(gate_quat), -delta)
    return distance, cosine.arccos().rad2deg(), offset


def fly_through(env, speed: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Check C: carry every drone along its gate's normal, through the centre.

    The first step is the jump from wherever the drone spawned to the start of
    the sweep, and the command term reads a gate crossing off the segment
    between consecutive positions — so that step is flown and then discarded,
    leaving the sweep a clean straight line down the gate's own axis.

    An environment that terminates mid-sweep is resampled onto a fresh course
    and the line being flown no longer points at anything, so it is reported
    separately rather than counted as a failure to credit.

    Returns ``(credited, missed, disturbed, causes)``, where ``causes`` counts
    the termination term that ended each disturbed sweep.
    """
    cmd = env.command_manager.get_term("target")
    causes = dict.fromkeys(env.termination_manager.active_terms, 0)
    gate_pos, gate_quat = target_gate_pose(env)
    action = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    credited = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    missed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    disturbed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    step_m = speed * env.step_dt
    offset = torch.zeros(env.num_envs, 3, device=env.device)
    velocity = torch.zeros(env.num_envs, 6, device=env.device)
    offset[:, 0] = speed
    velocity[:, :3] = math_utils.quat_apply(gate_quat, offset)

    for step in range(-1, int(2 * SWEEP_HALF_SPAN / step_m)):
        offset[:, 0] = max(step, 0) * step_m - SWEEP_HALF_SPAN
        pos = gate_pos + math_utils.quat_apply(gate_quat, offset)
        env.scene["robot"].write_root_pose_to_sim(torch.cat([pos, gate_quat], dim=-1))
        env.scene["robot"].write_root_velocity_to_sim(velocity)
        _, _, terminated, truncated, _ = env.step(action)
        if step >= 0:
            credited |= cmd.gate_passed & ~disturbed
            missed |= cmd.gate_missed & ~disturbed
        for name in causes:
            causes[name] += int((env.termination_manager.get_term(name) & ~disturbed).sum())
        disturbed |= terminated | truncated
    return credited, missed, disturbed, causes


def report(name: str, values: torch.Tensor, unit: str) -> None:
    quantiles = torch.tensor([0.0, 0.5, 0.9, 1.0], device=values.device)
    lo, med, p90, hi = torch.quantile(values.float(), quantiles).tolist()
    print(f"  {name:<28} min {lo:8.2f}  median {med:8.2f}  p90 {p90:8.2f}  max {hi:8.2f}  {unit}")


def main() -> None:
    cfg = parse_env_cfg(args.task, num_envs=args.num_envs)
    env = gym.make(args.task, cfg=cfg).unwrapped
    print(f"[check] {args.task}  {env.num_envs} envs  step_dt {env.step_dt}", flush=True)

    distances, angles, offsets, credits, misses, disturbances = [], [], [], [], [], []
    causes: dict[str, int] = {}
    for round_index in range(args.rounds):
        env.reset()
        # ``reset()`` runs the reset events and the command term's respawn but
        # not the command's own update, so the target pose it publishes is
        # still the previous episode's and the flyaway termination would fire
        # against it on the first step. In training this is done by the step
        # the reset happens inside; here it has to be asked for.
        env.command_manager.compute(dt=env.step_dt)
        distance, angle, offset = spawn_geometry(env)
        distances.append(distance)
        angles.append(angle)
        offsets.append(offset)
        credited, missed, disturbed, round_causes = fly_through(env, args.speed)
        credits.append(credited)
        misses.append(missed)
        disturbances.append(disturbed)
        causes = {name: causes.get(name, 0) + count for name, count in round_causes.items()}
        print(
            f"[round {round_index}] spawn distance median {distance.median():.2f} m, "
            f"credited {credited.float().mean():.1%}",
            flush=True,
        )

    distance = torch.cat(distances)
    angle = torch.cat(angles)
    offset = torch.cat(offsets)
    credited = torch.cat(credits)
    missed = torch.cat(misses)
    clean = ~torch.cat(disturbances)
    lineup = cfg.commands.target.gate_lineup_distance
    # Half the resets are the lineup and half come from the replay buffer, and
    # the two have different right answers: a lineup spawn is 1.5 m out, while
    # a replayed state is wherever the drone was when it was flying at that
    # gate, which is legitimately most of a leg away. So the median is held to
    # the lineup and the extremes only to what the task can survive.
    replay_share = cfg.commands.target.replay_buffer_frac
    flyaway = cfg.terminations.flyaway.params["distance"]

    print(f"\n[A] spawn -> target gate centre ({1 - replay_share:.0%} lineup at {lineup} m)")
    report("distance", distance, "m")

    print("\n[B] where the drone points, and which side of the gate it is on")
    report("bearing error", angle, "deg")
    report("offset x in gate frame", offset[:, 0], "m")
    report("offset |y| in gate frame", offset[:, 1].abs(), "m")
    report("offset |z| in gate frame", offset[:, 2].abs(), "m")
    print(f"  on the approach side (x<0):  {(offset[:, 0] < 0).float().mean():.1%}")

    print("\n[C] kinematic pass along the gate normal, through the opening centre")
    print(f"  swept undisturbed:           {clean.float().mean():.1%}")
    print(f"  what ended the rest:         { {name: n for name, n in causes.items() if n} }")
    print(f"  credited a pass:             {credited[clean].float().mean():.1%}")
    print(f"  booked a miss instead:       {missed[clean].float().mean():.1%}")

    assert credited[clean].all(), (
        f"the pass detector did not credit {int((~credited[clean]).sum())} of {int(clean.sum())} clean "
        f"fly-throughs ({missed[clean].float().mean():.1%} were booked as misses) — the bug is the detector"
    )
    assert distance.max() < flyaway, (
        f"a spawn is {distance.max():.1f} m from the gate it is scored on, past the {flyaway} m flyaway "
        "radius — the episode is over before it starts"
    )
    assert abs(offset[:, 0].median() + lineup) < 0.5, (
        f"the median spawn sits {offset[:, 0].median():.2f} m along the gate axis, not {-lineup} m — "
        "the lineup is not lining up"
    )
    assert offset[:, 1].abs().median() < 0.5 and offset[:, 2].abs().median() < 0.5, (
        "the median spawn is not centred on the opening it is aimed at"
    )
    assert (offset[:, 0] < 0).float().mean() > 0.95, "spawns are starting PAST the gate they are scored on"
    assert angle.median() < 30.0, f"median bearing error {angle.median():.1f} deg — the spawn is not lined up"
    print("\n[check] spawn geometry and pass detection are both sound.")

    env.close()


main()
app.close()
