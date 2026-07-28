#!/usr/bin/env python
"""Tune the Isaac drone until the BC demonstration is FLYABLE in Isaac.

The replay buffer is seeded with states from a real-sim flight, and rail RSI
spawns from that same flight. Both are lies if the Isaac drone answers the
demonstration's commands differently from the real drone -- and it does:
replaying the r003 command tape open-loop in Isaac flies off the line and
never reaches gate 1 (scripts/tape_replay_isaac.py).

So fit the plant to the demonstration instead of arguing about which model is
right. Each env gets a DIFFERENT candidate drone (per-env thrust, rate-loop
gain and drag scales, which the CTBR action term already stores per env), all
envs replay the same tape open-loop from the same start, and the candidate
whose trajectory best tracks the rail wins. 4096 candidate plants per rollout,
one Isaac instance.

    ./vendor/env_isaaclab5/bin/python scripts/tune_plant_to_bc.py \
        --tape <control_log.csv> --num-envs 2048 --seconds 6
"""
from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--tape", required=True)
parser.add_argument("--task", default="Isaac-Drone-Racer-Q2-16gate-STD-v9")
parser.add_argument("--rail", default="drone_racer/tracks/q2_msam_rail.json")
parser.add_argument("--seconds", type=float, default=6.0)
parser.add_argument("--rounds", type=int, default=3,
                    help="CEM-style refinement rounds around the best plant")
parser.add_argument("--num-envs", type=int, default=2048)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import csv  # noqa: E402
import json  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import drone_racer  # noqa: F401,E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TW_GAIN, TW_OFF = 5.4, -0.475      # official-sim thrust map (recorded fit)
RATE_REALIZE_GAIN = 2.5            # official sim realizes rate cmds at -2.5x

rows = list(csv.DictReader(open(args_cli.tape)))
col = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
wall = col("wall_time_ns")
tau = (wall - wall[0]) / 1e9 + float(rows[0]["race_elapsed_s"])
rates_frd = np.stack([col("act_roll_rate"), col("act_pitch_rate"),
                      col("act_yaw_rate")], axis=1)
thrust_cmd = col("act_thrust")
lift = np.nonzero(thrust_cmd > 0.05)[0]
tau0 = float(tau[lift[0]]) if len(lift) else 0.0

rail = json.load(open(args_cli.rail))
r_tau = np.asarray(rail["tau"])
r_p = np.asarray(rail["p_enu"])
r_q = np.asarray(rail["quat_wxyz"])
r_v = np.asarray(rail["v_enu"])

env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device,
                        num_envs=args_cli.num_envs)
env = gym.make(args_cli.task, cfg=env_cfg)
env.reset()
u = env.unwrapped
N = u.num_envs
dev = u.device
dt = u.step_dt
robot = u.scene["robot"]
act_term = u.action_manager.get_term("control_action")
t2w_max = float(act_term.cfg.thrust_to_weight_max)
max_rates = torch.tensor(act_term.cfg.max_body_rates, device=dev)
cmd_term = u.command_manager.get_term("target")

print(f"[tune] {N} candidate plants | dt={dt} | t2w_max={t2w_max:.3f}", flush=True)

# rail start state at tau0 (all envs start identically; only the PLANT differs)
j0 = int(np.argmin(np.abs(r_tau - tau0)))
p0 = torch.tensor(r_p[j0], dtype=torch.float32, device=dev)
q0 = torch.tensor(r_q[j0], dtype=torch.float32, device=dev)
v0 = torch.tensor(r_v[j0], dtype=torch.float32, device=dev)

n_steps = int(args_cli.seconds / dt)
ref_t = tau0 + np.arange(n_steps) * dt
ref_p = torch.tensor(
    np.stack([np.interp(ref_t, r_tau, r_p[:, k]) for k in range(3)], axis=1),
    dtype=torch.float32, device=dev)

# tape actions, precomputed once (identical for every candidate)
acts = torch.zeros(n_steps, 4, device=dev)
for i in range(n_steps):
    j = int(np.clip(np.searchsorted(tau, ref_t[i]), 0, len(tau) - 1))
    r_frd = rates_frd[j] * RATE_REALIZE_GAIN
    r_flu = torch.tensor([-r_frd[0], r_frd[1], r_frd[2]], device=dev)
    acts[i, :3] = (r_flu / max_rates).clamp(-1.0, 1.0)
    tw = TW_GAIN * thrust_cmd[j] + TW_OFF
    acts[i, 3] = float(np.clip(2.0 * (tw / t2w_max) - 1.0, -1.0, 1.0))


def evaluate(t2w_s, gain_s, drag_s):
    """Roll every candidate plant through the tape; return per-env rail RMSE."""
    env.reset()
    root = torch.cat([p0 + u.scene.env_origins, q0.expand(N, 4)], dim=-1)
    vel = torch.zeros(N, 6, device=dev)
    vel[:, :3] = v0
    robot.write_root_pose_to_sim(root)
    robot.write_root_velocity_to_sim(vel)
    # per-env plant: the action term already keeps these per env
    act_term._thrust_scale[:] = t2w_s.view(N, 1)
    act_term._gain_scale[:] = gain_s.view(N, 1)
    act_term._drag_coef[:] = act_term.cfg.drag_coef * drag_s.view(N, 1)

    err = torch.zeros(N, device=dev)
    alive = torch.ones(N, dtype=torch.bool, device=dev)
    for i in range(n_steps):
        env.step(acts[i].unsqueeze(0).expand(N, 4))
        # keep the plant pinned: a mid-window reset would re-randomise it
        act_term._thrust_scale[:] = t2w_s.view(N, 1)
        act_term._gain_scale[:] = gain_s.view(N, 1)
        p = robot.data.root_pos_w - u.scene.env_origins
        d = torch.norm(p - ref_p[i], dim=-1)
        err += torch.where(alive, d, torch.full_like(d, 25.0))
        alive &= p[:, 2] > 0.2
    return err / n_steps


rng = np.random.default_rng(0)
mean = np.array([1.0, 1.0, 1.0])          # t2w, rate gain, drag scales
sigma = np.array([0.30, 0.45, 0.50])
best = None
for rnd in range(args_cli.rounds):
    s = rng.normal(mean, sigma, size=(N, 3)).clip(
        [0.4, 0.2, 0.0], [2.2, 3.5, 3.0])
    s[0] = mean                                    # always evaluate the mean
    t2w_s = torch.tensor(s[:, 0], dtype=torch.float32, device=dev)
    gain_s = torch.tensor(s[:, 1], dtype=torch.float32, device=dev)
    drag_s = torch.tensor(s[:, 2], dtype=torch.float32, device=dev)
    err = evaluate(t2w_s, gain_s, drag_s).cpu().numpy()
    order = np.argsort(err)
    elite = s[order[:max(8, N // 32)]]
    mean, sigma = elite.mean(axis=0), elite.std(axis=0) + 0.02
    if best is None or err[order[0]] < best[0]:
        best = (float(err[order[0]]), s[order[0]].copy())
    print(f"[tune] round {rnd}: best rail RMSE {err[order[0]]:.2f} m  "
          f"(mean-plant {err[0]:.2f} m) | elite mean t2w={mean[0]:.3f} "
          f"gain={mean[1]:.3f} drag={mean[2]:.3f}", flush=True)

print("\n[result] best plant scales vs the BC demonstration:")
print(f"  rail RMSE        {best[0]:.2f} m over {args_cli.seconds:.0f} s")
print(f"  thrust scale     {best[1][0]:.3f}  -> t2w_max "
      f"{t2w_max * best[1][0]:.3f}")
print(f"  rate-gain scale  {best[1][1]:.3f}")
print(f"  drag scale       {best[1][2]:.3f}  -> drag_coef "
      f"{act_term.cfg.drag_coef * best[1][2]:.4f}")
env.close()
simulation_app.close()
