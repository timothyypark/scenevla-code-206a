#!/usr/bin/env python
"""Proxy-fidelity test: replay the real-sim command tape inside Isaac.

The single decisive check of whether the Isaac Q2 environment is a faithful
proxy of the official simulator. The r003 recording is a flight that
completed all 16 gates in the REAL sim; its rate+thrust commands are replayed
open-loop here, from the same start pad, and the resulting trajectory is
scored against the same gates and the rail.

If Isaac is faithful, the tape should clear the same early gates it clears
live (gate 1 always, gate 4 on ~30% of live attempts). If it diverges
immediately, the proxy's plant -- not the RL curriculum -- is the problem.

    ./isaaclab.sh -p scripts/tape_replay_isaac.py --tape <control_log.csv>
"""
from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--tape", required=True, help="control_log.csv to replay")
parser.add_argument("--task", default="Isaac-Drone-Racer-Q2-16gate-Play-v8")
parser.add_argument("--rail", default="drone_racer/tracks/q2_msam_rail.json")
parser.add_argument("--seconds", type=float, default=45.0)
parser.add_argument("--rate-scale", type=float, default=1.0,
                    help="multiply tape body-rate commands (sim-to-sim gain)")
parser.add_argument("--thrust-bias", type=float, default=0.0)
parser.add_argument("--thrust-scale", type=float, default=1.0,
                    help="scale commanded T/W (sim-to-sim thrust calibration; 1.086 = rail-required / tape-commanded median)")
parser.add_argument("--start-tau", type=float, default=None,
                    help="tape time to start at (default: first thrust>0.05, "
                    "i.e. liftoff -- Isaac has no launch stand so the "
                    "countdown hold free-falls)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
args_cli.num_envs = 1

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import csv  # noqa: E402
import json  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import drone_racer  # noqa: F401,E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

# ---- tape ------------------------------------------------------------------
rows = list(csv.DictReader(open(args_cli.tape)))
col = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
wall = col("wall_time_ns")
tau = (wall - wall[0]) / 1e9 + float(rows[0]["race_elapsed_s"])
# tape commands are in the OFFICIAL sim's units: body rates FRD (rad/s) and
# normalized collective. Isaac's action is [-1,1] scaled by max_body_rates
# (3 rad/s) with thrust mapped (a+1)/2 * max_total_thrust.
rates_frd = np.stack([col("act_roll_rate"), col("act_pitch_rate"),
                      col("act_yaw_rate")], axis=1)
thrust_cmd = col("act_thrust")
agi_tape = col("active_gate_index").astype(int)

rail = json.load(open(args_cli.rail))
r_tau = np.asarray(rail["tau"])
r_p = np.asarray(rail["p_enu"])

env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
env = gym.make(args_cli.task, cfg=env_cfg)
obs, _ = env.reset()
unwrapped = env.unwrapped
dt = unwrapped.step_dt
robot = unwrapped.scene["robot"]
cmd = unwrapped.command_manager.get_term("target")
act_cfg = unwrapped.action_manager.get_term("control_action").cfg
max_rates = np.asarray(act_cfg.max_body_rates, dtype=float)
t2w_max = float(act_cfg.thrust_to_weight_max)

# official-sim thrust map (recorded-data fit): T/W = 5.4*cmd - 0.475
TW_GAIN, TW_OFF = 5.4, -0.475
RATE_REALIZE_GAIN = 2.5

# Isaac's own collective map, read from the task rather than assumed.
_CURVE = tuple(getattr(act_cfg, "thrust_curve", None) or (0.0, t2w_max, 0.0))


def _stick_for_tw(tw_target: float) -> float:
    """Normalized stick u in [0,1] that yields `tw_target` on THIS airframe."""
    c2, c1, c0 = _CURVE
    if abs(c2) < 1e-9:                       # linear plant (Iris-style)
        return float(np.clip((tw_target - c0) / max(c1, 1e-9), 0.0, 1.0))
    disc = c1 * c1 + 4.0 * c2 * (tw_target - c0)
    if disc <= 0.0:
        return 0.0
    return float(np.clip((-c1 + np.sqrt(disc)) / (2.0 * c2), 0.0, 1.0))

print(f"[replay] dt={dt:.4f}s max_rates={max_rates} t2w_max={t2w_max:.3f}")
print(f"[replay] tape {len(rows)} ticks over {tau[-1]:.1f}s")

t0_tape = args_cli.start_tau
if t0_tape is None:
    lift = np.nonzero(thrust_cmd > 0.05)[0]
    t0_tape = float(tau[lift[0]]) if len(lift) else 0.0
print(f"[replay] starting at tape tau={t0_tape:.2f}s (liftoff)")
n_steps = int(args_cli.seconds / dt)
log = []
max_gate = 0
for i in range(n_steps):
    t = t0_tape + i * dt
    if t > tau[-1]:
        break
    j = int(np.searchsorted(tau, t))
    j = min(max(j, 0), len(tau) - 1)
    # The OFFICIAL sim realizes commanded body rates at -2.5x (recorded-data
    # sysid, cross-validated Q1+Q2; the deployment bridge's
    # _deployment_rate_comp ~1/2.58 is the same constant). Isaac's action is a
    # rate REFERENCE its own loop tracks, so it must be fed the PHYSICAL rate:
    #   w_frd = -2.5 * act_frd ;  w_flu = diag(1,-1,-1) w_frd
    r_frd = rates_frd[j] * (RATE_REALIZE_GAIN * args_cli.rate_scale)
    r_flu = np.array([-r_frd[0], r_frd[1], r_frd[2]])
    a_rates = np.clip(r_flu / max_rates, -1.0, 1.0)
    # official normalized collective -> T/W -> Isaac's [-1,1] collective
    tw = (TW_GAIN * (thrust_cmd[j] + args_cli.thrust_bias) + TW_OFF) \
        * args_cli.thrust_scale
    # Invert the env's OWN thrust curve, not a linear one. Isaac maps the
    # stick through T/W = c2*u^2 + c1*u + c0 (the AIGP curve identified on the
    # eleven laps), so converting a target T/W with `2*tw/t2w_max - 1` assumes
    # a map this plant does not have. Measured cost of that assumption: a tape
    # commanding T/W 1.145 at liftoff was realised as 0.35, the drone fell off
    # the pad, and the replay looked like a catastrophic fidelity failure when
    # it was a unit-conversion bug in this harness.
    a_thrust = np.clip(2.0 * _stick_for_tw(tw) - 1.0, -1.0, 1.0)
    action = torch.tensor(np.concatenate([a_rates, [a_thrust]]),
                          dtype=torch.float32,
                          device=unwrapped.device).unsqueeze(0)
    obs, rew, term, trunc, info = env.step(action)

    p = robot.data.root_pos_w[0].cpu().numpy()
    g = int(cmd.next_gate_idx[0].item())
    max_gate = max(max_gate, g)
    p_ref = np.array([np.interp(t, r_tau, r_p[:, k]) for k in range(3)])
    log.append((t, p.copy(), g, float(np.linalg.norm(p - p_ref))))
    if i % 25 == 0:
        print(f"  t={t:5.2f} gate={g:2d} pos=({p[0]:7.2f},{p[1]:7.2f},"
              f"{p[2]:6.2f}) rail_err={log[-1][3]:6.2f} m", flush=True)
    if bool(term[0]) or bool(trunc[0]):
        print(f"[replay] terminated at t={t:.2f}s, gate={g}")
        break

errs = np.array([e for _, _, _, e in log])
print(f"\n[result] max gate reached: {max_gate}")
print(f"[result] rail tracking error: median {np.median(errs):.2f} m  "
      f"p95 {np.percentile(errs, 95):.2f}  final {errs[-1]:.2f}")
for lo, hi in [(0, 2), (2, 5), (5, 10), (10, 20)]:
    m = np.array([lo <= t < hi for t, _, _, _ in log])
    if m.sum() > 3:
        print(f"  t {lo}-{hi}s: median {np.median(errs[m]):.2f} m")
env.close()
simulation_app.close()
