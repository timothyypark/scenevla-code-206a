#!/usr/bin/env python
"""Plant probe: command a constant T/W in Isaac and measure the response.

If the action->thrust mapping and the body mass agree, commanding T/W = 1.0
must hold altitude. Anything else is a proxy-fidelity bug in the thrust path.
"""
import argparse
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser()
ap.add_argument("--task", default="Isaac-Drone-Racer-Q2-16gate-v8")
ap.add_argument("--tw", type=float, nargs="+", default=[0.9, 1.0, 1.1, 1.2])
ap.add_argument("--steps", type=int, default=150)
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args(); a.headless = True; a.num_envs = 1
app = AppLauncher(a).app
import gymnasium as gym, numpy as np, torch  # noqa: E402
import drone_racer  # noqa: F401,E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
cfg = parse_env_cfg(a.task, device=a.device, num_envs=1)
env = gym.make(a.task, cfg=cfg); env.reset()
u = env.unwrapped; robot = u.scene["robot"]
t2w = float(u.action_manager.get_term("control_action").cfg.thrust_to_weight_max)
m = float(robot.data.default_mass.sum().item())
print(f"[probe] t2w_max={t2w:.3f}  body mass={m:.3f} kg  dt={u.step_dt}")
for tw in a.tw:
    env.reset()
    act = np.array([0.0, 0.0, 0.0, 2.0 * (tw / t2w) - 1.0], dtype=np.float32)
    A = torch.tensor(act, device=u.device).unsqueeze(0)
    z0 = float(robot.data.root_pos_w[0, 2].item())
    for _ in range(a.steps):
        env.step(A)
    z1 = float(robot.data.root_pos_w[0, 2].item())
    vz = float(robot.data.root_lin_vel_w[0, 2].item())
    dt_tot = a.steps * u.step_dt
    print(f"  T/W={tw:.2f} -> dz={z1-z0:+6.2f} m in {dt_tot:.1f}s, vz={vz:+6.2f} m/s"
          f"  (implied a_z={2*(z1-z0)/dt_tot**2:+5.2f} m/s^2)", flush=True)
env.close(); app.close()
