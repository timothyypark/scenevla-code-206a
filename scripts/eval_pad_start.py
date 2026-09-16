#!/usr/bin/env python3
"""Race a checkpoint from the pad and report gates reached and lap time.

This is the metric the v11 run never produced, and its absence is why that run
was allowed to spend 5.4 billion steps: training reports ``track_complete``
over episodes that START at a uniformly chosen gate, so an episode beginning
1.5 m in front of gate 17 completes the course by flying 1.5 m. 14.6%
"completion" was never 14.6% of races.

This starts every environment on the launch pad, at rest, with the training
scaffolding off, runs the policy deterministically, and reports the
distribution of how far down the course it got and how long the finishers took.
Those two numbers are the goal — 17 gates, under the requested target — so they are the two
numbers this prints.

Usage::

    python scripts/eval_pad_start.py --checkpoint logs/rsl_rl/drone_racer_q2_v12/<run>/model_1200.pt
    python scripts/eval_pad_start.py --checkpoint <ckpt> --num_envs 128 --noise   # sensor noise on
"""

import argparse
import sys

from isaaclab.app import AppLauncher

from drone_racer.rl.rsl_rl import cli_args
from drone_racer.utils.launcher_cli import add_isaac_launcher_args

parser = argparse.ArgumentParser(
    description="Evaluate a Q2 checkpoint from the launch pad."
)
parser.add_argument("--num_envs", type=int, default=128, help="Parallel race attempts.")
parser.add_argument(
    "--task", type=str, default="Isaac-Drone-Racer-Q2-Play-v12", help="Play task id."
)
parser.add_argument(
    "--laps", type=int, default=1, help="Episodes to run per environment."
)
parser.add_argument(
    "--seed", type=int, default=1, help="Independent environment draw seed."
)
parser.add_argument(
    "--target-lap-s",
    type=float,
    default=11.0,
    help="Lap-time target used for reporting and JSON selection metrics.",
)
parser.add_argument(
    "--json_out",
    type=str,
    default=None,
    help="Also write the summary JSON to this path.",
)
parser.add_argument(
    "--trajectory_out",
    type=str,
    default="",
    help="Save one representative full rollout as compressed NPZ.",
)
parser.add_argument(
    "--stochastic", action="store_true", default=False,
    help="Sample actions from the policy distribution (what PPO rollouts do) "
    "instead of taking the mean (what deployment does).",
)
parser.add_argument(
    "--std-scale", type=float, default=1.0,
    help="With --stochastic: multiply the policy's action std by this factor.",
)
parser.add_argument(
    "--video_out", type=str, default=None,
    help="Write one environment's FPV camera (with the live-perception corners "
    "and a HUD overlaid) to this .mp4. Needs --enable_cameras.",
)
parser.add_argument("--video_env", type=str, default="0", help="Environment(s) to record, comma-separated; one .mp4 per env (suffix _envK when several).")
parser.add_argument("--video_every", type=int, default=2, help="Record every N-th policy step (2 -> 50 fps).")
parser.add_argument("--dump_gpn_dataset", type=str, default=None,
    help="Record GatePoseNet training data (320x192 RGB + ego + labels for 8 gates) at 30 Hz into this directory.")
parser.add_argument("--dump_max_samples", type=int, default=30000)
parser.add_argument("--failure_map", type=str, default="",
    help="Write every attempt's last live state (pos, velocity, yaw, target gate, termination cause) as JSON.")
parser.add_argument("--gpn_probe", type=str, default=None,
    help="Score GatePoseNet-MG against ground truth on the rendered frames while the policy flies; write JSON here.")
parser.add_argument("--gpn_vel_noise", type=float, default=0.0, help="AR(1) velocity-error sigma (m/s) on GPN's ego input.")
parser.add_argument(
    "--noise",
    action="store_true",
    default=False,
    help="Keep deployment sensor noise on. Off by default so the number "
    "isolates the policy; turn it on to predict the live run.",
)
cli_args.add_rsl_rl_args(parser)
add_isaac_launcher_args(parser)
# Forced headless, as scripts/check_q2_spawn_geometry.py does. This reads gate
# counters, not pixels, and bringing up a renderer next to a training run and a
# live FlightSim session is how it dies: Isaac aborts in libomniclient's tick
# thread a moment after "app ready", with no Python traceback to explain it.
# Pass --headless again if you like; argparse takes the last occurrence.
args_cli, hydra_args = parser.parse_known_args(["--headless"] + sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_args

if not args_cli.checkpoint:
    raise SystemExit(
        "--checkpoint is required: this evaluates one specific checkpoint."
    )

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import json
import os

import gymnasium as gym
import isaaclab_tasks  # noqa: F401
import numpy as np
import torch
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config
from rsl_rl.runners import OnPolicyRunner

import drone_racer  # noqa: F401


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    assert args_cli.target_lap_s > 0.0
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg.seed = args_cli.seed
    env_cfg.seed = args_cli.seed
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.observations.policy.enable_corruption = bool(args_cli.noise)

    env = gym.make(args_cli.task, cfg=env_cfg)
    # Stream poses to the viser viewer when AIGP_VISER_BUS names a bus; a no-op
    # otherwise. Watching a pad-start race is the fastest way to tell a policy
    # that misses gates from one that never had the altitude to reach them.
    from drone_racer.viz.publisher import maybe_wrap

    env = maybe_wrap(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    resume_path = os.path.abspath(args_cli.checkpoint)
    print(f"[INFO] checkpoint: {resume_path}")
    runner = OnPolicyRunner(
        env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device
    )
    runner.load(resume_path, load_optimizer=False)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    ac = runner.alg.policy
    if args_cli.stochastic and args_cli.std_scale != 1.0:
        import math as _math
        with torch.no_grad():
            if hasattr(ac, "log_std"):
                ac.log_std.add_(_math.log(args_cli.std_scale))
            elif hasattr(ac, "std"):
                ac.std.mul_(args_cli.std_scale)
    if args_cli.stochastic:
        print(f"[INFO] STOCHASTIC actions, std = {ac.action_std.detach().cpu().numpy().round(4) if hasattr(ac, 'action_std') else '?'}", flush=True)

    unwrapped = env.unwrapped
    command = unwrapped.command_manager.get_term("target")
    num_gates = command.num_gates
    dt = unwrapped.step_dt
    horizon = int(unwrapped.max_episode_length)

    device = unwrapped.device
    # ONE attempt per environment. An env that crashes at gate 1 resets and
    # starts another race inside the same window, so taking a running maximum
    # over the whole window would report the best of however many attempts the
    # early crashers happened to fit in — which flatters exactly the policies
    # that fail fastest. Each env's score is frozen at its first termination.
    gates = torch.zeros(args_cli.num_envs, dtype=torch.long, device=device)
    settled = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=device)
    steps_alive = torch.zeros(args_cli.num_envs, dtype=torch.long, device=device)
    finish_step = torch.full((args_cli.num_envs,), -1, dtype=torch.long, device=device)

    # What ENDED each attempt. "2.03 gates" says how far the policy gets and
    # nothing about why it stops, and those have different fixes: a policy
    # sinking into the floor needs thrust trim, one clipping frames needs
    # precision, one flying away needs to be pointed at the gate at all.
    term_names = list(unwrapped.termination_manager.active_terms)
    cause = torch.zeros(
        args_cli.num_envs, dtype=torch.long, device=device
    )  # 0 = unfinished
    speed_sum = torch.zeros(args_cli.num_envs, device=device)
    speed_max = torch.zeros(args_cli.num_envs, device=device)
    alt_min = torch.full((args_cli.num_envs,), 1e9, device=device)
    alt_max = torch.full((args_cli.num_envs,), -1e9, device=device)
    robot = unwrapped.scene["robot"]

    obs = env.get_observations()
    trajectory_envs = min(args_cli.num_envs, 16)
    trajectory_position: list[np.ndarray] = []
    trajectory_orientation: list[np.ndarray] = []
    trajectory_velocity: list[np.ndarray] = []
    trajectory_omega: list[np.ndarray] = []
    trajectory_observation: list[np.ndarray] = []
    trajectory_action: list[np.ndarray] = []
    trajectory_gate: list[np.ndarray] = []
    action_violation_count = 0
    action_sample_count = 0
    action_abs_max = torch.zeros(4, device=device)
    video = None
    if args_cli.video_out:
        import cv2
        _cam = unwrapped.scene["fpv"]
        _h, _w = int(_cam.cfg.height), int(_cam.cfg.width)
        _video_envs = [int(x) for x in str(args_cli.video_env).split(",") if x.strip() != ""]
        _stem, _ext = os.path.splitext(args_cli.video_out)
        video = {ve: cv2.VideoWriter(
            args_cli.video_out if len(_video_envs) == 1 else f"{_stem}_env{ve}{_ext}",
            cv2.VideoWriter_fourcc(*"mp4v"), 100.0 / max(args_cli.video_every, 1), (_w, _h),
        ) for ve in _video_envs}
        _gate_params = env_cfg.observations.policy.gate_uv.params
        _hold_s = float(_gate_params.get("hold_s", 0.1))
        _video_frames = 0
        print(f"[INFO] recording env {args_cli.video_env} FPV to {args_cli.video_out}", flush=True)

    def _draw_video_frame(step_i: int) -> None:
        for _ve in _video_envs:
            _draw_video_frame_env(step_i, _ve)

    def _draw_video_frame_env(step_i: int, ve: int) -> None:
        import cv2
        if bool(settled[ve]) or step_i % max(args_cli.video_every, 1):
            return
        frame = unwrapped.scene["fpv"].data.output["rgb"][ve, ..., :3].cpu().numpy()
        img = np.ascontiguousarray(frame[..., ::-1])  # RGB -> BGR
        o = obs["policy"][ve].detach().cpu().numpy()
        now = float(unwrapped.episode_length_buf[ve]) * float(unwrapped.step_dt)
        t_fix = getattr(unwrapped, "_live_assoc_time", None)
        on_det = t_fix is not None and (now - float(t_fix[ve])) <= _hold_s
        def poly(sl, color, thick):
            pts = []
            for k in range(4):
                u, v, vis = o[sl + 3 * k], o[sl + 3 * k + 1], o[sl + 3 * k + 2]
                pts.append((int(u * _w), int(v * _h), vis > 0.5))
            for k in range(4):
                a, b = pts[k], pts[(k + 1) % 4]
                cv2.line(img, a[:2], b[:2], color, thick, cv2.LINE_AA)
            for x, y, vis in pts:
                cv2.circle(img, (x, y), 5, color, -1 if vis else 1, cv2.LINE_AA)
        poly(21, (255, 160, 0), 1)                       # look-ahead gate: map (blue)
        # every future gate perception has SEEN recently (deploy-association sightings), cyan
        s_uv = getattr(unwrapped, "_live_seen_uv", None); s_t = getattr(unwrapped, "_live_seen_time", None)
        if s_uv is not None and s_t is not None:
            gi = int(command.next_gate_idx[ve])
            for gg in range(gi + 1, min(gi + 4, s_uv.shape[1])):
                tt = float(s_t[ve, gg])
                if tt == float("-inf") or now - tt > 1.0:
                    continue
                pts = [(int(float(s_uv[ve, gg, k, 0]) * _w), int(float(s_uv[ve, gg, k, 1]) * _h)) for k in range(4)]
                for k in range(4):
                    cv2.line(img, pts[k], pts[(k + 1) % 4], (255, 255, 0), 1, cv2.LINE_AA)
                cv2.putText(img, f"seen +{gg - gi} ({now - tt:.1f}s)", (pts[0][0] + 4, pts[0][1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1, cv2.LINE_AA)
        poly(9, (0, 220, 0) if on_det else (0, 200, 255), 2)  # target: detection (green) / map (yellow)
        spd = float(torch.norm(robot.data.root_lin_vel_w[ve]))
        g = int(command.gates_passed_count[ve])
        hud = f"t {now:5.2f}s  gate {g:2d}/{num_gates}  {spd:4.1f} m/s  target: {'YOLO detection' if on_det else 'map projection'}"
        cv2.rectangle(img, (0, 0), (_w, 26), (0, 0, 0), -1)
        cv2.putText(img, hud, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "live perception, exact ego  |  green = accepted detection, yellow = map fallback, blue = next gate (map), cyan = seen future gates",
                    (8, _h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
        video[ve].write(img)

    gpn_dump = None
    if args_cli.dump_gpn_dataset:
        from drone_racer.perception.gpn_dataset import GpnDatasetDumper
        gpn_dump = GpnDatasetDumper(unwrapped, command, args_cli.dump_gpn_dataset,
                                    {"task": args_cli.task, "checkpoint": args_cli.checkpoint, "seed": args_cli.seed},
                                    max_samples=args_cli.dump_max_samples)
    gpn_probe = None
    if args_cli.gpn_probe:
        from drone_racer.perception.gpn_probe import GpnProbe
        gpn_probe = GpnProbe(unwrapped, command, vel_noise_mps=args_cli.gpn_vel_noise)
        print(f"[INFO] GPN probe on, velocity noise {args_cli.gpn_vel_noise} m/s", flush=True)

    fm_pos = torch.zeros(args_cli.num_envs, 3, device=device)
    fm_vel = torch.zeros(args_cli.num_envs, 3, device=device)
    fm_quat = torch.zeros(args_cli.num_envs, 4, device=device)
    fm_tgt = torch.zeros(args_cli.num_envs, dtype=torch.long, device=device)
    fm_step = torch.full((args_cli.num_envs,), -1, dtype=torch.long, device=device)
    for step in range(horizon * args_cli.laps):
        with torch.inference_mode():
            if args_cli.trajectory_out:
                trajectory_observation.append(
                    obs["policy"][:trajectory_envs].cpu().numpy()
                )
            action = ac.act(obs) if args_cli.stochastic else policy(obs)
            live = ~settled
            live_action = action[live]
            action_violation_count += int((live_action.abs() > 1.0).sum())
            action_sample_count += int(live_action.numel())
            if live_action.numel():
                action_abs_max = torch.maximum(
                    action_abs_max, live_action.abs().max(dim=0).values
                )
            if args_cli.failure_map:
                keep = (~settled).unsqueeze(-1)
                fm_pos = torch.where(keep, robot.data.root_pos_w - unwrapped.scene.env_origins, fm_pos)
                fm_vel = torch.where(keep, robot.data.root_lin_vel_w, fm_vel)
                fm_quat = torch.where(keep, robot.data.root_quat_w, fm_quat)
                fm_tgt = torch.where(~settled, command.next_gate_idx.long(), fm_tgt)
            obs, _, dones, _ = env.step(action)
            # recurrent policies: drop the hidden state of envs that just reset
            if hasattr(runner.alg.policy, "reset"):
                runner.alg.policy.reset(dones)
        if video is not None:
            _draw_video_frame(step)
        if gpn_probe is not None:
            gpn_probe.update(~settled, obs["policy"])
        if gpn_dump is not None:
            gpn_dump.update(~settled)

        if args_cli.trajectory_out:
            trajectory_position.append(
                (
                    robot.data.root_pos_w[:trajectory_envs]
                    - unwrapped.scene.env_origins[:trajectory_envs]
                )
                .cpu()
                .numpy()
            )
            trajectory_orientation.append(
                robot.data.root_quat_w[:trajectory_envs].cpu().numpy()
            )
            trajectory_velocity.append(
                robot.data.root_lin_vel_w[:trajectory_envs].cpu().numpy()
            )
            trajectory_omega.append(
                robot.data.root_ang_vel_b[:trajectory_envs].cpu().numpy()
            )
            trajectory_action.append(torch.tanh(action[:trajectory_envs]).cpu().numpy())
            trajectory_gate.append(
                command.gates_passed_count[:trajectory_envs].cpu().numpy()
            )

        live = ~settled
        spd = torch.norm(robot.data.root_lin_vel_w, dim=-1)
        alt = robot.data.root_pos_w[:, 2] - unwrapped.scene.env_origins[:, 2]
        speed_sum = torch.where(live, speed_sum + spd, speed_sum)
        speed_max = torch.where(live, torch.maximum(speed_max, spd), speed_max)
        alt_min = torch.where(live, torch.minimum(alt_min, alt), alt_min)
        alt_max = torch.where(live, torch.maximum(alt_max, alt), alt_max)
        for i, name in enumerate(term_names, start=1):
            fired = live & unwrapped.termination_manager.get_term(name) & (cause == 0)
            cause = torch.where(fired, torch.full_like(cause, i), cause)
        passed = command.gates_passed_count.long()
        # Record the finish the step it happens, before a reset zeroes the count.
        newly_done = live & (finish_step < 0) & (passed >= num_gates)
        finish_step = torch.where(newly_done, steps_alive + 1, finish_step)
        gates = torch.where(live, torch.maximum(gates, passed), gates)
        steps_alive = torch.where(live, steps_alive + 1, steps_alive)
        fm_step = torch.where(live & dones.bool() & (fm_step < 0), steps_alive, fm_step)
        settled |= dones.bool()
        if bool(settled.all()):
            break

    print(
        f"[INFO] {int(settled.sum())}/{args_cli.num_envs} attempts ended within the window; "
        f"the rest are scored on where they had got to."
    )

    gates = gates.cpu()
    finished = finish_step[finish_step >= 0].float().cpu() * dt

    print(
        f"\npad-start evaluation, one attempt each over {args_cli.num_envs} environments"
        f"{' with deployment sensor noise' if args_cli.noise else ' (clean sensors)'}"
    )
    print(
        f"  gates reached : mean {gates.float().mean():.2f} of {num_gates}, "
        f"median {gates.median().item()}, best {gates.max().item()}"
    )
    for k in (1, 2, 3, 5, 8, 12, num_gates):
        print(f"    >= {k:2d} gates : {100.0 * (gates >= k).float().mean():5.1f}%")

    # Where the attempts actually die. The survival curve alone says how far a
    # policy gets; its biggest single-step drop says which leg to spend the
    # next stage on, and that is a different question with a different answer.
    # A curriculum aimed at the wrong gate is indistinguishable from no
    # curriculum at all.
    survival = [(gates >= k).float().mean().item() for k in range(num_gates + 1)]
    if args_cli.failure_map:
        import json as _json
        q = fm_quat.cpu()
        yaw = torch.rad2deg(torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2)))
        causes, pos, vel, tgt, fstep = cause.cpu(), fm_pos.cpu(), fm_vel.cpu(), fm_tgt.cpu(), fm_step.cpu()
        records = []
        for e in range(args_cli.num_envs):
            c = int(causes[e])
            records.append({
                "env": e, "gates": int(gates[e]), "target": int(tgt[e]),
                "cause": term_names[c - 1] if c > 0 else "none",
                "t_s": round(float(fstep[e]) * dt, 2) if int(fstep[e]) >= 0 else None,
                "pos": [round(float(v), 2) for v in pos[e]], "vel": [round(float(v), 2) for v in vel[e]],
                "speed": round(float(vel[e].norm()), 2), "yaw_deg": round(float(yaw[e]), 1),
            })
        with open(args_cli.failure_map, "w") as f:
            _json.dump({"task": args_cli.task, "checkpoint": args_cli.checkpoint, "num_gates": num_gates, "records": records}, f)
        print(f"[INFO] failure map: {len(records)} attempts -> {args_cli.failure_map}", flush=True)
    losses = [(k, survival[k - 1] - survival[k]) for k in range(1, num_gates + 1)]
    cliff_gate, cliff_loss = max(losses, key=lambda kv: kv[1])
    print("  attempts lost per gate (share of all attempts that stop there):")
    print(
        "    "
        + "  ".join(f"g{k}:{100 * loss:.0f}%" for k, loss in losses if loss >= 0.02)
        or "    (none above 2%)"
    )
    print(
        f"  worst leg     : gate {cliff_gate}, {100 * cliff_loss:.1f}% of all attempts end there"
    )

    cause_c = cause.cpu()
    print("  how attempts ended:")
    for i, name in enumerate(["(still flying)"] + term_names):
        n = int((cause_c == i).sum())
        if n:
            print(f"    {name:16s} {100.0 * n / args_cli.num_envs:5.1f}%")
    mean_speed = (speed_sum / steps_alive.clamp_min(1)).cpu()
    route_length_m = 255.0
    target_route_speed = route_length_m / args_cli.target_lap_s
    print(
        f"  speed         : mean {mean_speed.mean():.1f} m/s, peak {speed_max.max():.1f} m/s "
        f"(a {args_cli.target_lap_s:g} s lap needs {target_route_speed:.1f} m/s "
        "mean along the gate polyline)"
    )
    print(
        f"  altitude      : {alt_min.min():.1f} .. {alt_max.max():.1f} m "
        f"(gate opening centres span 1.36 .. 7.05 m)"
    )
    action_violation_fraction = action_violation_count / max(action_sample_count, 1)
    print(
        f"  action bounds : {100.0 * action_violation_fraction:.4f}% pre-clip violations, "
        f"max {action_abs_max.cpu().tolist()}"
    )
    if finished.numel():
        print(
            f"  finished      : {finished.numel()} attempts, "
            f"lap {finished.min():.2f} s (best) / {finished.mean():.2f} s (mean)"
        )
        print(
            f"  under target  : "
            f"{100.0 * (finished < args_cli.target_lap_s).float().mean():.1f}% "
            f"of finishers (< {args_cli.target_lap_s:g} s)"
        )
    else:
        print("  finished      : none — no attempt completed all 17 gates")

    # One machine-readable line, so an orchestrator can gate a curriculum on
    # the pad-start result instead of on the training curve — which is the
    # mistake that let a regressing run continue for 420 iterations.
    summary = {
        "checkpoint": resume_path,
        "task": args_cli.task,
        "attempts": int(args_cli.num_envs),
        "seed": int(args_cli.seed),
        "noise": bool(args_cli.noise),
        "stochastic": bool(args_cli.stochastic),
        "std_scale": float(args_cli.std_scale),
        "mean_gates": float(gates.float().mean()),
        "median_gates": int(gates.median()),
        "best_gates": int(gates.max()),
        "frac_complete": float((gates >= num_gates).float().mean()),
        "finishers": int(finished.numel()),
        "best_lap_s": float(finished.min()) if finished.numel() else None,
        "mean_lap_s": float(finished.mean()) if finished.numel() else None,
        "target_lap_s": float(args_cli.target_lap_s),
        "frac_finishers_under_target": (
            float((finished < args_cli.target_lap_s).float().mean())
            if finished.numel()
            else 0.0
        ),
        "worst_gate": int(cliff_gate),
        "worst_gate_loss": float(cliff_loss),
        "action_violation_fraction": action_violation_fraction,
        "action_abs_max": action_abs_max.cpu().tolist(),
        "termination_fraction": {
            name: float((cause_c == index).float().mean())
            for index, name in enumerate(term_names, start=1)
        },
        "still_flying_fraction": float((cause_c == 0).float().mean()),
        "survival": [round(v, 4) for v in survival],
    }
    live_stats = getattr(env.unwrapped, "_live_stats", None)
    if live_stats:
        lp = {k: (round(float(v), 3) if isinstance(v, float) else int(v)) for k, v in live_stats.items()}
        if lp.get("err_steps"):
            lp["ego_err_mean_m"] = round(lp["err_abs_sum"] / lp["err_steps"], 3)
            lp["ego_err_frac_gt_0p3"] = round(lp["err_gt_0p3"] / lp["err_steps"], 4)
        if lp.get("fixes"):
            lp["ego_err_at_fix_mean_m"] = round(lp["fix_err_abs_sum"] / lp["fixes"], 3)
        lp["assoc_rate_per_tick"] = round(lp["associated"] / max(lp["ticks"], 1), 4)
        lp["det_frames_per_tick"] = round(lp["frames_with_det"] / max(lp["ticks"], 1), 4)
        lp["det_used_frac_steps"] = round(lp["used_det"] / max(lp["steps"], 1), 4)
        summary["live_perception"] = lp
    print("PADEVAL_JSON " + json.dumps(summary), flush=True)
    if args_cli.json_out:
        with open(args_cli.json_out, "w") as f:
            json.dump(summary, f, indent=2)
    if args_cli.trajectory_out and trajectory_position:
        candidate_finish = finish_step[:trajectory_envs]
        if bool((candidate_finish >= 0).any()):
            masked = torch.where(
                candidate_finish >= 0,
                candidate_finish,
                torch.full_like(candidate_finish, horizon + 1),
            )
            env_index = int(masked.argmin())
            steps = int(candidate_finish[env_index])
            completed = True
        else:
            env_index = int(gates[:trajectory_envs].argmax())
            steps = int(steps_alive[env_index])
            completed = False
        steps = max(1, min(steps, len(trajectory_position)))
        np.savez_compressed(
            args_cli.trajectory_out,
            time_s=np.arange(steps, dtype=np.float32) * dt,
            position_enu=np.stack(trajectory_position)[:steps, env_index],
            orientation_wxyz=np.stack(trajectory_orientation)[:steps, env_index],
            velocity_enu=np.stack(trajectory_velocity)[:steps, env_index],
            omega_flu=np.stack(trajectory_omega)[:steps, env_index],
            observation=np.stack(trajectory_observation)[:steps, env_index],
            action=np.stack(trajectory_action)[:steps, env_index],
            gates_passed=np.stack(trajectory_gate)[:steps, env_index],
            completed=np.asarray(completed),
        )
        print(
            f"[INFO] trajectory: {args_cli.trajectory_out} ({steps} samples, completed={completed})"
        )

    if video is not None:
        for _ve, _vw in video.items():
            _vw.release()
        try:
            _g = command.gates_passed_count.cpu().numpy()
            _fs = finish_step.cpu().numpy() if "finish_step" in dir() else None
            for _ve in _video_envs:
                print(f"[VIDEO] env {_ve}: gates {int(_g[_ve])}"
                      + (f" finished_at_step {int(_fs[_ve])}" if _fs is not None else ""), flush=True)
        except Exception as _e:  # noqa: BLE001
            print(f"[VIDEO] per-env summary unavailable: {_e}", flush=True)
        print(f"[INFO] video written: {args_cli.video_out} envs {_video_envs}", flush=True)
    if gpn_probe is not None:
        gpn_probe.dump(args_cli.gpn_probe)
    if gpn_dump is not None:
        gpn_dump.close()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
