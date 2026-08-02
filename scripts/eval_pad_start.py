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
    for step in range(horizon * args_cli.laps):
        with torch.inference_mode():
            if args_cli.trajectory_out:
                trajectory_observation.append(
                    obs["policy"][:trajectory_envs].cpu().numpy()
                )
            action = policy(obs)
            live = ~settled
            live_action = action[live]
            action_violation_count += int((live_action.abs() > 1.0).sum())
            action_sample_count += int(live_action.numel())
            if live_action.numel():
                action_abs_max = torch.maximum(
                    action_abs_max, live_action.abs().max(dim=0).values
                )
            obs, _, dones, _ = env.step(action)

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

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
