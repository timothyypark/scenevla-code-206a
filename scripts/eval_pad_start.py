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
Those two numbers are the goal — 17 gates, under 12 s — so they are the two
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

parser = argparse.ArgumentParser(description="Evaluate a Q2 checkpoint from the launch pad.")
parser.add_argument("--num_envs", type=int, default=128, help="Parallel race attempts.")
parser.add_argument("--task", type=str, default="Isaac-Drone-Racer-Q2-Play-v12", help="Play task id.")
parser.add_argument("--laps", type=int, default=1, help="Episodes to run per environment.")
parser.add_argument("--json_out", type=str, default=None,
                    help="Also write the summary JSON to this path.")
parser.add_argument("--noise", action="store_true", default=False,
                    help="Keep deployment sensor noise on. Off by default so the number "
                         "isolates the policy; turn it on to predict the live run.")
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
    raise SystemExit("--checkpoint is required: this evaluates one specific checkpoint.")

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import json  # noqa: E402
import os  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import drone_racer  # noqa: F401, E402


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.observations.policy.enable_corruption = bool(args_cli.noise)

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    resume_path = os.path.abspath(args_cli.checkpoint)
    print(f"[INFO] checkpoint: {resume_path}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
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

    obs = env.get_observations()
    for step in range(horizon * args_cli.laps):
        with torch.inference_mode():
            obs, _, dones, _ = env.step(policy(obs))

        live = ~settled
        passed = command.gates_passed_count.long()
        # Record the finish the step it happens, before a reset zeroes the count.
        newly_done = live & (finish_step < 0) & (passed >= num_gates)
        finish_step = torch.where(newly_done, steps_alive + 1, finish_step)
        gates = torch.where(live, torch.maximum(gates, passed), gates)
        steps_alive = torch.where(live, steps_alive + 1, steps_alive)
        settled |= dones.bool()
        if bool(settled.all()):
            break

    print(f"[INFO] {int(settled.sum())}/{args_cli.num_envs} attempts ended within the window; "
          f"the rest are scored on where they had got to.")

    gates = gates.cpu()
    finished = finish_step[finish_step >= 0].float().cpu() * dt

    print(f"\npad-start evaluation, one attempt each over {args_cli.num_envs} environments"
          f"{' with deployment sensor noise' if args_cli.noise else ' (clean sensors)'}")
    print(f"  gates reached : mean {gates.float().mean():.2f} of {num_gates}, "
          f"median {gates.median().item()}, best {gates.max().item()}")
    for k in (1, 2, 3, 5, 8, 12, num_gates):
        print(f"    >= {k:2d} gates : {100.0 * (gates >= k).float().mean():5.1f}%")

    # Where the attempts actually die. The survival curve alone says how far a
    # policy gets; its biggest single-step drop says which leg to spend the
    # next stage on, and that is a different question with a different answer.
    # A curriculum aimed at the wrong gate is indistinguishable from no
    # curriculum at all.
    survival = [(gates >= k).float().mean().item() for k in range(0, num_gates + 1)]
    losses = [(k, survival[k - 1] - survival[k]) for k in range(1, num_gates + 1)]
    cliff_gate, cliff_loss = max(losses, key=lambda kv: kv[1])
    print("  attempts lost per gate (share of all attempts that stop there):")
    print("    " + "  ".join(
        f"g{k}:{100 * loss:.0f}%" for k, loss in losses if loss >= 0.02
    ) or "    (none above 2%)")
    print(f"  worst leg     : gate {cliff_gate}, {100 * cliff_loss:.1f}% of all attempts end there")
    if finished.numel():
        print(f"  finished      : {finished.numel()} attempts, "
              f"lap {finished.min():.2f} s (best) / {finished.mean():.2f} s (mean)")
        print(f"  under 12 s    : {100.0 * (finished < 12.0).float().mean():.1f}% of finishers")
    else:
        print("  finished      : none — no attempt completed all 17 gates")

    # One machine-readable line, so an orchestrator can gate a curriculum on
    # the pad-start result instead of on the training curve — which is the
    # mistake that let a regressing run continue for 420 iterations.
    summary = {
        "checkpoint": resume_path,
        "task": args_cli.task,
        "attempts": int(args_cli.num_envs),
        "noise": bool(args_cli.noise),
        "mean_gates": float(gates.float().mean()),
        "median_gates": int(gates.median()),
        "best_gates": int(gates.max()),
        "frac_complete": float((gates >= num_gates).float().mean()),
        "finishers": int(finished.numel()),
        "best_lap_s": float(finished.min()) if finished.numel() else None,
        "mean_lap_s": float(finished.mean()) if finished.numel() else None,
        "worst_gate": int(cliff_gate),
        "worst_gate_loss": float(cliff_loss),
        "survival": [round(v, 4) for v in survival],
    }
    print("PADEVAL_JSON " + json.dumps(summary), flush=True)
    if args_cli.json_out:
        with open(args_cli.json_out, "w") as f:
            json.dump(summary, f, indent=2)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
