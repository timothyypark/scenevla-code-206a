"""Episodic PPO on the Costa Mesa course, with actual Betaflight in every rollout.

Optimize only after firmware has disarmed. Each batch uses one frozen actor;
failed transports are retained and excluded, never turned into training data.
The warm start and fixed observation normalizer are explicit in the manifest.
"""

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def advantages(
    rewards: torch.Tensor, values: torch.Tensor, bootstrap: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    result = torch.zeros_like(rewards)
    next_value, carry = bootstrap, torch.zeros_like(bootstrap)
    for index in reversed(range(len(rewards))):
        delta = rewards[index] + 0.9975 * next_value - values[index]
        carry = delta + 0.9975 * 0.9025 * carry
        result[index] = carry
        next_value = values[index]
    return result, result + values


def rollout_data(
    output: Path, actor: torch.jit.ScriptModule, critic: nn.Module, std: torch.Tensor
) -> dict[str, torch.Tensor]:
    report = json.loads((output / "report.json").read_text())
    assert report["transport_completed"] and not report["changed_inputs"]
    assert report["reward_count"] > 1
    with np.load(output / "trace.npz") as trace:
        samples = torch.tensor(trace["policy_samples"], dtype=torch.float32)
        rewards = torch.tensor(trace["rewards"], dtype=torch.float32)
        terminal = torch.tensor(trace["terminal_observation"], dtype=torch.float32)
    assert len(samples) == len(rewards) and torch.isfinite(samples).all()
    obs, actions = samples[:, 1:40], samples[:, 40:44]
    with torch.no_grad():
        means = actor(obs)
        generator = torch.Generator(device="cpu").manual_seed(report["seed"])
        noise = torch.cat(
            [torch.randn((1, 4), generator=generator) for _ in range(len(obs))]
        )
        torch.testing.assert_close(actions, means + std * noise, atol=5e-5, rtol=1e-5)
        values = critic(obs).flatten()
        bootstrap = (
            critic(terminal[None]).flatten()[0]
            if report["policy_termination"] == "time_out"
            else torch.tensor(0.0)
        )
        advantage, returns = advantages(rewards, values, bootstrap)
        log_prob = Normal(means, std).log_prob(actions).sum(-1)
    return {
        "obs": obs,
        "actions": actions,
        "log_prob": log_prob,
        "advantage": advantage,
        "returns": returns,
        "rewards": rewards,
    }


def update_policy(
    actor: torch.jit.ScriptModule,
    critic: nn.Module,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    data: dict[str, torch.Tensor],
    std: torch.Tensor,
) -> dict[str, float]:
    advantage = data["advantage"]
    advantage = (advantage - advantage.mean()) / advantage.std().clamp_min(1e-8)
    initial = torch.cat([p.detach().flatten().clone() for p in actor.parameters()])
    losses, value_losses, divergences, clipped = [], [], [], []
    stop = False
    for _ in range(4):
        for ids in torch.randperm(len(advantage)).split(256):
            new_log_prob = (
                Normal(actor(data["obs"][ids]), std)
                .log_prob(data["actions"][ids])
                .sum(-1)
            )
            log_ratio = new_log_prob - data["log_prob"][ids]
            ratio = log_ratio.exp()
            divergence = ((ratio - 1) - log_ratio).mean()
            assert torch.isfinite(divergence)
            if float(divergence.detach()) > 0.015:
                stop = True
                break
            loss = -torch.minimum(
                ratio * advantage[ids], ratio.clamp(0.8, 1.2) * advantage[ids]
            ).mean()
            actor_optimizer.zero_grad()
            loss.backward()
            gradient = nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            assert torch.isfinite(gradient)
            actor_optimizer.step()
            value_loss = (
                (critic(data["obs"][ids]).flatten() - data["returns"][ids])
                .square()
                .mean()
            )
            critic_optimizer.zero_grad()
            value_loss.backward()
            gradient = nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            assert torch.isfinite(gradient)
            critic_optimizer.step()
            losses.append(float(loss.detach()))
            value_losses.append(float(value_loss.detach()))
            divergences.append(float(divergence.detach()))
            clipped.append(float(((ratio - 1).abs() > 0.2).float().mean().detach()))
        if stop:
            break
    final = torch.cat([p.detach().flatten() for p in actor.parameters()])
    assert losses and torch.isfinite(final).all()
    return {
        "samples": len(advantage),
        "optimizer_steps": len(losses),
        "policy_loss": float(np.mean(losses)),
        "value_loss": float(np.mean(value_losses)),
        "mean_approximate_kl": float(np.mean(divergences)),
        "clip_fraction": float(np.mean(clipped)),
        "actor_parameter_change_l2": float((final - initial).norm()),
        "kl_early_stop": stop,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["actor", "model", "source", "eeprom", "flightstack-sitl", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--episodes-per-update", type=int, default=4)
    parser.add_argument("--duration", type=float, default=120)
    parser.add_argument("--port-offset", type=int, default=4600)
    parser.add_argument("--seed", type=int, default=20260970)
    parser.add_argument("--domain-randomization", action="store_true")
    parser.add_argument("--gate-position-m", type=float, default=0.0)
    parser.add_argument("--gate-yaw-deg", type=float, default=0.0)
    parser.add_argument("--course-scale-fraction", type=float, default=0.0)
    parser.add_argument("--timing-role", choices=["clean", "train"], default="clean")
    parser.add_argument("--resume-state", type=Path)
    parser.add_argument(
        "--curriculum-gates", type=int, nargs="+", default=list(range(11))
    )
    parser.add_argument(
        "--stop-utc",
        default="",
        help="Optional ISO-8601 UTC deadline; otherwise run all updates",
    )
    args = parser.parse_args()
    assert args.updates > 0 and args.episodes_per_update >= 2
    assert args.curriculum_gates and all(
        0 <= gate < 11 for gate in args.curriculum_gates
    )
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    actor = torch.jit.load(str(args.actor), map_location="cpu").eval()
    normalizer = copy.deepcopy(dict(actor.named_children())["0"])
    critic = nn.Sequential(
        normalizer,
        nn.Linear(39, 128),
        nn.ELU(),
        nn.Linear(128, 128),
        nn.ELU(),
        nn.Linear(128, 1),
    ).eval()
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=3e-5)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4)
    resume_update = 0
    if args.resume_state:
        state = torch.load(args.resume_state, map_location="cpu", weights_only=True)
        current_state = actor.state_dict()
        assert current_state.keys() == state["actor"].keys()
        for name, value in current_state.items():
            torch.testing.assert_close(value, state["actor"][name], atol=0, rtol=0)
        critic.load_state_dict(state["critic"])
        actor_optimizer.load_state_dict(state["actor_optimizer"])
        critic_optimizer.load_state_dict(state["critic_optimizer"])
        torch.set_rng_state(state["rng"])
        resume_update = state["update"]
    std = torch.tensor([0.08, 0.08, 0.06, 0.04])
    current = output / "actor_000.pt"
    torch.jit.save(actor, str(current))
    manifest = {
        "scope": "Learning on actual Betaflight-controlled Costa Mesa rollouts; ideal estimator, calibrated geometric projections, native 8 kHz plant, 50 Hz RC. No physical-transfer qualification.",
        "warm_start": str(args.actor.resolve()),
        "warm_start_sha256": sha256(args.actor),
        "resume_state_sha256": sha256(args.resume_state) if args.resume_state else None,
        "resume_update": resume_update,
        "arguments": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "trainer_sha256": sha256(Path(__file__)),
        "policy_std": std.tolist(),
        "actor_lr": 3e-5,
        "critic_lr": 3e-4,
        "gamma": 0.9975,
        "gae_lambda": 0.9025,
        "clip": 0.2,
        "epochs": 4,
        "batch_size": 256,
        "kl_early_stop_threshold": 0.015,
        "reset_schedule": "Every fourth episode starts at the surveyed timing line; others cycle the explicitly listed physical first-lap gate indices. All use independent declared small pose/velocity jitter.",
        "reward": "2 * target-distance reduction + 10 * ordered crossing - 0.001 per 20 ms - 20 failure or 5 stall - 0.002 * squared raw-action excess",
        "domain": "Nominal or declared per-episode physical uncertainty, selected by --domain-randomization. Sensor timing role is explicit; validation and reserved recordings are never used for training.",
        "uncertainty_ranges": {
            "voltage": [22, 25],
            "mass_kg": [1.625, 1.71],
            "kf": [7.5e-6, 7.7e-6],
            "torque_coefficient_m": [0.012, 0.015],
            "tau_up_s": [0.005, 0.008],
            "tau_down_s": [0.010, 0.016],
            "drag_xy_per_s": [0.30, 0.33],
            "roll_torque_scale": [0.4, 0.6],
            "pitch_torque_scale": "unmeasured, fixed at 1",
        },
        "normalization": "Frozen warm-start observation normalization. Explicit resume restores matching actor/critic/optimizer/RNG state; otherwise critic and optimizers are fresh.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    records = []
    deadline = (
        datetime.fromisoformat(args.stop_utc)
        if args.stop_utc
        else datetime.max.replace(tzinfo=UTC)
    )
    for update in range(args.updates):
        episodes, episode_reports = [], []
        for episode in range(args.episodes_per_update):
            if datetime.now(UTC) >= deadline:
                break
            number = update * args.episodes_per_update + episode
            gate = args.curriculum_gates[
                (number - number // 4 - 1) % len(args.curriculum_gates)
            ]
            start = "handoff" if number % 4 == 0 else "approach"
            destination = output / f"rollout_{number:03d}"
            command = [
                "uv",
                "run",
                "--no-project",
                "--python",
                sys.executable,
                "python",
                "-u",
                str(
                    Path(__file__).resolve().parents[1]
                    / "drone_racer/interfaces/evaluate_sitl_policy.py"
                ),
                "--actor",
                str(current),
                "--output",
                str(destination),
                "--duration",
                str(args.duration),
                "--port-offset",
                str(args.port_offset),
                "--start",
                start,
                "--gate",
                str(gate),
                "--jitter",
                "--seed",
                str(args.seed + number),
                "--action-noise-std",
                *map(str, std.tolist()),
            ]
            for name in ["model", "source", "eeprom", "flightstack_sitl"]:
                command.extend(
                    ["--" + name.replace("_", "-"), str(getattr(args, name).resolve())]
                )
            command.extend(["--timing-role", args.timing_role])
            command.extend(
                [
                    "--gate-position-m",
                    str(args.gate_position_m),
                    "--gate-yaw-deg",
                    str(args.gate_yaw_deg),
                    "--course-scale-fraction",
                    str(args.course_scale_fraction),
                ]
            )
            if args.domain_randomization:
                command.append("--domain-randomization")
            with (output / f"rollout_{number:03d}.log").open("w") as log:
                result = subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=os.environ.copy(),
                    cwd=Path(__file__).resolve().parents[1],
                    check=False,
                )
            report_path = destination / "report.json"
            report: dict = (
                json.loads(report_path.read_text())
                if report_path.exists()
                else {"failure": "collector exited without report"}
            )
            row = {
                "rollout": number,
                "exit_code": result.returncode,
                "actor_sha256": sha256(current),
                "start": start,
                "gate": gate,
                **{
                    k: report.get(k)
                    for k in [
                        "transport_completed",
                        "policy_termination",
                        "gates",
                        "simulated_s",
                        "failure",
                    ]
                },
            }
            episode_reports.append(row)
            print(json.dumps(row), flush=True)
            if result.returncode == 0 and report.get("transport_completed"):
                assert report["hashes"][str(current)] == sha256(current)
                episodes.append(rollout_data(destination, actor, critic, std))
        record = {
            "update": update + 1,
            "total_update": resume_update + update + 1,
            "episodes": episode_reports,
            "accepted_episodes": len(episodes),
        }
        if len(episodes) >= 2:
            data = {
                key: torch.cat([item[key] for item in episodes]) for key in episodes[0]
            }
            record["optimization"] = update_policy(
                actor, critic, actor_optimizer, critic_optimizer, data, std
            )
            current = output / f"actor_{update + 1:03d}.pt"
            torch.jit.save(actor, str(current))
            torch.save(
                {
                    "actor": actor.state_dict(),
                    "critic": critic.state_dict(),
                    "actor_optimizer": actor_optimizer.state_dict(),
                    "critic_optimizer": critic_optimizer.state_dict(),
                    "rng": torch.get_rng_state(),
                    "update": resume_update + update + 1,
                },
                output / "training_state.pt",
            )
            record["actor_sha256"] = sha256(current)
        records.append(record)
        (output / "progress.json").write_text(json.dumps(records, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        if datetime.now(UTC) >= deadline:
            break
    (output / "finished.json").write_text(
        json.dumps(
            {
                "finished_utc": datetime.now(UTC).isoformat(),
                "latest_actor": str(current),
                "actor_sha256": sha256(current),
                "updates_with_learning": sum("optimization" in row for row in records),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
