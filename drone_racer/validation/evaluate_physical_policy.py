# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Evaluate first episodes and export the actual normalized physical actor."""

import argparse
import faulthandler
import hashlib
import json
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--initialize-hover", action="store_true")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--num-envs", type=int, default=128)
parser.add_argument("--seed", type=int, default=20260921)
parser.add_argument("--start", choices=["approaches", "handoff"], default="approaches")
parser.add_argument(
    "--timing-role",
    choices=["clean", "train", "validation_stress", "reserved"],
    default="clean",
)
parser.add_argument("--randomized-plant", action="store_true")
parser.add_argument("--sitl-start-report", type=Path)
parser.add_argument("--stochastic", action="store_true")
args = parser.parse_args()
assert bool(args.checkpoint) != args.initialize_hover
args.output.mkdir(parents=True, exist_ok=False)
input_paths = {Path(__file__).resolve()}
input_paths.update(Path("drone_racer").rglob("*.py"))
input_paths.update(
    p for p in Path("calibrations/aigp_drone691460").rglob("*") if p.is_file()
)
input_paths.update(Path("docs/validation_20260920").glob("*_candidate.json"))
input_paths.add(Path("drone_racer/tracks/aigp_handoff.yaml"))
if args.checkpoint:
    input_paths.add(args.checkpoint.resolve())
if args.sitl_start_report:
    assert args.num_envs == 1 and not args.randomized_plant
    input_paths.add(args.sitl_start_report.resolve())
input_hashes = {
    str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(input_paths)
}
(args.output / "inputs.json").write_text(json.dumps(input_hashes, indent=2) + "\n")
launcher = AppLauncher(headless=True, device="cuda:0")
assert sys.__stdout__ is not None and sys.__stderr__ is not None
sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
faulthandler.dump_traceback_later(90, repeat=True)
result = 1
try:
    import numpy as np
    import torch
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.utils import class_to_dict
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    from drone_racer.envs.agents.physical_ppo_cfg import PhysicalRunnerCfg
    from drone_racer.envs.physical_training import PhysicalTrainingEnvCfg
    from drone_racer.mdp.commands import GateTargetingCommand
    from drone_racer.mdp.physical_actions import PhysicalRateAction

    class ForceRecordingAction(PhysicalRateAction):
        def __init__(self, cfg, env) -> None:
            super().__init__(cfg, env)
            self.first_episode_active = torch.zeros(
                self.num_envs, device=self.device, dtype=torch.bool
            )
            self.force_statistics = torch.zeros(self.num_envs, 4, device=self.device)

        def apply_actions(self) -> None:
            super().apply_actions()
            collective = (self.kf * self.rotor_speed.square()).sum(-1)
            sample = torch.stack(
                [
                    torch.ones_like(collective),
                    self.wrench_saturation.float(),
                    collective / self.mass,
                    (self.force[:, 0, 2] - collective) / self.mass,
                ],
                -1,
            )
            self.force_statistics += self.first_episode_active[:, None] * sample

    class EvaluationEnv(ManagerBasedRLEnv):
        recording: bool = False
        episodes: dict[int, dict[str, Any]]

        def _reset_idx(self, env_ids: Sequence[int]) -> None:
            if self.recording:
                command = self.command_manager.get_term("target")
                control = self.action_manager.get_term("control_action")
                assert isinstance(command, GateTargetingCommand)
                assert isinstance(control, ForceRecordingAction)
                for index in torch.as_tensor(env_ids).tolist():
                    if index not in self.episodes:
                        statistics = control.force_statistics[index]
                        self.episodes[index] = {
                            "env_id": index,
                            "duration_s": self.episode_length_buf[index].item()
                            * self.step_dt,
                            "gates": int(command.gates_passed_count[index]),
                            "completed": bool(command.track_completed[index]),
                            "termination": [
                                name
                                for name in self.termination_manager.active_terms
                                if self.termination_manager.get_term(name)[index]
                            ],
                            "final_position_local_m": (
                                command.robot.data.root_pos_w[index]
                                - self.scene.env_origins[index]
                            ).tolist(),
                            "allocation_saturation_fraction": float(
                                statistics[1] / statistics[0]
                            ),
                            "mean_requested_collective_mps2": float(
                                statistics[2] / statistics[0]
                            ),
                            "mean_allocation_collective_change_mps2": float(
                                statistics[3] / statistics[0]
                            ),
                        }
                        control.first_episode_active[index] = False
            super()._reset_idx(env_ids)

    cfg = PhysicalTrainingEnvCfg()
    cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    cfg.actions.control_action.class_type = ForceRecordingAction
    cfg.actions.control_action.domain_randomization = args.randomized_plant
    cfg.observations.policy.physical.params["timing_role"] = args.timing_role
    if args.start == "handoff":
        cfg.commands.target.pad_start_frac = 1.0
        cfg.commands.target.pad_pose_range = (
            (-0.3, 0.3),
            (-0.2, 0.2),
            (-0.15, 0.15),
            (-0.05, 0.05),
            (-0.05, 0.05),
            (-0.15, 0.15),
        )
        cfg.commands.target.pad_velocity_range = (
            (-0.1, 0.1),
            (-0.1, 0.1),
            (-0.1, 0.1),
            (0.0, 0.0),
            (0.0, 0.0),
            (0.0, 0.0),
        )
    env = EvaluationEnv(cfg=cfg)
    env.episodes = {}
    wrapper = RslRlVecEnvWrapper(env)
    agent_cfg = PhysicalRunnerCfg()
    runner = OnPolicyRunner(wrapper, class_to_dict(agent_cfg), device=env.device)
    policy = runner.alg.policy
    observations, _ = env.reset()
    action = env.action_manager.get_term("control_action")
    assert isinstance(action, ForceRecordingAction)
    command = env.command_manager.get_term("target")
    assert isinstance(command, GateTargetingCommand)
    if args.sitl_start_report:
        start_report = json.loads(args.sitl_start_report.read_text())
        assert args.timing_role == start_report["timing_role"] == "clean"
        assert abs(start_report.get("voltage", 22.0) - 22.0) < 1e-9
        state = torch.tensor(
            [start_report["initial_state"]], device=env.device, dtype=torch.float32
        )
        state[:, :3] += env.scene.env_origins
        action.robot.write_root_pose_to_sim(state[:, :7])
        action.robot.write_root_velocity_to_sim(state[:, 7:13])
        env.scene.update(env.physics_dt)
        command.prev_robot_pos_w = state[:, :3].clone()
        command.next_gate_idx[:] = start_report["gate"]
        command._gates_passed_count[:] = 0
        command._track_completed[:] = False
        command._update_command()
        action.state_history.pending_reset[:] = True
        observations = env.observation_manager.compute()
    if args.initialize_hover:
        assert not args.randomized_plant
        last = policy.actor[-1]
        assert isinstance(last, torch.nn.Linear)
        with torch.no_grad():
            last.weight.zero_()
            last.bias.copy_(action.raw_actions[0])
            policy.log_std.copy_(
                torch.tensor([0.3, 0.3, 0.3, 0.1], device=env.device).log()
            )
        torch.save(
            {"model_state_dict": policy.state_dict(), "iter": 0, "infos": None},
            args.output / "initial_hover.pt",
        )
        initialization = {
            "mean": last.bias.tolist(),
            "std": policy.log_std.exp().tolist(),
            "scope": "Fresh PPO initialization from nominal static hover; no demonstrations or flight labels.",
        }
    else:
        runner.load(str(args.checkpoint), load_optimizer=False)
        initialization = {}
    policy.eval()
    actor = torch.nn.Sequential(policy.actor_obs_normalizer, policy.actor).eval()
    exported = torch.jit.script(actor)
    exported.save(str(args.output / "actor_normalized.pt"))
    initial_state = action.robot.data.root_state_w.clone()
    initial_state[:, :3] -= env.scene.env_origins
    initial_gate = command.next_gate_idx.clone()
    env.recording = True
    action.first_episode_active[:] = True
    rewards = torch.zeros(args.num_envs, device=env.device)
    max_abs_action = torch.zeros(4, device=env.device)
    max_export_error = 0.0
    sampled = []
    sampled_active = []
    sampled_state = []
    sampled_gate = []
    sampled_step = []
    with torch.inference_mode():
        for step in range(env.max_episode_length + 1):
            physical = observations["policy"]
            assert isinstance(physical, torch.Tensor)
            mean_action = policy.act_inference(observations)
            raw_action = policy.act(observations) if args.stochastic else mean_action
            direct = exported(physical)
            max_export_error = max(
                max_export_error, float((mean_action - direct).abs().max())
            )
            active = torch.tensor(
                [i not in env.episodes for i in range(args.num_envs)], device=env.device
            )
            max_abs_action = torch.maximum(
                max_abs_action, raw_action[active].abs().max(0).values
            )
            if step % 5 == 0:
                sampled.append(
                    torch.cat([physical[:8], raw_action[:8]], -1).cpu().numpy()
                )
                sampled_active.append(active[:8].cpu().numpy())
                state = action.robot.data.root_state_w[:8].clone()
                state[:, :3] -= env.scene.env_origins[:8]
                sampled_state.append(state.cpu().numpy())
                sampled_gate.append(command.next_gate_idx[:8].cpu().numpy())
                sampled_step.append(step)
            observations, reward, _, _, _ = env.step(raw_action)
            rewards += active * reward
            if step % 100 == 0:
                print(
                    f"EVALUATION step={step} finished={len(env.episodes)}/{args.num_envs}",
                    flush=True,
                )
            if len(env.episodes) == args.num_envs:
                break
    assert len(env.episodes) == args.num_envs, "incomplete first-episode evaluation"
    assert max_export_error < 1e-6
    episodes = [
        env.episodes[i] | {"reward": float(rewards[i])} for i in range(args.num_envs)
    ]
    paths = [Path(__file__), args.output / "actor_normalized.pt"]
    if args.checkpoint:
        paths.append(args.checkpoint)
    else:
        paths.append(args.output / "initial_hover.pt")
    changed_inputs = [
        p
        for p, h in input_hashes.items()
        if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h
    ]
    report = {
        "seed": args.seed,
        "num_envs": args.num_envs,
        "start": args.start,
        "timing_role": args.timing_role,
        "randomized_plant": args.randomized_plant,
        "stochastic": args.stochastic,
        "sitl_start_report": str(args.sitl_start_report)
        if args.sitl_start_report
        else None,
        "initialization": initialization,
        "mean_gates": float(np.mean([e["gates"] for e in episodes])),
        "completed": sum(e["completed"] for e in episodes),
        "mean_reward": float(rewards.mean()),
        "max_export_error": max_export_error,
        "max_abs_raw_action": max_abs_action.tolist(),
        "changed_inputs": changed_inputs,
        "hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "episodes": episodes,
        "limits": [
            "Ideal detector and state estimator; no physical transfer claim.",
            "Handoff evaluation uses declared pose/velocity jitter; approach evaluation uses the training reset distribution.",
            "One episode per environment. Subsequent automatic resets are excluded.",
        ],
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        args.output / "trace.npz",
        initial_state=initial_state.cpu().numpy(),
        initial_gate=initial_gate.cpu().numpy(),
        observation_action=np.array(sampled),
        first_episode_active=np.array(sampled_active),
        state_samples=np.array(sampled_state),
        target_gate=np.array(sampled_gate),
        sample_step=np.array(sampled_step),
    )
    print(
        json.dumps({k: v for k, v in report.items() if k != "episodes"}, indent=2),
        flush=True,
    )
    env.close()
    result = int(bool(changed_inputs))
except Exception:  # noqa: BLE001 -- preserve trace and process failure through Kit shutdown
    traceback.print_exc()
    if "env" in globals():
        env.close()
finally:
    import omni.kit.app

    faulthandler.cancel_dump_traceback_later()

    sys.stdout.flush()
    sys.stderr.flush()
    omni.kit.app.get_app().post_quit(result)
    launcher.app.close()
raise SystemExit(result)
