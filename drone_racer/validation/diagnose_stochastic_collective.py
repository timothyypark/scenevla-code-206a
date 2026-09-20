# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Actual PhysX diagnostic of exploration noise and allocated collective force."""

import argparse
import hashlib
import json
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument(
    "--noise-std",
    type=float,
    nargs=4,
    default=[0.26774737, 0.27024475, 0.22160551, 0.09672193],
)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
inputs = [Path(__file__), *Path("drone_racer").rglob("*.py")]
hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
(args.output / "inputs.json").write_text(json.dumps(hashes, indent=2) + "\n")
launcher = AppLauncher(headless=True, device="cuda:0")
assert sys.__stdout__ is not None and sys.__stderr__ is not None
sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
result = 1
try:
    import torch
    from isaaclab.envs import ManagerBasedRLEnv

    from drone_racer.envs.physical_training import PhysicalTrainingEnvCfg
    from drone_racer.mdp.physical_actions import PhysicalRateAction

    cfg = PhysicalTrainingEnvCfg()
    cfg.seed = 20260925
    cfg.scene.num_envs = 128
    env = ManagerBasedRLEnv(cfg=cfg)
    env.reset()
    action = env.action_manager.get_term("control_action")
    assert isinstance(action, PhysicalRateAction)
    pose = action.robot.data.root_link_pose_w.clone()
    pose[:, :3] = env.scene.env_origins + torch.tensor(
        [-30, -30, 20], device=env.device
    )
    pose[:, 3:] = torch.tensor([1, 0, 0, 0], device=env.device)
    action.robot.write_root_pose_to_sim(pose)
    action.robot.write_root_velocity_to_sim(torch.zeros(128, 6, device=env.device))
    env.scene.update(env.physics_dt)
    # The checkpoint60 observed exploration scale, split into four controlled
    # interventions. No network or labels are needed for this plant diagnostic.
    std = torch.tensor(args.noise_std, device=env.device)
    masks = torch.tensor(
        [[0, 0, 0, 0], [0, 0, 0, 1], [1, 1, 1, 0], [1, 1, 1, 1]],
        device=env.device,
    ).repeat_interleave(32, dim=0)
    mean = torch.tensor([0, 0, 0, -0.4828951], device=env.device)
    streams = []
    for i in range(32):
        generator = torch.Generator(device="cpu").manual_seed(20260925 + i)
        # Match the adapter's individual (1,4) calls: a single batched randn
        # call consumes the CPU generator differently even with the same seed.
        streams.append(
            torch.cat([torch.randn(1, 4, generator=generator) for _ in range(200)])
        )
    noise_bank = torch.stack(streams, dim=1).to(env.device)
    torch.save(noise_bank.cpu(), args.output / "noise_bank.pt")
    totals = torch.zeros(128, 4, device=env.device)
    trace = []
    states = []
    with torch.inference_mode():
        for step in range(2000):
            if step % 10 == 0:
                noise = noise_bank[step // 10]
                action.process_actions(mean + noise.repeat(4, 1) * std * masks)
            action.apply_actions()
            if step >= 500:  # exclude the first one-second filter transient
                requested = (action.kf * action.rotor_speed.square()).sum(-1)
                totals[:, 0] += requested / action.mass
                totals[:, 1] += action.force[:, 0, 2] / action.mass
                totals[:, 2] += action.wrench_saturation.float()
                totals[:, 3] += 1
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(env.physics_dt)
            if step % 10 == 0:
                states.append(action.robot.data.root_state_w.clone())
            if step % 100 == 0:
                trace.append(
                    {
                        "time_s": (step + 1) * env.physics_dt,
                        "mean_altitude_by_group_m": (
                            action.robot.data.root_pos_w[:, 2].reshape(4, 32).mean(-1)
                        ).tolist(),
                    }
                )
    values = totals[:, :3] / totals[:, 3:]
    torch.save(torch.stack(states).cpu(), args.output / "states.pt")
    groups = {}
    for group, name in enumerate(
        ["constant", "collective_noise", "rotation_noise", "all_noise"]
    ):
        selected = slice(group * 32, (group + 1) * 32)
        v = values[selected]
        groups[name] = {
            "mean_requested_collective_mps2": float(v[:, 0].mean()),
            "mean_realized_collective_mps2": float(v[:, 1].mean()),
            "mean_allocation_change_mps2": float((v[:, 1] - v[:, 0]).mean()),
            "mean_saturation_fraction": float(v[:, 2].mean()),
            "mean_final_vertical_velocity_mps": float(
                action.robot.data.root_lin_vel_w[selected, 2].mean()
            ),
            "individual_requested_realized_saturation": v.tolist(),
        }
    changed = [
        p
        for p, h in hashes.items()
        if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h
    ]
    report = {
        "scope": "Four-second actual action-manager/PhysX trajectories from rest at20m, away from gates; report force means after1s. Same32 noise streams paired across four interventions. This is a model diagnostic, not hardware evidence.",
        "mean_action": mean.tolist(),
        "noise_std": std.tolist(),
        "noise_rng": "Independent CPU Torch generator per trajectory, seed20260925+i, 200 sequential(1,4) draws; all four interventions share the same streams. Verify raw actions against archived SITL traces before calling the comparison paired.",
        "groups": groups,
        "trace": trace,
        "changed_inputs": changed,
        "hashes": hashes,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "hashes"}, indent=2))
    env.close()
    result = int(bool(changed))
except Exception:  # noqa: BLE001 -- retain actual experiment failure
    traceback.print_exc()
    if "env" in globals():
        env.close()
finally:
    import omni.kit.app

    sys.stdout.flush()
    sys.stderr.flush()
    omni.kit.app.get_app().post_quit(result)
    launcher.app.close()
raise SystemExit(result)
