# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Compare a normalized actor's matched-start actual Isaac and Betaflight trials."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run(isaac: Path, sitl: Path, output: Path) -> dict:
    a_report = json.loads((isaac / "report.json").read_text())
    b_report = json.loads((sitl / "report.json").read_text())
    assert a_report["num_envs"] == 1 and a_report["sitl_start_report"]
    assert not a_report.get("stochastic", False)
    assert not a_report["changed_inputs"] and not b_report["changed_inputs"]
    assert b_report["transport_completed"]
    assert a_report["timing_role"] == b_report["timing_role"] == "clean"
    actors = [Path(p) for p in b_report["hashes"] if p.endswith("actor_normalized.pt")]
    assert len(actors) == 1
    a_actor = torch.jit.load(str(isaac / "actor_normalized.pt"), map_location="cpu")
    b_actor = torch.jit.load(str(actors[0]), map_location="cpu")
    a_weights, b_weights = a_actor.state_dict(), b_actor.state_dict()
    assert a_weights.keys() == b_weights.keys()
    assert all(torch.equal(a_weights[k], b_weights[k]) for k in a_weights)
    with np.load(isaac / "trace.npz") as a, np.load(sitl / "trace.npz") as b:
        time = a["sample_step"] * 0.02
        active = a["first_episode_active"][:, 0]
        states = b["state_samples"]
        selected = active & (time <= states[-1, 0])
        time = time[selected]
        state_a = a["state_samples"][selected, 0]
        state_b = np.column_stack(
            [np.interp(time, states[:, 0], states[:, j]) for j in range(1, 14)]
        )
        actions_a = a["observation_action"][selected, 0, 39:43]
        policy_b = b["policy_samples"]
        # Commands are held between policy updates; use the causal prior row.
        indices = np.searchsorted(policy_b[:, 0], time + 1e-10, side="right") - 1
        assert (indices >= 0).all()
        actions_b = policy_b[indices, 40:44]
        initial_observation_error = float(
            np.abs(a["observation_action"][0, 0, :39] - policy_b[0, 1:40]).max()
        )
        assert initial_observation_error < 8e-5
        np.testing.assert_allclose(
            a["initial_state"][0], b_report["initial_state"], atol=8e-5
        )
    position_error = state_a[:, :3] - state_b[:, :3]
    velocity_error = state_a[:, 7:10] - state_b[:, 7:10]
    quaternions = [state[:, 3:7] for state in (state_a, state_b)]
    qa, qb = [q / np.linalg.norm(q, axis=1, keepdims=True) for q in quaternions]
    attitude_error_deg = np.degrees(
        2 * np.arccos(np.clip(np.abs(np.sum(qa * qb, axis=1)), 0, 1))
    )
    early_intervals = []
    for horizon in [1, 2, 5, 10]:
        if time[-1] < horizon:
            continue
        keep = time <= horizon
        early_intervals.append(
            {
                "end_time_s": horizon,
                "samples": int(np.sum(keep)),
                "position_rmse_xyz_m": np.sqrt(
                    np.mean(position_error[keep] ** 2, axis=0)
                ).tolist(),
                "attitude_rmse_deg": float(
                    np.sqrt(np.mean(attitude_error_deg[keep] ** 2))
                ),
                "clipped_action_rmse": np.sqrt(
                    np.mean(
                        (
                            np.clip(actions_a[keep], -1, 1)
                            - np.clip(actions_b[keep], -1, 1)
                        )
                        ** 2,
                        axis=0,
                    )
                ).tolist(),
            }
        )
    report = {
        "scope": "Matched initial root state, normalized actor weights and clean observation contract; actual Isaac surrogate versus actual Betaflight/native motor plant",
        "isaac": str(isaac),
        "sitl": str(sitl),
        "initial_observation_max_abs_error": initial_observation_error,
        "common_time_s": [float(time[0]), float(time[-1])],
        "common_samples": len(time),
        "position_rmse_xyz_m": np.sqrt(np.mean(position_error**2, axis=0)).tolist(),
        "position_max_norm_m": float(np.linalg.norm(position_error, axis=1).max()),
        "velocity_rmse_xyz_m_s": np.sqrt(np.mean(velocity_error**2, axis=0)).tolist(),
        "action_rmse": np.sqrt(np.mean((actions_a - actions_b) ** 2, axis=0)).tolist(),
        "attitude_rmse_deg": float(np.sqrt(np.mean(attitude_error_deg**2))),
        "early_intervals": early_intervals,
        "isaac_episode": a_report["episodes"][0],
        "sitl_episode": {
            k: b_report[k]
            for k in ["gates", "course_completed", "policy_termination", "simulated_s"]
        },
        "limits": [
            "Matched starts isolate these two simulated models, not physical transfer.",
            "Isaac uses PhysX impacts and contact force termination; SITL terminates on analytic box overlap without solving impact dynamics.",
            "SITL analog PWM quantization and full PID/mixer remain distinct from the effective training surrogate.",
            "Only the common pre-termination first-episode interval is compared; later outcomes are retained separately.",
            "Early intervals expose accumulated divergence. Feedback changes the commands as states diverge, so these are not open-loop plant-error estimates.",
        ],
        "hashes": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                isaac / "report.json",
                isaac / "trace.npz",
                isaac / "actor_normalized.pt",
                sitl / "report.json",
                sitl / "trace.npz",
                actors[0],
            ]
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    figure, axes = plt.subplots(3, 2, figsize=(10, 8), sharex="col")
    for axis, name in enumerate("xyz"):
        axes[axis, 0].plot(time, state_a[:, axis], label="Isaac")
        axes[axis, 0].plot(time, state_b[:, axis], label="Betaflight/native")
        axes[axis, 0].set_ylabel(f"{name} position (m)")
        axes[axis, 1].plot(time, position_error[:, axis])
        axes[axis, 1].set_ylabel(f"{name} difference (m)")
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    axes[0, 0].legend()
    axes[-1, 0].set_xlabel("Simulation time (s)")
    axes[-1, 1].set_xlabel("Simulation time (s)")
    figure.suptitle("Matched actor and initial state — two simulated plants")
    figure.tight_layout()
    figure.savefig(output / "trajectory_comparison.png", dpi=160)
    plt.close(figure)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isaac", type=Path, required=True)
    parser.add_argument("--sitl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.isaac, args.sitl, args.output)
    print(json.dumps({k: v for k, v in report.items() if k != "hashes"}, indent=2))
