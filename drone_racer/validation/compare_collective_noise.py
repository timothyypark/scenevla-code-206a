# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Compare controlled PhysX noise interventions with actual Betaflight traces."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def body_rates(state: np.ndarray) -> np.ndarray:
    vector, scalar = state[:, 4:7], state[:, 3:4]
    velocity = state[:, 10:13]
    cross = np.cross(vector, velocity)
    return velocity - 2 * scalar * cross + 2 * np.cross(vector, cross)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sitl", type=Path, required=True)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--preserve", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = [Path(__file__)]
    models = {}
    for name, directory in [("clip", args.clip), ("preserve", args.preserve)]:
        report = json.loads((directory / "report.json").read_text())
        assert not report["changed_inputs"]
        states = directory / "states.pt"
        models[name] = (
            report,
            torch.load(states, weights_only=True).numpy() if states.exists() else None,
        )
        inputs.extend([directory / "report.json", directory / "noise_bank.pt"])
        if states.exists():
            inputs.append(states)
    rows: list[dict[str, Any]] = []
    order = ["constant", "collective_noise", "rotation_noise", "all_noise"]
    for path in sorted(args.sitl.glob("*/report.json")):
        report = json.loads(path.read_text())
        assert report["transport_completed"] and not report["changed_inputs"]
        group, seed_text = path.parent.name.rsplit("_", 1)
        seed = int(seed_text)
        index = seed - 20260925
        inputs.extend([path, path.parent / "trace.npz"])
        with np.load(path.parent / "trace.npz") as trace:
            state, actions = trace["state_samples"], trace["policy_samples"]
        assert len(actions) == 200
        selected = state[:, 0] >= 1.0
        collective = 7.611e-6 * np.square(state[selected, 14:18]).sum(1) / 1.625
        outside = (
            (state[selected, 18:22] < 0.09554777)
            | (state[selected, 18:22] > 0.52876438)
        ).any(1)
        row = {
            "group": group,
            "seed": seed,
            "sitl_collective_mps2": float(collective.mean()),
            "outside_static_fit_fraction_after_1s": float(outside.mean()),
            "models": {},
        }
        for name, (model, states) in models.items():
            noise = torch.load(
                getattr(args, name) / "noise_bank.pt", weights_only=True
            )[:, index]
            mean = torch.tensor(model["mean_action"])
            expected = (mean + noise * torch.tensor(report["action_noise_std"])).numpy()
            error = float(np.max(np.abs(expected - actions[:, 40:44])))
            assert error < 1e-7, (path, name, error)
            value = model["groups"][group]["individual_requested_realized_saturation"][
                index
            ]
            entry = {
                "collective_mps2": value[1],
                "saturation_fraction": value[2],
                "collective_error_mps2": value[1] - float(collective.mean()),
                "maximum_raw_action_difference": error,
            }
            if states is not None:
                reference = body_rates(state[:, 1:14])
                time = np.arange(len(states)) * 0.02 + 0.002
                target = np.column_stack(
                    [
                        np.interp(time, state[:, 0], reference[:, axis])
                        for axis in range(3)
                    ]
                )
                actual = body_rates(states[:, order.index(group) * 32 + index])
                valid = time >= 1
                entry["body_rate_rmse_rad_s"] = np.sqrt(
                    np.mean(np.square(actual[valid] - target[valid]), axis=0)
                ).tolist()
            row["models"][name] = entry
        rows.append(row)
    assert len(rows) == 16
    summary = {
        name: {
            "collective_mae_mps2": float(
                np.mean([abs(r["models"][name]["collective_error_mps2"]) for r in rows])
            ),
            "rotation_trials_collective_mae_mps2": float(
                np.mean(
                    [
                        abs(r["models"][name]["collective_error_mps2"])
                        for r in rows
                        if r["group"] in ["rotation_noise", "all_noise"]
                    ]
                )
            ),
        }
        for name in models
    }
    output = {
        "scope": "Four seconds at20m; force and rate metrics exclude first1s. Exact raw actions checked against both GPU noise banks. SITL uses a measured candidate plant, not hardware ground truth. Rotor commands outside the static-fit domain remain a limitation, never discarded.",
        "rows": rows,
        "summary": summary,
        "hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
