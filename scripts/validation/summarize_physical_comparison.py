# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Summarize complete first episodes without selecting actors on held-out data."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean_interval(values: np.ndarray) -> list[float]:
    """Deterministic episode bootstrap, conditional on the one trained actor."""
    indices = np.random.default_rng(20260920).integers(
        len(values), size=(10000, len(values))
    )
    return np.percentile(values[indices].mean(1), [2.5, 97.5]).tolist()


def completion_interval(successes: int, count: int) -> list[float]:
    z = 1.959963984540054
    probability = successes / count
    center = probability + z**2 / (2 * count)
    radius = z * np.sqrt(
        probability * (1 - probability) / count + z**2 / (4 * count**2)
    )
    scale = 1 + z**2 / count
    return [max(0.0, (center - radius) / scale), min(1.0, (center + radius) / scale)]


def summarize_report(path: Path) -> dict:
    report = json.loads(path.read_text())
    assert not report["changed_inputs"] and report["max_export_error"] < 1e-6
    assert not report["stochastic"]
    for filename, expected in report["hashes"].items():
        assert digest(Path(filename)) == expected, filename
    episodes = report["episodes"]
    count = report["num_envs"]
    assert len(episodes) == count
    assert [row["env_id"] for row in episodes] == list(range(count))
    gates = np.array([row["gates"] for row in episodes])
    completed = sum(row["completed"] for row in episodes)
    assert completed == report["completed"]
    assert abs(gates.mean() - report["mean_gates"]) < 1e-9
    assert (
        abs(np.mean([row["reward"] for row in episodes]) - report["mean_reward"]) < 1e-4
    )
    with np.load(path.parent / "trace.npz", allow_pickle=False) as trace:
        initial_gate = trace["initial_gate"]
        initial_state = trace["initial_state"]
        assert initial_gate.shape == (count,)
        assert initial_state.shape == (count, 13)
    _, reset_counts = np.unique(
        np.column_stack([initial_gate, np.round(initial_state, 4)]),
        axis=0,
        return_counts=True,
    )
    complete = np.array([row["completed"] for row in episodes])
    by_start = {}
    for gate in np.unique(initial_gate):
        subset = initial_gate == gate
        by_start[str(int(gate))] = {
            "episodes": int(np.sum(subset)),
            "mean_gates": float(gates[subset].mean()),
            "zero_gates": int(np.sum(gates[subset] == 0)),
            "completed": int(np.sum(complete[subset])),
        }
    return {
        "report": str(path),
        "report_sha256": digest(path),
        "trace_sha256": digest(path.parent / "trace.npz"),
        "seed": report["seed"],
        "start": report["start"],
        "timing_role": report["timing_role"],
        "randomized_plant": report["randomized_plant"],
        "episodes": count,
        "completed": completed,
        "completion_fraction_wilson_95": completion_interval(completed, count),
        "mean_gates": float(gates.mean()),
        "mean_gates_episode_bootstrap_95": mean_interval(gates),
        "gate_count_histogram": dict(sorted(Counter(gates.tolist()).items())),
        "mean_reward": report["mean_reward"],
        "mean_duration_s": float(np.mean([row["duration_s"] for row in episodes])),
        "termination_counts_nonexclusive": dict(
            Counter(reason for row in episodes for reason in row["termination"])
        ),
        "mean_allocation_saturation_fraction": float(
            np.mean([row["allocation_saturation_fraction"] for row in episodes])
        ),
        "by_initial_gate": by_start,
        "reset_diversity": {
            "distinct_rounded_initial_states_and_gates": len(reset_counts),
            "largest_state_multiplicity": int(np.max(reset_counts)),
            "rounding": "Four decimal places on each local position, quaternion and velocity component; this groups numerical copies and is not a distance metric.",
            "scope": "Initial state diversity only; randomized plant parameters and later sensor samples may differ between copies.",
        },
    }


def paired_contrast(first: dict, second: dict) -> dict:
    first_path, second_path = (Path(row["report"]) for row in (first, second))
    with (
        np.load(first_path.parent / "trace.npz", allow_pickle=False) as a,
        np.load(second_path.parent / "trace.npz", allow_pickle=False) as b,
    ):
        state_error = float(np.max(np.abs(a["initial_state"] - b["initial_state"])))
        gates_match = np.array_equal(a["initial_gate"], b["initial_gate"])
    result = {
        "first": first["arm"],
        "second": second["arm"],
        "difference": "second minus first",
        "initial_state_max_abs_difference": state_error,
        "initial_gates_match": bool(gates_match),
    }
    if state_error > 1e-6 or not gates_match:
        return result | {"paired": False, "reason": "Initial conditions differ."}
    reports = [json.loads(path.read_text()) for path in (first_path, second_path)]
    assert all(
        reports[0][k] == reports[1][k]
        for k in ["seed", "num_envs", "start", "timing_role", "randomized_plant"]
    )
    difference = np.array([row["gates"] for row in reports[1]["episodes"]]) - np.array(
        [row["gates"] for row in reports[0]["episodes"]]
    )
    return result | {
        "paired": True,
        "mean_gate_difference": float(difference.mean()),
        "mean_gate_difference_episode_bootstrap_95": mean_interval(difference),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, action="append", required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    schedule = json.loads((args.heldout / "schedule.json").read_text())
    screens, unavailable = [], []
    for root in args.comparison:
        progress = root / "screens/progress.json"
        if not progress.exists():
            unavailable.append({"group": str(root), "reason": "No screen results yet."})
            continue
        for row in json.loads(progress.read_text()):
            if row["exit_code"] != 0 or row.get("changed_inputs", ["missing"]):
                unavailable.append(row)
                continue
            path = (
                root / "screens" / f"{row['arm']}_{row['checkpoint']}" / "report.json"
            )
            screens.append(
                summarize_report(path) | {"arm": row["arm"], "step": row["checkpoint"]}
            )
    selection_path = args.heldout / "selection.json"
    selection = (
        json.loads(selection_path.read_text()) if selection_path.exists() else {}
    )
    heldout = []
    progress = args.heldout / "progress.json"
    if progress.exists():
        for row in json.loads(progress.read_text()):
            if row["exit_code"] != 0 or row.get("changed_inputs", ["missing"]):
                unavailable.append(row)
                continue
            path = Path(row["output"]) / "report.json"
            assert digest(path) == row["report_sha256"]
            chosen = next(
                actor for actor in selection["selected"] if actor["arm"] == row["arm"]
            )
            raw = json.loads(path.read_text())
            assert raw["hashes"][chosen["checkpoint"]] == chosen["checkpoint_sha256"]
            assert row["step"] == chosen["step"]
            heldout.append(
                summarize_report(path)
                | {"arm": row["arm"], "scenario": row["scenario"]}
            )
    contrasts = []
    for phase, rows, key in [
        ("screen", screens, "step"),
        ("heldout", heldout, "scenario"),
    ]:
        for condition in sorted({row[key] for row in rows}):
            indexed = {row["arm"]: row for row in rows if row[key] == condition}
            for first, second in [
                ("clip_control", "preserve_nominal"),
                ("preserve_nominal", "preserve_dr"),
                ("horizon_control", "horizon_long"),
            ]:
                if first in indexed and second in indexed:
                    contrasts.append(
                        paired_contrast(indexed[first], indexed[second])
                        | {"phase": phase, key: condition}
                    )
    report = {
        "summarized_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": digest(Path(__file__)),
        "selection": selection,
        "selection_sha256": digest(selection_path) if selection else None,
        "screens": screens,
        "heldout": heldout,
        "contrasts": contrasts,
        "unavailable": unavailable,
        "missing_screen_results": [
            {"arm": arm, "step": step}
            for group in schedule["groups"]
            for arm in group["arms"]
            for step in group["steps"]
            if not any(row["arm"] == arm and row["step"] == step for row in screens)
        ],
        "missing_heldout_results": [
            {"arm": arm, "scenario": scenario}
            for group in schedule["groups"]
            for arm in group["arms"]
            for scenario, _ in schedule["scenarios"]
            if not any(
                row["arm"] == arm and row["scenario"] == scenario for row in heldout
            )
        ],
        "limits": [
            "Intervals describe reset-sampling uncertainty conditional on each fixed trained actor. They do not quantify training-seed or physical-model uncertainty.",
            "Approach screens mix jittered approaches with an unperturbed handoff. Repeated handoff poses are not independent draws of a perturbed physical start; numerical divergence between copies is not evidence of robustness. The separate held-out handoff scenario adds pose and velocity variation.",
            "Screen checkpoints are correlated and used for selection; their intervals are descriptive, without correction for repeated comparisons.",
            "A paired contrast requires matching initial states and gate indices. Diverging policies need not experience identical later sensor samples.",
            "Held-out outcomes do not select or rerank actors. Reserved timing remains evaluation-only.",
            "Ideal perception and state estimation; simulation results do not establish physical transfer.",
        ],
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for row in screens + heldout:
        print(
            row["arm"],
            row.get("step", row.get("scenario")),
            row["mean_gates"],
            row["completed"],
            row["termination_counts_nonexclusive"],
        )


if __name__ == "__main__":
    main()
