#!/usr/bin/env python3
"""Plot an actual Isaac policy lap against a completed recorded AIGP lap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


REPO = Path(__file__).resolve().parents[1]
DEFAULT_AIGP = REPO / "datasets/q2_runsx11/q2data3/good_09/frames.jsonl"


def gate_progress(time_s: np.ndarray, gates: np.ndarray) -> np.ndarray:
    """Convert time and active-gate indices to continuous gate-aligned progress."""
    progress = gates.astype(float)
    for gate in np.unique(gates):
        indices = np.flatnonzero(gates == gate)
        if indices.size > 1:
            duration = time_s[indices[-1]] - time_s[indices[0]]
            if duration > 0.0:
                progress[indices] += (time_s[indices] - time_s[indices[0]]) / duration
    return progress


def load_aigp(path: Path) -> dict[str, np.ndarray]:
    rows: list[dict[str, Any]] = [json.loads(line) for line in path.read_text().splitlines()]
    time_s = np.asarray([float(row["t"]) for row in rows])
    gate = np.asarray([int(row["gate_idx"]) for row in rows])
    in_race = gate >= 0
    time_s = time_s[in_race]
    time_s -= time_s[0]
    selected = [row for row, keep in zip(rows, in_race, strict=True) if keep]
    command = np.asarray(
        [[row["cmd"][key] for key in ("rr", "pr", "yr", "thr")] for row in selected], dtype=float
    )
    velocity = np.asarray([
        row["est"]["v"] if row.get("est") is not None else [np.nan, np.nan, np.nan]
        for row in selected
    ], dtype=float)
    position = np.asarray([
        row["est"]["p"] if row.get("est") is not None else [np.nan, np.nan, np.nan]
        for row in selected
    ], dtype=float)
    return {
        "time": time_s,
        "gate": gate[in_race],
        "progress": gate_progress(time_s, gate[in_race]),
        "command": command,
        "velocity": velocity,
        "position": position,
    }


def load_isaac(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        time_s = data["time_s"]
        gate = data["gates_passed"].astype(int)
        return {
            "time": time_s,
            "gate": gate,
            "progress": gate_progress(time_s, gate),
            "command": data["action"],
            "velocity": data["velocity_enu"],
            "position": data["position_enu"],
        }


def gate_splits(data: dict[str, np.ndarray]) -> np.ndarray:
    crossings = []
    for gate in range(1, 18):
        indices = np.flatnonzero(data["gate"] >= gate)
        crossings.append(data["time"][indices[0]] if indices.size else np.nan)
    return np.diff(np.asarray([0.0, *crossings]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isaac", type=Path, required=True)
    parser.add_argument("--aigp", type=Path, default=DEFAULT_AIGP)
    parser.add_argument("--out", type=Path, default=REPO / "outputs/isaac_aigp_full_lap.png")
    args = parser.parse_args()
    isaac, aigp = load_isaac(args.isaac), load_aigp(args.aigp)

    figure, axes = plt.subplots(3, 2, figsize=(15, 13), constrained_layout=True)
    axes[0, 0].plot(isaac["position"][:, 0], isaac["position"][:, 1], label="Isaac global ENU")
    valid = np.isfinite(aigp["position"]).all(axis=1)
    axes[0, 0].plot(aigp["position"][valid, 0], aigp["position"][valid, 1], label="AIGP local VIO (drifting/reset)")
    axes[0, 0].set(title="Position estimates (frames are not directly aligned)", xlabel="x [m]", ylabel="y [m]")
    axes[0, 0].legend()

    axes[0, 1].plot(isaac["progress"], isaac["position"][:, 2], label="Isaac ENU z")
    axes[0, 1].plot(aigp["progress"][valid], -aigp["position"][valid, 2], label="AIGP VIO -z")
    axes[0, 1].set(title="Altitude by gate progress", xlabel="gate progress", ylabel="height [m]")
    axes[0, 1].legend()

    axes[1, 0].plot(isaac["progress"], np.linalg.norm(isaac["velocity"], axis=1), label="Isaac")
    aigp_speed = np.linalg.norm(aigp["velocity"], axis=1)
    axes[1, 0].plot(aigp["progress"], aigp_speed, label="AIGP VIO")
    axes[1, 0].set(title="Speed", xlabel="gate progress", ylabel="m/s")
    axes[1, 0].legend()

    isaac_rates = np.clip(isaac["command"][:, :3], -1.0, 1.0) * 3.0
    # Recorded sysid: the official simulator realizes command fields at -2.5x.
    # Convert FRD fields to physical policy FLU: [-roll, +pitch, +yaw].
    aigp_rates = 2.5 * aigp["command"][:, :3] * np.asarray([-1.0, 1.0, 1.0])
    for axis, name in enumerate(("roll", "pitch", "yaw")):
        axes[1, 1].plot(isaac["progress"], isaac_rates[:, axis], label=f"Isaac {name}")
        axes[1, 1].plot(aigp["progress"], aigp_rates[:, axis], linestyle="--", label=f"AIGP {name}")
    axes[1, 1].set(title="Physical body-rate targets", xlabel="gate progress", ylabel="rad/s, policy FLU")
    axes[1, 1].legend(ncol=2, fontsize=8)

    isaac_stick = (np.clip(isaac["command"][:, 3], -1.0, 1.0) + 1.0) / 2.0
    isaac_tw = np.maximum(0.0, 7.435 * isaac_stick**2 + 1.537 * isaac_stick - 0.024)
    aigp_tw = np.maximum(0.0, 5.4 * aigp["command"][:, 3] - 0.475)
    axes[2, 0].plot(isaac["progress"], isaac_tw, label="Isaac requested T/W")
    axes[2, 0].plot(aigp["progress"], aigp_tw, label="AIGP estimated T/W")
    axes[2, 0].set(title="Collective thrust", xlabel="gate progress", ylabel="thrust / weight")
    axes[2, 0].legend()

    gates = np.arange(1, 18)
    width = 0.4
    axes[2, 1].bar(gates - width / 2, gate_splits(isaac), width, label="Isaac")
    axes[2, 1].bar(gates + width / 2, gate_splits(aigp), width, label="AIGP")
    axes[2, 1].set(title="Per-gate split duration", xlabel="gate", ylabel="seconds", xticks=gates)
    axes[2, 1].legend()

    figure.suptitle("Full-lap Isaac policy vs AIGP completed lap (gate-aligned)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=170)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
