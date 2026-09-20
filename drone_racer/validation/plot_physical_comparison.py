# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Render screening trajectories and frozen-actor held-out outcomes."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {
    "clip_control": "Independent clipping",
    "preserve_nominal": "Preserve collective: nominal",
    "preserve_dr": "Preserve collective: DR",
    "horizon_control": "Horizon control (γ = 0.990025)",
    "horizon_long": "Longer horizon (γ = 0.9975)",
}
COLORS = ["#68737e", "#2468b4", "#c16b20", "#7558a3", "#16866d"]


def save(fig: plt.Figure, output: Path, name: str) -> None:
    fig.savefig(output / f"{name}.svg")
    fig.savefig(output / f"{name}.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = json.loads(args.report.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    groups = [list(LABELS)[:3], list(LABELS)[3:]]
    for axis, arms, title in zip(
        axes,
        groups,
        [
            "Allocator comparison: shared prefix",
            "Discount comparison: nominal continuation",
        ],
        strict=True,
    ):
        for arm in arms:
            rows = sorted(
                [row for row in report["screens"] if row["arm"] == arm],
                key=lambda row: row["step"],
            )
            if not rows:
                continue
            steps = [row["step"] for row in rows]
            means = np.array([row["mean_gates"] for row in rows])
            intervals = np.array(
                [row["mean_gates_episode_bootstrap_95"] for row in rows]
            )
            axis.errorbar(
                steps,
                means,
                yerr=np.stack([means - intervals[:, 0], intervals[:, 1] - means]),
                fmt="o-",
                capsize=3,
                label=LABELS[arm],
                color=COLORS[list(LABELS).index(arm)],
            )
        if axis.lines:
            axis.legend(fontsize=8)
        else:
            axis.text(
                0.5,
                0.5,
                "Results pending",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("Continuation checkpoint")
        axis.set_ylabel("Mean gates per first episode")
        axis.set_ylim(bottom=0)
        axis.set_xticks([0, 32, 64, 96, 127])
        axis.grid(alpha=0.2)
    completions = sum(row["completed"] for row in report["screens"])
    episodes = sum(row["episodes"] for row in report["screens"])
    fig.suptitle(
        f"Common screen: {completions} complete courses / {episodes} evaluated episodes",
        fontsize=14,
    )
    fig.supxlabel(
        "128 episodes per point, fixed seed; the reset mixture includes repeated unperturbed handoff poses.\n95% episode-bootstrap bars are conditional on each actor. Correlated selection screens are not held-out proof.",
        fontsize=9,
    )
    save(fig, args.output, "policy_screens")
    if not report["heldout"]:
        return
    scenarios = [
        "seed22",
        "seed23",
        "handoff",
        "randomized_plant",
        "stress_timing",
        "reserved_timing",
    ]
    titles = [
        "Clean seed 22",
        "Clean seed 23",
        "Handoff starts",
        "Randomized plant",
        "Stressed sensor ages",
        "Reserved sensor ages",
    ]
    arms = [actor["arm"] for actor in report["selection"]["selected"]]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    common_max = (
        max(row["mean_gates_episode_bootstrap_95"][1] for row in report["heldout"])
        * 1.22
        + 0.2
    )
    for axis, scenario, title in zip(axes.flat, scenarios, titles, strict=True):
        indexed = {
            row["arm"]: row for row in report["heldout"] if row["scenario"] == scenario
        }
        for index, arm in enumerate(arms):
            if arm not in indexed:
                axis.text(
                    index,
                    0.1,
                    "Pending",
                    rotation=90,
                    ha="center",
                    va="bottom",
                    color="#777777",
                    fontsize=8,
                )
                continue
            row = indexed[arm]
            mean = row["mean_gates"]
            low, high = row["mean_gates_episode_bootstrap_95"]
            axis.bar(index, mean, color=COLORS[list(LABELS).index(arm)], width=0.65)
            axis.errorbar(
                index,
                mean,
                yerr=np.array([[mean - low], [high - mean]]),
                color="#202020",
                capsize=3,
            )
            axis.text(
                index,
                high + common_max * 0.025,
                f"{row['completed']}/{row['episodes']}",
                ha="center",
                fontsize=8,
            )
        axis.set_xticks(
            range(len(arms)),
            [LABELS[arm].replace(": ", ":\n") for arm in arms],
            rotation=32,
            ha="right",
            fontsize=8,
        )
        axis.set_ylim(0, common_max)
        axis.set_title(title)
        axis.set_ylabel("Mean gates per first episode")
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Held-out evaluation of actors frozen by the common screen", fontsize=15
    )
    fig.supxlabel(
        "Labels above bars: complete courses / first episodes. Error bars: 95% episode bootstrap.\nOne training seed per arm; ideal estimation. Reserved outcomes do not select actors or establish physical transfer.",
        fontsize=10,
    )
    save(fig, args.output, "policy_heldout")


if __name__ == "__main__":
    main()
