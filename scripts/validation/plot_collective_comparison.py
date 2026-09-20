# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Plot paired noise interventions, retaining both favorable and adverse results."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = json.loads(args.report.read_text())
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    groups = ["constant", "collective_noise", "rotation_noise", "all_noise"]
    colors = {"sitl": "#243746", "clip": "#3679b5", "preserve": "#cf6a35"}
    labels = {
        "sitl": "Actual Betaflight + candidate motor plant",
        "clip": "Independent clipping",
        "preserve": "Preserve collective",
    }
    for row, (regime, title) in enumerate(
        [
            ("high_noise", "Observed policy exploration scale"),
            ("low_noise", "Lower noise: all motor commands in fitted range"),
        ]
    ):
        report = reports[regime]
        ax = axes[row, 0]
        for source, offset in [("sitl", -0.18), ("clip", 0), ("preserve", 0.18)]:
            values = np.array(
                [
                    [
                        r["sitl_collective_mps2"]
                        if source == "sitl"
                        else r["models"][source]["collective_mps2"]
                        for r in report["rows"]
                        if r["group"] == group
                    ]
                    for group in groups
                ]
            )
            ax.plot(
                np.arange(4)[:, None] + offset,
                values,
                ".",
                color=colors[source],
                alpha=0.4,
            )
            ax.plot(
                np.arange(4) + offset,
                values.mean(1),
                "o",
                color=colors[source],
                label=labels[source],
                markersize=6,
            )
        ax.set_xticks(
            range(4), ["Constant", "Collective\nnoise", "Rotation\nnoise", "Both"]
        )
        ax.set_ylabel("Mean body collective (m/s²)")
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_ylim(8.2, 10.2)
        ax.grid(axis="y", alpha=0.2)
        if row == 0:
            ax.legend(fontsize=8, loc="upper left")
        ax = axes[row, 1]
        for source, offset in [("clip", -0.16), ("preserve", 0.16)]:
            selected = [r for r in report["rows"] if r["group"] == "all_noise"]
            values = np.array(
                [r["models"][source]["body_rate_rmse_rad_s"] for r in selected]
            )
            ax.bar(
                np.arange(3) + offset,
                values.mean(0),
                width=0.30,
                color=colors[source],
                label=labels[source],
                alpha=0.8,
            )
            ax.plot(np.arange(3) + offset, values.T, ".", color="#243746", alpha=0.45)
        ax.set_xticks(range(3), ["Roll", "Pitch", "Yaw"])
        ax.set_ylim(0, 0.35)
        ax.set_ylabel("Rate RMS difference from SITL (rad/s)")
        ax.set_title("Combined-noise trajectories", loc="left", fontsize=11)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Collective preservation reduces high-noise lift bias; low-noise and yaw tradeoffs remain",
        fontsize=12,
        fontweight="bold",
    )
    fig.supxlabel(
        "Four paired seeds per intervention; 4 s trajectories, first 1 s excluded.\nHigh-noise trials include up to 1.6% out-of-domain motor samples. Simulation evidence, not hardware transfer.",
        fontsize=9,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output.with_suffix(".svg"))
    fig.savefig(args.output.with_suffix(".png"), dpi=160)


if __name__ == "__main__":
    main()
