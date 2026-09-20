# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Plot fixed-prior momentum residuals without hiding trim or adverse flights."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.input / "report.json").read_text())
    flights = list(report["flights"])
    labels = ["Clean lap", "Flat orbit", "Validation orbit", "Steps"]
    models = ["native_baseline", "source_yaw_prior", "without_rotor_inertia"]
    model_labels = ["Native baseline", "Yaw drag 0.38/s", "No rotor inertia"]
    colors = ["#6b7280", "#2563eb", "#d97706"]
    figure, axes = plt.subplots(2, 3, figsize=(13, 8))
    for axis, name in enumerate(["Roll", "Pitch", "Yaw"]):
        bounds = [0.0]
        for flight, label in zip(flights, labels):
            with np.load(args.input / f"{flight}.npz") as arrays:
                truth = arrays["observed_rate_change_rad_s"][:, axis]
                predicted = arrays["native_baseline_predicted_rate_change_rad_s"][
                    :, axis
                ]
            axes[0, axis].scatter(
                truth, predicted, s=9, alpha=0.5, label=label, rasterized=False
            )
            bounds.extend(
                [
                    float(truth.min()),
                    float(truth.max()),
                    float(predicted.min()),
                    float(predicted.max()),
                ]
            )
        lo, hi = min(bounds), max(bounds)
        padding = max(0.1, (hi - lo) * 0.04)
        axes[0, axis].plot(
            [lo - padding, hi + padding],
            [lo - padding, hi + padding],
            "k--",
            linewidth=1,
        )
        axes[0, axis].set(
            xlim=(lo - padding, hi + padding),
            ylim=(lo - padding, hi + padding),
            xlabel="Observed rate change (rad/s)",
            ylabel="Native prediction (rad/s)",
            title=name,
        )
        axes[0, axis].set_aspect("equal", adjustable="box")
        for index, (model, label, color) in enumerate(
            zip(models, model_labels, colors)
        ):
            values = [
                report["flights"][flight]["models"][model]["all_powered"][axis][
                    "rate_change_rmse_rad_s"
                ]
                for flight in flights
            ]
            axes[1, axis].bar(
                np.arange(4) + (index - 1) * 0.25,
                values,
                width=0.24,
                color=color,
                label=label,
            )
        axes[1, axis].set_xticks(np.arange(4), labels, rotation=25, ha="right")
        axes[1, axis].set_ylabel("Rate-change RMSE (rad/s)")
        axes[1, axis].set_title(f"{name}: all retained windows")
    axes[0, 2].legend(fontsize=8, loc="upper left")
    axes[1, 0].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
    figure.suptitle(
        "Recorded motor speeds do not validate the untrimmed torque model", fontsize=14
    )
    figure.text(
        0.5,
        0.025,
        "Conditional 0.3 s angular-momentum windows. No offset, delay or parameter fit.\nSource E32 requires trim removal and leaves pitch effectiveness unmeasured; these plots retain that limitation.",
        ha="center",
        fontsize=10,
    )
    figure.tight_layout(rect=(0, 0.09, 1, 0.96))
    args.output.mkdir(parents=True, exist_ok=False)
    figure.savefig(args.output / "torque_prior_validation.svg")
    figure.savefig(args.output / "torque_prior_validation.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
