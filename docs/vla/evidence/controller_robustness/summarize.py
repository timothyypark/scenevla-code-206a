"""Pair predictions by episode and tick and summarize controller-demonstration error."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def metrics(position: np.ndarray, yaw: np.ndarray, stationary: np.ndarray) -> dict:
    return {
        "exposures": len(position),
        "mean_position_cm": position.mean(axis=0).tolist(),
        "median_position_cm": np.median(position, axis=0).tolist(),
        "p90_position_cm": np.percentile(position, 90, axis=0).tolist(),
        "mean_yaw_deg": yaw.mean(axis=0).tolist(),
        "stationary_mean_position_cm": stationary.mean(axis=0).tolist(),
        "closer_than_stationary_at_1_5s": int(
            (position[:, -1] < stationary[:, -1]).sum()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    policy, hold = [json.loads(p.read_text()) for p in (args.policy, args.baseline)]
    backend = policy["backend"]
    policy_label = {"openvla": "OpenVLA-Mini", "codex": "Codex"}[backend]
    assert hold["backend"] == "stationary baseline"
    assert (
        policy["attempted"]
        == hold["attempted"]
        == policy["returned"]
        == hold["returned"]
    )
    samples = policy["samples"]
    for a, b in zip(samples, hold["samples"], strict=True):
        assert (a["episode"], a["tick"], a["expected"]) == (
            b["episode"],
            b["tick"],
            b["expected"],
        )
    tasks = np.array([s["task"] for s in samples])
    position = 100 * np.array([s["position_error_m"] for s in samples])
    yaw = np.rad2deg([s["yaw_error_rad"] for s in samples])
    stationary = 100 * np.array([s["position_error_m"] for s in hold["samples"]])
    stationary_yaw = np.rad2deg([s["yaw_error_rad"] for s in hold["samples"]])
    families = {
        task: metrics(
            position[tasks == task], yaw[tasks == task], stationary[tasks == task]
        )
        for task in sorted(set(tasks))
    }
    by_motion = {}
    for label, mask in {
        "translation_at_most_10_cm": stationary[:, -1] <= 10,
        "translation_over_10_cm": stationary[:, -1] > 10,
        "yaw_over_10_deg": stationary_yaw[:, -1] > 10,
    }.items():
        if mask.any():
            by_motion[label] = metrics(position[mask], yaw[mask], stationary[mask])
    summary = {
        "backend": backend,
        "model": policy["model"],
        "seed": policy["seed"],
        "horizons_s": policy["horizons_s"],
        "flights": len({s["episode"] for s in samples}),
        "exposures_per_flight": dict(
            Counter(Counter(s["episode"] for s in samples).values())
        ),
        "overall": metrics(position, yaw, stationary),
        "stationary_mean_yaw_deg": stationary_yaw.mean(axis=0).tolist(),
        "by_motion": by_motion,
        "families": families,
    }
    (args.dest / "waypoint-errors.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    with (args.dest / "exposures.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "family",
                "episode",
                "tick",
                "horizon_s",
                f"{backend}_cm",
                "hold_cm",
                f"{backend}_yaw_deg",
                "hold_yaw_deg",
            ]
        )
        for i, sample in enumerate(samples):
            for j, horizon in enumerate(policy["horizons_s"]):
                writer.writerow(
                    [
                        sample["task"],
                        sample["episode"],
                        sample["tick"],
                        horizon,
                        *[
                            round(x[i, j], 4)
                            for x in (position, stationary, yaw, stationary_yaw)
                        ],
                    ]
                )
    ordered = sorted(
        families, key=lambda k: families[k]["mean_position_cm"][-1], reverse=True
    )
    fig, ax = plt.subplots(figsize=(7.4, 6.7), layout="constrained")
    y = np.arange(len(ordered))
    for field, label, color, marker in [
        ("mean_position_cm", policy_label, "#006d77", "o"),
        ("stationary_mean_position_cm", "Hold position", "#a85012", "x"),
    ]:
        ax.scatter(
            [families[k][field][-1] for k in ordered],
            y,
            color=color,
            marker=marker,
            label=label,
            zorder=3,
        )
    ax.set_yticks(y, [s.replace("_", " ") for s in ordered])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlabel("Mean position error at 1.5 seconds (cm)")
    ax.set_title("Waypoint prediction across original controller missions", loc="left")
    ax.legend(frameon=False)
    fig.savefig(args.dest / "position-by-family.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
