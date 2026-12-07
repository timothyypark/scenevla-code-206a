"""Render the paired approach comparison and link each score to its onboard video."""

import csv
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt


def review(audit: Path, index: Path, episodes: list[dict]) -> None:
    with (audit / "flights.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    paired = {r["name"]: r for r in rows if r["paired"] == "True"}
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    for name, a in paired.items():
        if a["controller"] != "baseline":
            continue
        b = paired[name.removesuffix("_baseline") + "_continuous"]
        axes[0].plot(
            [0, 1],
            [float(r["time_to_plane_s"]) for r in (a, b)],
            color="#396b8b",
            alpha=0.65,
        )
        axes[1].plot(
            [0, 1, 2],
            [
                float(a["approach_median_m_s"]),
                float(b["approach_median_m_s"]),
                float(b["expert_approach_median_m_s"]),
            ],
            color="#396b8b",
            alpha=0.65,
        )
    axes[0].set(
        xticks=[0, 1],
        xticklabels=["Baseline", "Revised"],
        ylabel="Time to gate plane (s)",
    )
    axes[1].set(
        xticks=[0, 1, 2],
        xticklabels=["Baseline", "Revised", "Ben"],
        ylabel="Median approach speed (m/s)",
    )
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
        axis.set_ylim(bottom=0)
        axis.margins(x=0.12)
    fig.savefig(audit / "matched-approaches.png", dpi=160)
    plt.close(fig)
    flights = {r["task"]: r for r in episodes}
    html = [
        '<!doctype html><meta charset="utf-8"><title>Indoor gate flight recordings</title><h1>Indoor gate flight recordings</h1><table><tr><th>Split</th><th>Flight</th><th>Gate speed (m/s)</th><th>Video</th></tr>'
    ]
    for r in rows:
        source = flights[r["name"]]["source"]
        html.append(
            f'<tr><td>{escape(r["split"])}</td><td>{escape(r["name"])}</td><td>{r["gate_speed_m_s"]}</td><td><a href="{source}/review.mp4">Play recording</a></td></tr>'
        )
    index.write_text("\n".join(html) + "</table>")
