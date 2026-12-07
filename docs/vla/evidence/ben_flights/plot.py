"""Plot phase-dependent stick use and speed at the recorded gate plane."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def rows(path: Path) -> list[dict[str, str]]:
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    phases = {r["group"].removeprefix("phase/"): r for r in rows(root / "controls.csv")}
    labels = [
        "gate approach",
        "crossing",
        "between crossings",
        "after last crossing",
        "final second",
    ]
    fig, (sticks, speeds) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    y = np.arange(len(labels))
    colors = ["#167d75", "#c27632", "#33599b"]
    for i, channel in enumerate(("roll", "pitch", "yaw")):
        values = [float(phases[k][f"{channel}_abs_p90"]) for k in labels]
        sticks.barh(
            y + (i - 1) * 0.23,
            values,
            height=0.21,
            color=colors[i],
            label=channel.title(),
        )
    sticks.set_yticks(y, [s.capitalize() for s in labels])
    sticks.invert_yaxis()
    sticks.set_xlabel("90th percentile of absolute stick deflection (%)")
    sticks.set_title("Pilot inputs by phase")
    sticks.legend(loc="lower right", frameon=False)
    passages = rows(root / "passages.csv")
    samples = [
        [
            float(r["crossing_speed_m_s"])
            for r in rows(root / "synthetic-comparison.csv")
            if r["task"] == "gate_pass"
        ],
        [
            float(r["speed_m_s"])
            for r in passages
            if r["task"] == "gate_1_lower_forward"
        ],
        [float(r["speed_m_s"]) for r in passages if r["direction"] == "forward"],
        [float(r["speed_m_s"]) for r in passages if r["direction"] == "reverse"],
    ]
    rng = np.random.default_rng(24)
    for i, values in enumerate(samples):
        heights = i + rng.uniform(-0.12, 0.12, len(values))
        speeds.scatter(
            values, heights, s=18, color=colors[2] if i == 0 else colors[0], alpha=0.65
        )
        speeds.plot(np.median(values), i, marker="|", ms=17, color="black", mew=2)
    speeds.set_yticks(
        range(4),
        [
            "Synthetic · G1 lower (40)",
            "Ben · G1 lower (3)",
            "Ben · all forward (18)",
            "Ben · returns (6)",
        ],
    )
    speeds.invert_yaxis()
    speeds.set_xlim(left=0)
    speeds.set_xlabel("3D speed at the gate plane (m/s)")
    speeds.set_title("Individual passages and median speeds")
    for axis in (sticks, speeds):
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="x", alpha=0.18)
        axis.set_axisbelow(True)
    fig.savefig(root / "flight-controls.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
