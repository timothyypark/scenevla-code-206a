"""Pair the saved videos with maps and event-aligned camera samples for visual review."""

import argparse
import csv
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from drone_vla.replay_map import FlightTrack, ReplayMap, label
from drone_vla.synthetic_recording import states
from drone_vla.waypoint_policy import scene_map


def plot_speeds(root: Path, flights: list[dict], output: Path) -> None:
    """Align each synthetic flight leg with an independent expert demonstration."""
    by_name = {r["name"]: r for r in flights}
    curves = defaultdict(lambda: defaultdict(list))
    with (root / "audit/speed-profiles.csv").open() as stream:
        for row in csv.DictReader(stream):
            case = by_name[row["case"]]
            title = (
                f"Gate {case['gate']} {case['opening']}"
                if row["phase"] == "to_gate_plane"
                else (
                    "Dog approach" if case["target"] == "dog" else "Dinosaur approach"
                )
            )
            curve = curves[title][case["name"]]
            assert int(row["progress_pct"]) == 5 * len(curve)
            curve.append((float(row["sim_m_s"]), float(row["expert_m_s"])))
    titles = [
        "Gate 1 lower",
        "Gate 1 upper",
        "Dog approach",
        "Gate 2 lower",
        "Gate 2 upper",
        "Dinosaur approach",
    ]
    figure, axes = plt.subplots(
        2, 3, figsize=(10, 5.5), sharex=True, sharey=True, layout="constrained"
    )
    progress = np.arange(0, 101, 5)
    for title, axis in zip(titles, axes.flat, strict=True):
        group = curves[title]
        experts = np.asarray([curve for curve in group.values()])[:, :, 1]
        assert np.all(experts == experts[0])
        axis.plot(
            progress,
            experts[0],
            color="#282828",
            linestyle="--",
            label="Ben, held-out flight",
        )
        for pace, color in [("baseline", "#126593"), ("faster", "#ae4a17")]:
            samples = np.asarray(
                [
                    curve
                    for name, curve in group.items()
                    if by_name[name]["pace"] == pace
                ]
            )[:, :, 0]
            low, median, high = np.percentile(samples, [10, 50, 90], axis=0)
            axis.fill_between(progress, low, high, color=color, alpha=0.15, linewidth=0)
            axis.plot(progress, median, color=color, label=pace.capitalize())
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.22)
        axis.set_xlim(0, 100)
    peak = max(
        max(s, e)
        for group in curves.values()
        for curve in group.values()
        for s, e in curve
    )
    axes[0, 0].set_ylim(0, peak * 1.04)
    axes[0, 0].legend(fontsize=8)
    figure.supxlabel("Elapsed fraction of each flight leg (%)")
    figure.supylabel("Achieved speed (m/s)")
    figure.savefig(output, dpi=170)
    plt.close(figure)


def review(root: Path, release: Path) -> None:
    output = root / "review"
    output.mkdir(exist_ok=True)
    graph = scene_map(release)
    with (root / "audit/flights.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    plot_speeds(root, rows, output / "speed-profiles.png")
    html = [
        "<!doctype html><meta charset=utf-8><title>Gate-to-landmark flights</title>",
        "<style>body{font:16px system-ui;margin:2rem auto;max-width:1160px;color:#17232a}video{width:48%}img{max-width:100%}section{margin:2rem 0}</style>",
        "<h1>Gate-to-landmark flights</h1><p>Baseline on the left, faster on the right. The images below each video pair show approach, gate clearance and final view. Each map shows the achieved path.</p>",
        '<img src="speed-profiles.png" alt="Speed by flight leg"><p>Solid curves show synthetic medians with the middle 80% shaded. The dashed curve is one held-back human flight per maneuver. Each leg uses its own elapsed time.</p>',
    ]
    key = lambda r: (int(r["gate"]), r["opening"], r["target"], int(r["start"]))
    for (gate, opening, target, start), pair in groupby(sorted(rows, key=key), key):
        lanes = sorted(pair, key=lambda r: r["pace"])
        assert [r["pace"] for r in lanes] == ["baseline", "faster"]
        tracks = []
        for row in lanes:
            d = states(root / "attempts" / row["name"] / "episode_000000/physx")
            w, x, y, z = d["orientation_wxyz"].T
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            tracks.append(FlightTrack(d["t_sim"], d["position"], yaw))
        chart = ReplayMap(graph, tracks, 200, 140)
        image = np.full((340, 976, 3), 28, np.uint8)
        name = f"g{gate}_{opening}_{target}_s{start}"
        videos = []
        for n, row in enumerate(lanes):
            path = root / "attempts" / row["name"] / "episode_000000" / "review.mp4"
            cap = cv2.VideoCapture(str(path))
            assert cap.isOpened()
            times = [
                max(0, float(row["gate_plane_s"]) - 2),
                float(row["gate_exit_s"]),
                float(row["duration_s"]) - 0.5,
            ]
            y = 170 * n
            label(
                image,
                f"{row['pace'].capitalize()} | {float(row['crossing_speed_m_s']):.3f} m/s at plane",
                (7, y + 19),
                0.51,
            )
            for j, t in enumerate(times):
                cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * cap.get(cv2.CAP_PROP_FPS)))
                ok, pixels = cap.read()
                assert ok
                image[y + 25 : y + 166, 256 * j : 256 * (j + 1)] = cv2.resize(
                    pixels, (256, 141), interpolation=cv2.INTER_AREA
                )
            cap.release()
            image[y + 25 : y + 165, 772:972] = chart.frame(n, tracks[n].time[-1])
            videos.append(
                f'<video controls preload="none" src="../{path.relative_to(root)}"></video>'
            )
        assert cv2.imwrite(str(output / f"{name}.jpg"), image)
        html.append(
            f"<section><h2>Gate {gate} {opening} → {target} · start {start} · {lanes[0]['split']}</h2>{' '.join(videos)}<img loading=lazy src='{name}.jpg'></section>"
        )
    (output / "index.html").write_text("\n".join(html))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("release", type=Path)
    args = parser.parse_args()
    review(args.root.resolve(), args.release)
