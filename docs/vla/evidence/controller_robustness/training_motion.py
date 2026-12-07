"""Measure motion at the supervised training ticks used by the waypoint exporter."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from drone_vla.synthetic_recording import states
from drone_vla.waypoint_labels import measured_actions


def summarize(family: str, flights: list[np.ndarray]) -> dict:
    distance, turn, speed, crossing, exit_gate = np.concatenate(flights).T
    return {
        "family": family,
        "flights": len(flights),
        "frames": len(distance),
        "within_1cm_and_2deg": int(((distance <= 1) & (turn <= 2)).sum()),
        "within_10cm": int((distance <= 10).sum()),
        "over_20cm": int((distance > 20).sum()),
        "turn_over_10deg": int((turn > 10).sum()),
        "future_spans_gate_plane": int(crossing.sum()),
        "future_spans_gate_exit": int(exit_gate.sum()),
        "median_distance_cm": round(float(np.median(distance)), 2),
        "p90_distance_cm": round(float(np.percentile(distance, 90)), 2),
        "median_speed_m_s": round(float(np.median(speed)), 3),
        "p90_speed_m_s": round(float(np.percentile(speed, 90)), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--release",
        type=Path,
        default=Path("outputs/datasets/controller_scene_waypoints_1000_v1"),
    )
    parser.add_argument("--campaign", type=Path, default=Path("outputs/synthetic"))
    args = parser.parse_args()
    manifest = json.loads((args.release / "release.json").read_text())
    assert manifest["physics_hz"] == 480 and manifest["observation_hz"] == 3
    by_family: dict[str, list[np.ndarray]] = defaultdict(list)
    for entry in manifest["episodes"]:
        if entry["split"] != "train":
            continue
        folder = args.campaign / manifest["source_campaign"] / entry["source"] / "physx"
        state = states(folder)
        ticks = np.arange(0, state["tick"][-1] - 720 + 1, 160)
        assert len(ticks) == entry["examples"]
        action = measured_actions(state, ticks, 720)
        speed = np.linalg.norm(
            state["velocity_world"][np.searchsorted(state["tick"], ticks)], axis=1
        )
        # Count a supervised frame once if its prediction window contains the event.
        times = ticks / 480
        events = json.loads((folder / "validation.json").read_text())["events"]
        crossing = np.zeros(len(ticks), dtype=bool)
        exit_gate = crossing.copy()
        for event in events:
            for field, mask in (("t_sim", crossing), ("exit_t_sim", exit_gate)):
                mask |= (times < event[field]) & (event[field] <= times + 1.5)
        by_family[entry["task"]].append(
            np.column_stack(
                (
                    100 * np.linalg.norm(action[:, :3], axis=1),
                    np.abs(np.rad2deg(action[:, 3])),
                    speed,
                    crossing,
                    exit_gate,
                )
            )
        )
    rows = [summarize(task, flights) for task, flights in sorted(by_family.items())]
    rows.append(
        summarize("ALL", [f for flights in by_family.values() for f in flights])
    )
    assert rows[-1]["frames"] == manifest["split_examples"]["train"]
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
