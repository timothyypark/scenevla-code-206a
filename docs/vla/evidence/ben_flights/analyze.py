"""Measure the expert pilot batch on the simulator clock, in gate and body coordinates."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from drone_vla.hid_calibration import CHANNELS, pwm
from drone_vla.synthetic_recording import digest, states
from drone_vla.waypoint_labels import measured_actions

SIGNALS = (*CHANNELS, "speed_m_s", "vertical_m_s", "heading_rate_deg_s")
HZ = 400


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}
            )


def crossings(
    layout: dict, position: np.ndarray, velocity: np.ndarray, time: np.ndarray
) -> list[dict]:
    """Interpolate body-center hits in the recorded aperture plane and clip to its rectangle."""
    result = []
    asset = layout["asset"]
    for gate in layout["instances"]:
        transform = np.array(gate["world_from_gate"])
        local = (position - transform[:3, 3]) @ transform[:3, :3]
        for i in np.flatnonzero(np.diff(local[:, 1] >= 0)):
            a, b = local[i : i + 2]
            f = -a[1] / (b[1] - a[1])
            hit = a + f * (b - a)
            for level, (lo, hi) in enumerate(
                zip(
                    asset["flight_corridor_mins"],
                    asset["flight_corridor_maxs"],
                    strict=True,
                )
            ):
                if lo[0] <= hit[0] <= hi[0] and lo[2] <= hit[2] <= hi[2]:
                    v = (velocity[i] + f * (velocity[i + 1] - velocity[i])) @ transform[
                        :3, :3
                    ]
                    result.append(
                        {
                            "gate": gate["id"],
                            "level": ("lower", "upper")[level],
                            "direction": "forward" if b[1] > a[1] else "reverse",
                            "time_s": float(time[i] + f * (time[i + 1] - time[i])),
                            "lateral_m": float(hit[0] - (hi[0] + lo[0]) / 2),
                            "vertical_m": float(hit[2] - (hi[2] + lo[2]) / 2),
                            "speed_m_s": float(np.linalg.norm(v)),
                            "normal_speed_m_s": float(abs(v[1])),
                            "incidence_deg": float(
                                np.rad2deg(np.arctan2(np.hypot(v[0], v[2]), abs(v[1])))
                            ),
                        }
                    )
    return sorted(result, key=lambda e: e["time_s"])


def summarize(name: str, blocks: list[np.ndarray]) -> dict:
    data = np.concatenate(blocks)
    row = {"group": name, "flights": len(blocks), "seconds": len(data) / HZ}
    for signal, values in zip(SIGNALS, data.T, strict=True):
        for p, value in zip(
            (10, 50, 90), np.percentile(values, [10, 50, 90]), strict=True
        ):
            row[f"{signal}_p{p}"] = float(value)
    for i in (0, 1, 3):
        row[f"{CHANNELS[i]}_abs_p90"] = float(np.percentile(abs(data[:, i]), 90))
        row[f"{CHANNELS[i]}_active_pct"] = float(100 * np.mean(abs(data[:, i]) > 5))
    row["pitch_yaw_both_active_pct"] = float(
        100 * np.mean((abs(data[:, 1]) > 5) & (abs(data[:, 3]) > 5))
    )
    row["heading_rate_abs_p90_deg_s"] = float(np.percentile(abs(data[:, -1]), 90))
    return row


def waypoint_ranges(groups: dict[str, list[np.ndarray]], stats: dict) -> list[dict]:
    rows = []
    low, high = (np.asarray(stats[k]).reshape(3, 4) for k in ("q01", "q99"))
    for group, blocks in sorted(groups.items()):
        data = np.concatenate(blocks)
        for i, horizon in enumerate((0.5, 1.0, 1.5)):
            action = data[:, i]
            outside = (action < low[i]) | (action > high[i])
            row = {
                "group": group,
                "horizon_s": horizon,
                "windows": len(action),
                "any_position_outside_pct": 100
                * float(outside[:, :3].any(axis=1).mean()),
            }
            for j, component in enumerate(("forward_m", "left_m", "up_m", "yaw_rad")):
                for p in (10, 50, 90):
                    row[f"{component}_p{p}"] = float(np.percentile(action[:, j], p))
                row[f"{component}_outside_pct"] = 100 * float(outside[:, j].mean())
            rows.append(row)
    return rows


def synthetic_comparison(release: Path, campaign: Path) -> list[dict]:
    manifest = read_json(release / "release.json")
    rows = []
    for entry in manifest["episodes"]:
        if entry["split"] != "train" or entry["task"] not in {
            "approach_dino",
            "approach_dog",
            "gate_pass",
        }:
            continue
        folder = campaign / manifest["source_campaign"] / entry["source"] / "physx"
        state = states(folder)
        t = state["t_sim"]
        speed = np.linalg.norm(state["velocity_world"], axis=1)
        gate_speed = ""
        if entry["task"] == "gate_pass":
            (event,) = read_json(folder / "validation.json")["events"]
            assert (event["gate"], event["opening"], event["direction"]) == (
                1,
                "lower",
                "forward",
            )
            gate_speed = float(np.interp(event["t_sim"], t, speed))
        rows.append(
            {
                "task": entry["task"],
                "flight": entry["source"],
                "duration_s": float(t[-1] - t[0]),
                "speed_median_m_s": float(np.median(speed)),
                "speed_p90_m_s": float(np.percentile(speed, 90)),
                "crossing_speed_m_s": gate_speed,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--release",
        type=Path,
        default=Path("outputs/datasets/controller_scene_waypoints_1000_v1"),
    )
    parser.add_argument("--campaign", type=Path, default=Path("outputs/synthetic"))
    parser.add_argument(
        "--stats",
        type=Path,
        default=Path("outputs/models/vla_12_5/dataset_statistics.json"),
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    groups: dict[str, list[np.ndarray]] = defaultdict(list)
    actions: dict[str, list[np.ndarray]] = defaultdict(list)
    flights, events, persistence = [], [], []
    for line in (args.batch / "episodes.jsonl").read_text().splitlines():
        entry = json.loads(line)
        folder = args.batch / Path(entry["episode"]).name
        manifest = read_json(folder / "manifest.json")
        review = read_json(folder / "review.json")
        assert (
            manifest["control_source"] == "hid"
            and manifest["flight_mode"] == "angle"
            and review["success"]
        )
        assert digest(folder / "telemetry.npz") == entry["telemetry_sha256"]
        with np.load(folder / "telemetry.npz") as record:
            t, pos, vel, quat, rc = (
                record[k]
                for k in ("t_sim", "position", "velocity", "orientation_wxyz", "rc")
            )
        assert np.allclose(np.diff(t), 1 / HZ, rtol=0, atol=1e-7)
        # Validate the emitted channel order against this pilot's calibrated HID packets.
        for packet_line in (folder / "inputs.jsonl").read_text().splitlines():
            packet = json.loads(packet_line)["packet"]
            sticks = packet["sample"]["sticks"]
            if not packet["stop"]:
                assert pwm(sticks, True)[:4] == packet["rc"][:4]
        assert np.all(rc[:-1, 4] > 1500)
        controls = (rc[:, :4] - [1500, 1500, 1000, 1500]) / [5, 5, 10, 5]
        w, x, y, z = quat.T
        yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        speed = np.linalg.norm(vel, axis=1)
        # Treat each telemetry sample as the held command over its following interval.
        data = np.column_stack(
            (controls, speed, vel[:, 2], np.rad2deg(np.gradient(yaw, t)))
        )[:-1]
        task = entry["task_group"]
        if task == "object_approach":
            task = "approach_dog" if "dog" in entry["instruction"] else "approach_dino"
        hits = crossings(manifest["gate_layout"], pos, vel, t)
        n = entry["episode_number"]
        events.extend(dict(episode=n, task=task, **e) for e in hits)
        phase = np.full(len(data), "object approach", dtype=object)
        if task.startswith("gate"):
            _, number, first_level, *_ = task.split("_")
            expected = [(f"stacked_0{number}", first_level, "forward")]
            if task.endswith("reverse"):
                expected.append((f"stacked_0{number}", "upper", "reverse"))
            assert [(e["gate"], e["level"], e["direction"]) for e in hits] == expected
            phase[:] = "gate approach"
            if len(hits) > 1:
                phase[t[:-1] > hits[0]["time_s"]] = "between crossings"
            phase[t[:-1] > hits[-1]["time_s"]] = "after last crossing"
            for event in hits:
                phase[np.abs(t[:-1] - event["time_s"]) <= 0.75] = "crossing"
        else:
            assert not hits
        phase[-HZ:] = "final second"
        state = {
            "tick": np.arange(len(t)),
            "t_sim": t,
            "position": pos,
            "orientation_wxyz": quat,
        }
        ticks = np.rint(np.arange(((len(t) - 1 - 600) * 3) // HZ + 1) * HZ / 3).astype(
            int
        )
        targets = np.stack(
            [measured_actions(state, ticks, h) for h in (200, 400, 600)], axis=1
        )
        actions["all"].append(targets)
        actions[f"task/{task}"].append(targets)
        for label in np.unique(phase[ticks]):
            actions[f"phase/{label}"].append(targets[phase[ticks] == label])
        for label in np.unique(phase):
            groups[f"phase/{label}"].append(data[phase == label])
        groups["all"].append(data)
        groups[f"task/{task}"].append(data)
        flights.append(
            {
                "episode": n,
                "task": task,
                "duration_s": float(t[-1]),
                "path_m": float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()),
                "speed_median_m_s": float(np.median(speed)),
                "speed_p90_m_s": float(np.percentile(speed, 90)),
                "final_second_speed_median_m_s": float(np.median(speed[-HZ - 1 : -1])),
                "crossings": len(hits),
            }
        )
        for i, channel in enumerate(CHANNELS):
            signal = controls[:-1, i]
            # Within-flight autocorrelation retains the pilot's sustained maneuvers.
            for lag in (0.1, 0.25, 0.5, 1.0):
                k = round(HZ * lag)
                left, right = signal[:-k], signal[k:]
                if left.std() > 0 and right.std() > 0:
                    persistence.append(
                        {
                            "episode": n,
                            "task": task,
                            "channel": channel,
                            "lag_s": lag,
                            "correlation": float(np.corrcoef(left, right)[0, 1]),
                        }
                    )
    save_csv(args.output / "flights.csv", flights)
    save_csv(args.output / "passages.csv", events)
    save_csv(
        args.output / "controls.csv",
        [summarize(k, v) for k, v in sorted(groups.items())],
    )
    save_csv(args.output / "control-persistence.csv", persistence)
    stats = read_json(args.stats)["drone_scene_waypoint"]["action"]
    save_csv(args.output / "waypoint-ranges.csv", waypoint_ranges(actions, stats))
    save_csv(
        args.output / "synthetic-comparison.csv",
        synthetic_comparison(args.release, args.campaign),
    )


if __name__ == "__main__":
    main()
