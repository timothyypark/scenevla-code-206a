"""Independently score achieved pilot flights, negative controls and expert speed profiles."""

import argparse
import copy
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

from docs.vla.evidence.ben_flights.analyze import crossings, save_csv
from docs.vla.evidence.controller_robustness.score import score
from drone_vla.episode_catalog import read_json
from drone_vla.missions import Mission
from drone_vla.synthetic_recording import states
from drone_vla.trajectory import dump_json
from drone_vla.waypoint_labels import measured_actions


def profiles(t: np.ndarray, speed: np.ndarray, start: float, end: float) -> np.ndarray:
    """Sample the speed curve on a common phase-progress axis, preserving magnitude."""
    return np.interp(np.linspace(start, end, 21), t, speed)


def heading_speed(q: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Absolute world yaw rate in degrees per second for Hamilton wxyz poses."""
    w, x, y, z = q.T
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return np.abs(np.rad2deg(np.gradient(yaw, t)))


def held_out(
    batch: Path, number: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    folder = batch / f"episode_{number:06d}"
    with np.load(folder / "telemetry.npz") as d:
        t, p, v = d["t_sim"], d["position"], d["velocity"]
        turn_rate = heading_speed(d["orientation_wxyz"], t)
    return (
        t,
        np.linalg.norm(v, axis=1),
        turn_rate,
        crossings(read_json(folder / "manifest.json")["gate_layout"], p, v, t),
    )


def audit(root: Path, expert: Path, output: Path) -> None:
    design = read_json(root / "design.json")
    cases = {row["name"]: row for row in design["cases"]}
    templates = defaultdict(set)
    for case in cases.values():
        for field in ("gate_expert", "object_expert"):
            if field in case:
                templates[case["split"]].add(case[field])
    assert templates["train"].isdisjoint(templates["val"])
    assert set(design["held_back_expert_episodes"]).isdisjoint(
        set.union(*templates.values())
    )
    assert all(
        (c["split"] == "test")
        == ((c["gate"], c["opening"], c["target"]) == (1, "upper", "dino"))
        for c in cases.values()
    )
    # Pairing is a property of the actual saved reference, independent of its name.
    for _, pair in groupby(sorted(cases), key=lambda name: name.rsplit("_", 1)[0]):
        baseline, faster = pair
        with (
            np.load(root / "attempts" / baseline / "episode_000000/reference.npz") as a,
            np.load(root / "attempts" / faster / "episode_000000/reference.npz") as b,
        ):
            for k in ("points", "angles", "steps"):
                np.testing.assert_array_equal(a[k], b[k])
            assert a["durations"].sum() > b["durations"].sum()
    gate_experts = {
        (1, "lower"): 8,
        (1, "upper"): 11,
        (2, "upper"): 14,
        (2, "lower"): 17,
    }
    dataset, clips, labels = [], [], []
    negatives = {}
    for manifest in sorted(root.glob("batch_*/batch_manifest.json")):
        info = read_json(manifest)
        for entry in info["episodes"]:
            key = entry["mission"]
            case = cases[key]
            mission = Mission.read(Path(info["suite"]), key)
            folder = manifest.parent / entry["folder"]
            recording = folder / "physx"
            assert read_json(recording / "flight_complete.json")["physics_passed"]
            assert read_json(folder / "visibility/validation.json")["passed"]
            meta = read_json(folder / "mission.json")
            d = states(recording)
            t, p, q, v = (
                d[k]
                for k in ("t_sim", "position", "orientation_wxyz", "velocity_world")
            )
            speed = np.linalg.norm(v, axis=1)
            result = score(meta, mission, t, p, q, v)
            (hit,) = result["passages"]
            cross = hit["t_sim"]
            speed_cross = float(np.interp(cross, t, speed))
            ex = hit["exit_t_sim"]
            wrong_opening = copy.deepcopy(meta)
            wrong_opening["expected_passages"][0]["opening"] = (
                "lower" if case["opening"] == "upper" else "upper"
            )
            wrong_object = copy.deepcopy(meta)
            other = "christmas_dog" if case["target"] == "dino" else "christmas_dino"
            for phase in wrong_object["phases"]:
                if phase["kind"] == "observe":
                    phase["target"] = mission.target(other)
                    phase["requirements"]["target"] = other
            n = int(t.searchsorted(cross, side="right"))
            controls = {
                "stationary": score(
                    meta,
                    mission,
                    t,
                    p[[0]].repeat(len(t), axis=0),
                    q[[0]].repeat(len(t), axis=0),
                    v * 0,
                ),
                "wrong_opening": score(wrong_opening, mission, t, p, q, v),
                "stopped_at_plane": score(meta, mission, t[:n], p[:n], q[:n], v[:n]),
                "wrong_landmark": score(wrong_object, mission, t, p, q, v),
            }
            assert all(not r["success"] for r in controls.values()), key
            negatives[key] = {k: r["failures"] for k, r in controls.items()}
            gate_template = gate_experts[case["gate"], case["opening"]]
            t0, s0, turn0, h0 = held_out(expert, gate_template)
            expert_cross = h0[0]["time_s"]
            layout = read_json(
                expert / f"episode_{gate_template:06d}" / "manifest.json"
            )["gate_layout"]
            (local_hit,) = crossings(layout, p, v, t)
            assert (
                local_hit["level"] == case["opening"]
                and local_hit["direction"] == "forward"
            )
            np.testing.assert_allclose(local_hit["time_s"], cross, rtol=0, atol=0.001)
            turn_rate = heading_speed(q, t)
            obj_template = 2 if case["target"] == "dino" else 5
            t1, s1, turn1, _ = held_out(expert, obj_template)
            # Compare gate entry and landmark approach against separate expert clips.
            for phase, sim_curve, ben_curve in [
                (
                    "to_gate_plane",
                    profiles(t, speed, t[0], cross),
                    profiles(t0, s0, t0[0], expert_cross),
                ),
                (
                    "exit_to_finish",
                    profiles(t, speed, ex, t[-1]),
                    profiles(t1, s1, t1[0], t1[-1]),
                ),
            ]:
                for i, (sim, ben) in enumerate(zip(sim_curve, ben_curve, strict=True)):
                    clips.append(
                        {
                            "case": key,
                            "phase": phase,
                            "progress_pct": 5 * i,
                            "sim_m_s": float(sim),
                            "expert_m_s": float(ben),
                        }
                    )
            ticks = np.arange(0, d["tick"][-1] - 720 + 1, 160)
            actions = np.stack(
                [measured_actions(d, ticks, h) for h in (240, 480, 720)], axis=1
            )
            event = read_json(recording / "validation.json")["events"][0]
            np.testing.assert_allclose(event["t_sim"], cross, atol=0.02)
            times = ticks / 480
            phase_names = np.where(
                times < cross - 0.75,
                "approach",
                np.where(
                    times < cross + 0.75,
                    "crossing",
                    np.where(times < ex, "exit", "landmark"),
                ),
            )
            for group in np.unique(phase_names):
                labels.append((case["split"], group, actions[phase_names == group]))
            dataset.append(
                {
                    "name": key,
                    "split": case["split"],
                    "start": case["start"],
                    "pace": case["pace"],
                    "gate": case["gate"],
                    "opening": case["opening"],
                    "target": case["target"],
                    "benchmark_pass": result["success"],
                    "failure": " | ".join(result["failures"]),
                    "duration_s": float(t[-1]),
                    "gate_plane_s": cross,
                    "gate_exit_s": ex,
                    "crossing_speed_m_s": speed_cross,
                    "approach_median_speed_m_s": float(np.median(speed[t < cross])),
                    "approach_below_0_05_m_s_pct": float(
                        100 * np.mean(speed[t < cross] < 0.05)
                    ),
                    "crossing_lateral_m": local_hit["lateral_m"],
                    "crossing_vertical_m": local_hit["vertical_m"],
                    "incidence_deg": local_hit["incidence_deg"],
                    "approach_yaw_rate_p90_deg_s": float(
                        np.percentile(turn_rate[t < cross - 0.75], 90)
                    ),
                    "crossing_yaw_rate_p90_deg_s": float(
                        np.percentile(turn_rate[abs(t - cross) <= 0.75], 90)
                    ),
                    "final_yaw_rate_p90_deg_s": float(
                        np.percentile(turn_rate[t >= t[-1] - 1], 90)
                    ),
                    "expert_lateral_m": h0[0]["lateral_m"],
                    "expert_vertical_m": h0[0]["vertical_m"],
                    "expert_incidence_deg": h0[0]["incidence_deg"],
                    "expert_crossing_speed_m_s": h0[0]["speed_m_s"],
                    "expert_approach_median_speed_m_s": float(
                        np.median(s0[t0 < expert_cross])
                    ),
                    "expert_approach_below_0_05_m_s_pct": float(
                        100 * np.mean(s0[t0 < expert_cross] < 0.05)
                    ),
                    "expert_approach_yaw_rate_p90_deg_s": float(
                        np.percentile(turn0[t0 < expert_cross - 0.75], 90)
                    ),
                    "expert_crossing_yaw_rate_p90_deg_s": float(
                        np.percentile(turn0[abs(t0 - expert_cross) <= 0.75], 90)
                    ),
                    "expert_final_yaw_rate_p90_deg_s": float(
                        np.percentile(turn1[t1 >= t1[-1] - 1], 90)
                    ),
                    "terminal_max_speed_m_s": result["terminal_max_speed_m_s"],
                    "minimum_clearance_m": read_json(recording / "validation.json")[
                        "minimum_clearance_lower_bound_m"
                    ],
                    "gate_phase_windows": int((phase_names == "crossing").sum()),
                    "post_exit_windows": int((times >= ex).sum()),
                    "windows": len(ticks),
                }
            )
    assert len(dataset) == len(cases)
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "flights.csv", dataset)
    save_csv(output / "speed-profiles.csv", clips)
    dump_json(output / "negative-controls.json", negatives)
    stats = read_json(Path("outputs/models/vla_12_5/dataset_statistics.json"))[
        "drone_scene_waypoint"
    ]["action"]
    coverage = defaultdict(list)
    for split, phase, values in labels:
        coverage[split, phase].append(values)
        coverage["ALL", "all"].append(values)
    clipping = []
    low, high = (np.reshape(stats[k], (3, 4)) for k in ("q01", "q99"))
    for (split, phase), arrays in sorted(coverage.items()):
        values = np.concatenate(arrays)
        outside = (values < low) | (values > high)
        for i, h in enumerate((0.5, 1.0, 1.5)):
            r = {"split": split, "phase": phase, "horizon_s": h, "windows": len(values)}
            for j, axis in enumerate(("forward", "left", "up", "yaw")):
                r[axis + "_outside_pct"] = float(100 * outside[:, i, j].mean())
            r["any_translation_outside_pct"] = float(
                100 * outside[:, i, :3].any(axis=1).mean()
            )
            clipping.append(r)
    save_csv(output / "checkpoint-range-audit.csv", clipping)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("expert", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.root, args.expert, args.output)
