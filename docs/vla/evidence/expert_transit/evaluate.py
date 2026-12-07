"""Compare achieved motion with held-back expert flights and score the ordered task."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from docs.vla.evidence.ben_flights.analyze import crossings, save_csv
from docs.vla.evidence.controller_robustness.score import score
from docs.vla.evidence.expert_pilot.audit import heading_speed
from docs.vla.evidence.expert_pilot.collect import GATE_EPISODES
from drone_vla.episode_catalog import read_json
from drone_vla.missions import ROOT, Mission
from drone_vla.scene import Scene
from drone_vla.synthetic_recording import states
from drone_vla.trajectory import dump_json
from drone_vla.trajectory_validation import Geometry


def transit_metrics(t: np.ndarray, v: np.ndarray, entry: float, finish: float) -> dict:
    speed = np.linalg.norm(v, axis=1)
    approach = speed[t < entry]
    # Count actual slow intervals of at least half a second, excluding launch.
    idx = (t > 0.5) & (t < finish) & (speed < 0.05)
    edges = np.flatnonzero(np.diff(np.r_[False, idx, False]))
    durations = (edges[1::2] - edges[::2]) * np.median(np.diff(t))
    return {
        "time_to_plane_s": entry,
        "gate_speed_m_s": float(np.interp(entry, t, speed)),
        "approach_median_m_s": float(np.median(approach)),
        "approach_near_rest_pct": 100 * float(np.mean(approach < 0.05)),
        "transit_median_m_s": float(np.median(speed[t < finish])),
        "transit_slow_bouts": int(np.sum(durations >= 0.5)),
        "transit_slow_seconds": float(durations[durations >= 0.5].sum()),
    }


@lru_cache
def human(expert: Path, gate: int, opening: str) -> tuple[dict, dict]:
    folder = expert / f"episode_{GATE_EPISODES[gate, opening] + 2:06}"
    layout = read_json(folder / "manifest.json")["gate_layout"]
    with np.load(folder / "telemetry.npz") as data:
        t, p, v = (data[k] for k in ("t_sim", "position", "velocity"))
        (hit,) = crossings(layout, p, v, t)
        return {
            **transit_metrics(t - t[0], v, hit["time_s"] - t[0], t[-1] - t[0]),
            **hit,
        }, layout


def evaluate(root: Path, expert: Path, wave: int, recorded: bool) -> None:
    design = read_json(root / "design.json")
    config = read_json(root / "inputs.json")["suite"]
    scene = Scene.read(ROOT / config["scene"], ROOT / config["gate_layout"])
    hardware = yaml.safe_load((ROOT / config["hardware"]).read_text())
    cases = {r["name"]: r for r in design["cases"] if r["wave"] <= wave}
    results: list[dict] = []
    for batch in sorted({c["batch"] for c in cases.values()}):
        group = root / batch
        if recorded:
            assert read_json(group / "collection_complete.json")["qualified"] == 8
        info = read_json(group / "batch_manifest.json")
        for entry in info["episodes"]:
            folder = group / entry["folder"]
            row = cases[entry["mission"]]
            meta = read_json(folder / "mission.json")
            # The recording carries its resolved mission and geometry. These remain
            # usable after extraction on a machine with a different checkout path.
            mission = Mission(
                meta["mission"],
                scene,
                Geometry(read_json(folder / "geometry.json")),
                hardware,
            )
            if recorded:
                assert read_json(folder / "visibility/validation.json")["passed"]
                trace = states(folder / "physx")
            else:
                with np.load(folder / "executed.npz") as data:
                    trace = {
                        k: data[k]
                        for k in (
                            "t_sim",
                            "position",
                            "orientation_wxyz",
                            "velocity_world",
                        )
                    }
            t, p, q, v = (
                trace[k]
                for k in ("t_sim", "position", "orientation_wxyz", "velocity_world")
            )
            outcome = score(meta, mission, t, p, q, v)
            ref, layout = human(expert, row["gate"], row["opening"])
            (hit,) = crossings(layout, p, v, t)
            assert hit["level"] == row["opening"] and hit["direction"] == "forward"
            finish = next(
                ph["start_s"]
                for ph in meta["phases"]
                if ph["kind"] in ("observe", "terminal_hover")
            )
            # The object and gate reference maneuvers are separate pilot flights.
            # Compare the object transit with its own held-back demonstration.
            object_metrics = {
                "object_transit_median_m_s": None,
                "expert_object_median_m_s": None,
                "terminal_standoff_m": None,
                "expert_terminal_standoff_m": None,
            }
            if row["target"] != "gate":
                center = np.array(
                    mission.target("christmas_" + row["target"])["center"]
                )
                demo = 2 if row["target"] == "dino" else 5
                with np.load(expert / f"episode_{demo:06}" / "telemetry.npz") as obj:
                    object_metrics = {
                        "object_transit_median_m_s": float(
                            np.median(
                                np.linalg.norm(
                                    v[
                                        (t > outcome["passages"][0]["exit_t_sim"])
                                        & (t < finish)
                                    ],
                                    axis=1,
                                )
                            )
                        ),
                        "expert_object_median_m_s": float(
                            np.median(
                                np.linalg.norm(
                                    obj["velocity"][
                                        obj["t_sim"] < obj["t_sim"][-1] - 1
                                    ],
                                    axis=1,
                                )
                            )
                        ),
                        "terminal_standoff_m": float(
                            np.median(
                                np.linalg.norm(p[t >= t[-1] - 1] - center, axis=1)
                            )
                        ),
                        "expert_terminal_standoff_m": float(
                            np.median(
                                np.linalg.norm(
                                    obj["position"][
                                        obj["t_sim"] >= obj["t_sim"][-1] - 1
                                    ]
                                    - center,
                                    axis=1,
                                )
                            )
                        ),
                    }
            results.append(
                {
                    **row,
                    **object_metrics,
                    "approach_heading_rate_p90_deg_s": float(
                        np.percentile(heading_speed(q, t)[t < hit["time_s"]], 90)
                    ),
                    **transit_metrics(t, v, hit["time_s"], finish),
                    "duration_s": float(t[-1]),
                    "lateral_m": hit["lateral_m"],
                    "vertical_m": hit["vertical_m"],
                    "incidence_deg": hit["incidence_deg"],
                    "expert_gate_speed_m_s": ref["gate_speed_m_s"],
                    "expert_approach_median_m_s": ref["approach_median_m_s"],
                    "expert_lateral_m": ref["lateral_m"],
                    "expert_vertical_m": ref["vertical_m"],
                    "expert_incidence_deg": ref["incidence_deg"],
                    "mission_success": outcome["success"],
                    "failure": " | ".join(outcome["failures"]),
                }
            )
    assert len(results) == len(cases)
    out = root / "evaluation" / f"wave{wave}-{'recorded' if recorded else 'cpu'}"
    out.mkdir(exist_ok=True, parents=True)
    save_csv(out / "flights.csv", results)
    # Report each opening separately. The held-back reference is one expert
    # flight per opening, so repeating it for many simulator starts adds no evidence.
    by_opening = defaultdict(list)
    for row in results:
        if row["controller"] == "continuous":
            by_opening[row["gate"], row["opening"]].append(row)
    gate_summary = []
    for (gate, opening), group in sorted(by_opening.items()):
        metrics = (
            "approach_median_m_s",
            "gate_speed_m_s",
            "incidence_deg",
            "lateral_m",
            "vertical_m",
        )
        gate_summary.append(
            {
                "gate": gate,
                "opening": opening,
                "flights": len(group),
                **{key: float(np.median([r[key] for r in group])) for key in metrics},
                **{f"expert_{key}": group[0][f"expert_{key}"] for key in metrics},
            }
        )
    save_csv(out / "gate-comparison.csv", gate_summary)
    pairs = defaultdict(dict)
    for r in results:
        if r["paired"]:
            pairs[r["seed"]][r["controller"]] = r
    comparisons = []
    for seed, pair in pairs.items():
        a, b = pair["baseline"], pair["continuous"]
        comparisons.append(
            {
                "seed": seed,
                "gate": a["gate"],
                "opening": a["opening"],
                "time_ratio": b["time_to_plane_s"] / a["time_to_plane_s"],
                "duration_ratio": b["duration_s"] / a["duration_s"],
                "transit_speed_gain": b["transit_median_m_s"] - a["transit_median_m_s"],
                "slow_seconds_saved": a["transit_slow_seconds"]
                - b["transit_slow_seconds"],
                "expert_approach_error_reduction": abs(
                    a["approach_median_m_s"] - a["expert_approach_median_m_s"]
                )
                - abs(b["approach_median_m_s"] - b["expert_approach_median_m_s"]),
            }
        )
    assert len(pairs) == 16
    save_csv(out / "pairs.csv", comparisons)
    med = {
        k: float(np.median([r[k] for r in comparisons]))
        for k in comparisons[0]
        if k not in ("seed", "gate", "opening")
    }
    qualified = (
        all(r["mission_success"] for r in results)
        and med["time_ratio"] <= 0.75
        and med["duration_ratio"] <= 0.8
        and med["slow_seconds_saved"] > 0
        and med["transit_speed_gain"] > 0
        and sum(
            r["time_ratio"] < 1 and r["expert_approach_error_reduction"] > 0
            for r in comparisons
        )
        >= 12
    )
    dump_json(
        out / "summary.json",
        {
            "flights": len(results),
            "mission_passes": sum(r["mission_success"] for r in results),
            "matched_pairs": len(pairs),
            "median_paired": med,
            "qualified": qualified,
        },
    )
    assert qualified, f"Generator review required: {out}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("expert", type=Path)
    parser.add_argument("--wave", type=int, choices=[1, 2], required=True)
    parser.add_argument("--recorded", action="store_true")
    a = parser.parse_args()
    evaluate(a.root, a.expert, a.wave, a.recorded)
