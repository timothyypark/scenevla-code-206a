"""Summarize completed paired simulator runs and score frozen images after inference."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from replay import select

from drone_vla.waypoint_policy import SINGLE_FRAME_PROMPTS

FLIGHTS = Path("outputs/waypoint_validation")
RELEASE = Path("outputs/datasets/controller_scene_waypoints_1000_v1")


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def endpoints(predicted: np.ndarray, expert: np.ndarray) -> dict:
    distance = np.linalg.norm(expert[:, :3], axis=1)
    commanded = np.linalg.norm(predicted[:, :3], axis=1)
    error = np.linalg.norm((predicted - expert)[:, :3], axis=1)
    yaw = np.abs(np.rad2deg(np.angle(np.exp(1j * (predicted - expert)[:, 3]))))
    still = distance <= 0.02
    moving = distance > 0.1
    return {
        "frames": len(distance),
        "position_mae_cm": float(100 * error.mean()),
        "mean_absolute_yaw_deg": float(yaw.mean()),
        "median_command_cm": float(100 * np.median(commanded)),
        "median_expert_cm": float(100 * np.median(distance)),
        "moving_frames_over_10cm": int(moving.sum()),
        "moving_position_mae_cm": float(100 * error[moving].mean()),
        "near_stationary_frames_within_2cm": int(still.sum()),
        "near_stationary_command_over_15cm": int((still & (commanded > 0.15)).sum()),
        "near_stationary_position_mae_cm": float(100 * error[still].mean()),
        "commands_at_least_40cm": int((commanded >= 0.4).sum()),
        "beats_hold_position_frames": int((error < distance).sum()),
    }


def replay_results(study: Path, dest: Path, model: str) -> dict:
    full = read(FLIGHTS / "controller-codex-400/offline.json")["samples"]
    live = read(FLIGHTS / "controller-all-codex/protocol.json")
    indices = select(full, {r["episode"] for r in live})
    result = {}
    expert = np.array([r["expected"][-1] for r in full])
    result["archived_400"] = endpoints(
        np.array([r["prediction"][-1] for r in full]), expert
    )
    result["archived_400_hold"] = endpoints(np.zeros_like(expert), expert)
    expert = expert[indices]
    result["hold"] = endpoints(np.zeros_like(expert), expert)
    rows = []
    for style in SINGLE_FRAME_PROMPTS:
        predicted = []
        for i in indices:
            r = full[i]
            trial = read(study / "replay" / f"{i:06}-{style}.json")
            assert (
                trial["episode"],
                trial["tick"],
                trial["style"],
                trial["index"],
            ) == (r["episode"], r["tick"], style, i)
            assert trial.get("model", "gpt-6.2-sol") == model
            pred = np.array(trial["prediction"][-1])
            target = np.array(r["expected"][-1])
            predicted.append(pred)
            rows.append(
                {
                    "index": i,
                    "episode": r["episode"],
                    "tick": r["tick"],
                    "task": r["task"],
                    "style": style,
                    "expert_displacement_cm": round(
                        float(100 * np.linalg.norm(target[:3])), 3
                    ),
                    "commanded_displacement_cm": round(
                        float(100 * np.linalg.norm(pred[:3])), 3
                    ),
                    "position_error_cm": round(
                        float(100 * np.linalg.norm((pred - target)[:3])), 3
                    ),
                    "yaw_error_deg": round(
                        float(
                            np.abs(
                                np.rad2deg(np.angle(np.exp(1j * (pred - target)[3])))
                            )
                        ),
                        3,
                    ),
                }
            )
        result[style] = endpoints(np.array(predicted), expert)
    write_csv(dest / "frame-errors.csv", rows)
    return result


def training_views() -> dict:
    manifest = read(RELEASE / "release.json")
    centers = {
        o["id"]: np.array(o["position"])
        for o in read(RELEASE / "scene_graph.json")["objects"]
    }
    targets = {
        "approach_dog": "christmas_dog",
        "approach_dino": "christmas_dino",
        "observe_above": "christmas_dog",
    }
    samples = defaultdict(list)
    for entry in manifest["episodes"]:
        if entry["split"] != "train" or entry["task"] not in targets:
            continue
        folder = (
            Path("outputs/synthetic")
            / manifest["source_campaign"]
            / entry["source"]
            / "physx"
        )
        chunk = read(folder / "state/index.json")[-1]
        with np.load(folder / chunk["path"]) as data:
            final = data["position"][-1]
        delta = final - centers[targets[entry["task"]]]
        distance = np.linalg.norm(delta[:2])
        samples[entry["task"]].append(
            [distance, final[2], np.rad2deg(np.arctan2(delta[2], distance))]
        )
    result = {}
    for task, values in samples.items():
        distance, height, elevation = np.median(values, axis=0)
        result[task] = {
            "episodes": len(values),
            "median_horizontal_m": float(distance),
            "median_world_z_m": float(height),
            "median_elevation_deg": float(elevation),
        }
    return result


def flight_results(study: Path, dest: Path, model: str) -> dict:
    rows = []
    latency = []
    historic = read(FLIGHTS / "controller-all-codex/scores.json")
    archived = {r["episode"]: r for r in historic}
    for split, styles, seed, tasks in (
        (
            "development",
            ("settle", "calibrated"),
            43,
            {"approach_dog", "observe_above"},
        ),
        (
            "confirmation",
            SINGLE_FRAME_PROMPTS,
            79,
            {"approach_dog", "observe_above", "gate_pass", "find_dog"},
        ),
        ("history-0", ("gate-history",), 43, {"gate_pass"}),
        ("history-1", ("gate-history",), 79, {"gate_pass"}),
    ):
        for style in styles:
            folder = study / (split if style == "gate-history" else f"{split}-{style}")
            trials = read(folder / "progress.json")
            assert len(trials) == len(tasks) and {r["task"] for r in trials} == tasks
            for r in trials:
                reference = archived[r["episode"]]
                assert r["seed"] == seed and all(
                    r[k] == reference[k]
                    for k in ("seed", "start", "instruction", "pitch", "budget_s")
                )
                report = read(folder / r["episode"] / "report.json")
                assert (
                    report["codex_prompt"] == style
                    and report["model"] == model
                    and report["mode"] == "pause"
                )
                assert r["controller"]["success"] and not r["stationary"]["success"]
                s = r["codex"]
                # Check the actual CLI sessions as well as the requested model in the report.
                episode = folder / r["episode"]
                models = re.findall(
                    r"^model: (.+)$",
                    (episode / "requests/worker.log").read_text(),
                    re.MULTILINE,
                )
                decisions = read(episode / "decisions.json")
                assert len(models) == len(decisions) == s["requests"] and set(
                    models
                ) == {model}
                latency.extend(event["wall_latency_s"] for event in decisions)
                rows.append(
                    {
                        "split": split,
                        "style": style,
                        "task": r["task"],
                        "episode": r["episode"],
                        "seed": seed,
                        "success": s["success"],
                        "accepted": s["accepted"],
                        "requests": s["requests"],
                        "contact_or_clearance_stop": s["reason"]
                        == "contact or clearance violation",
                        "phases_completed": len(s["completed_phases"]),
                        "passages": len(s["passages"]),
                        "terminal_peak_speed_m_s": round(
                            s["terminal_max_speed_m_s"], 4
                        ),
                        "failures": " | ".join(s["failures"]),
                    }
                )
    write_csv(dest / "flights.csv", rows)
    return {
        "completed_flights": len(rows),
        "cli_model_verified_requests": len(latency),
        "median_request_latency_s": float(np.median(latency)),
        "p90_request_latency_s": float(np.percentile(latency, 90)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--model", default="gpt-6.2-sol")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    frames = replay_results(args.study, args.destination, args.model)
    timing = flight_results(args.study, args.destination, args.model)
    (args.destination / "summary.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "flight_timing": timing,
                "archived_400_model": "gpt-6.2-sol",
                "training_views": training_views(),
                "frame_endpoints": frames,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
