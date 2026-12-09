"""Score matched simulator starts and render single-backend and paired display clips."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from docs.vla.evidence.controller_robustness.map_videos import (
    Lane,
    encode_views,
    join_chapters,
)
from drone_vla.waypoint_policy import scene_map

BACKENDS = ("codex", "openvla")
DISPLAYS = ("GPT-6.2 Astra", "OpenVLA-Mini Ben 3ep")
RELEASE = Path("outputs/datasets/ben_continuous_256_scene")
CHECKPOINT = Path("outputs/models/drone-scene-ft-ben-3ep/checkpoints/step-002208.pt")
ARCHIVE = Path("outputs/waypoint_validation/codex-prompt-astra/confirmation-calibrated")
COHORTS = {"original": 4, "validation": 4, "composition": 1}


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def flight_row(model: str, folder: Path, trial: dict, cohort: str) -> dict:
    report = read(folder / "report.json")
    decisions = read(folder / "decisions.json")
    outcome = trial[model]
    assert trial["controller"]["success"] and not trial["stationary"]["success"]
    assert (
        report["mode"] == "pause"
        and report["disarmed"]
        and report["controller"] == "embedded"
    )
    if model == "codex":
        assert (
            report["model"] == "gpt-6.2-astra"
            and report["codex_prompt"] == "calibrated"
        )
    else:
        assert Path(report["checkpoint"]).parts[-3:] == CHECKPOINT.parts[-3:]
    trace = read(folder / "trace.json")
    t = np.array([x["t"] for x in trace])
    xyz = np.array([x["p"] for x in trace])
    distance = np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()
    return {
        "cohort": cohort,
        "task": trial["task"],
        "episode": trial["episode"],
        "seed": trial["seed"],
        "backend": model,
        "success": outcome["success"],
        "cleared": len(outcome["passages"]),
        "phase_ids": " | ".join(p["id"] for p in outcome["completed_phases"]),
        "contact_or_clearance": report["collision"],
        "sim_s": round(report["simulation_s"], 2),
        "path_m": round(float(distance), 3),
        "mean_path_speed_m_s": round(float(distance / (t[-1] - t[0])), 3),
        "tracking_rms_cm": round(100 * report["rms_tracking_m"], 2),
        "requests": report["requests"],
        "accepted": report["accepted"],
        "median_latency_s": round(
            float(np.median([d["wall_latency_s"] for d in decisions])), 3
        ),
        "failures": " | ".join(outcome["failures"]),
    }


def offline(root: Path, dest: Path) -> None:
    names = (*BACKENDS, "parent")
    dirs = [root / b / "offline" for b in names]
    results = [read(d / "offline.json") for d in dirs]
    assert (
        results[0]["model"] == "gpt-6.2-astra"
        and results[0]["codex_prompt"] == "calibrated"
    )
    assert Path(results[1]["checkpoint"]).parts[-3:] == CHECKPOINT.parts[-3:]
    assert Path(results[2]["checkpoint"]).name == "step-011926.pt"
    assert all(r["returned"] == r["attempted"] == 24 for r in results)
    rows = []
    for index, samples in enumerate(zip(*(r["samples"] for r in results), strict=True)):
        a = samples[0]
        for field in ("episode", "task", "tick", "instruction", "expected"):
            assert all(r[field] == a[field] for r in samples)
        files = [d / "requests" / f"{index:06}" for d in dirs]
        image = files[0].with_suffix(".png").read_bytes()
        request = read(files[0].with_suffix(".request.json"))
        assert all(f.with_suffix(".png").read_bytes() == image for f in files[1:])
        assert all(read(f.with_suffix(".request.json")) == request for f in files[1:])
        expected = np.array(a["expected"])
        for backend, exp in zip(names, samples, strict=True):
            for i, horizon in enumerate((0.5, 1.0, 1.5)):
                rows.append(
                    {
                        "episode": a["episode"],
                        "tick": a["tick"],
                        "backend": backend,
                        "horizon_s": horizon,
                        "position_error_cm": round(100 * exp["position_error_m"][i], 4),
                        "yaw_error_deg": round(
                            float(np.rad2deg(exp["yaw_error_rad"][i])), 4
                        ),
                        "hold_position_error_cm": round(
                            float(100 * np.linalg.norm(expected[i, :3])), 4
                        ),
                    }
                )
    write_csv(dest / "frame-errors.csv", rows)


def clauses(root: Path, dest: Path) -> None:
    folders = [root / b / "clauses" for b in BACKENDS]
    outputs = [read(d / "results.json") for d in folders]
    assert all(len(r) == 12 for r in outputs)
    rows = []
    for i, (a, b) in enumerate(zip(*outputs, strict=True)):
        for key in (
            "episode",
            "tick",
            "phase",
            "style",
            "instruction",
            "expert_endpoint",
        ):
            assert a[key] == b[key]
        # Each image is used twice per backend, with the full and active instructions.
        image = (folders[0] / "requests" / f"{i:06}.png").read_bytes()
        for folder in folders:
            assert (folder / "requests" / f"{i:06}.png").read_bytes() == image
            assert (folder / "requests" / f"{i - i % 2:06}.png").read_bytes() == image
        for backend, trial in zip(BACKENDS, (a, b), strict=True):
            rows.append(
                {
                    "backend": backend,
                    **{k: v for k, v in trial.items() if k != "expert_endpoint"},
                }
            )
    write_csv(dest / "clauses.csv", rows)


def pack_evidence(root: Path, output: Path, release: Path) -> None:
    """Archive the exact inputs, replies and trajectories needed for independent review."""
    experts: dict[str, Path] = {}
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for filename in ("scene_graph.json", "release.json"):
            archive.write(release / filename, "scene/" + filename)
        for backend in (*BACKENDS, "parent"):
            for cohort in (
                ("offline",)
                if backend == "parent"
                else (*COHORTS, "offline", "clauses")
            ):
                path = root / backend / cohort
                if cohort == "original" and backend == "codex" and not path.exists():
                    path = ARCHIVE
                if cohort in ("offline", "clauses"):
                    files = [
                        path
                        / ("offline.json" if cohort == "offline" else "results.json")
                    ]
                    requests = [path / "requests"]
                else:
                    files = [path / "protocol.json", path / "progress.json"]
                    trials = read(files[1])
                    episodes = [path / r["episode"] for r in trials]
                    experts.update({r["episode"]: Path(r["source"]) for r in trials})
                    files.extend(
                        e / n
                        for e in episodes
                        for n in ("report.json", "decisions.json", "trace.json")
                    )
                    requests = [e / "requests" for e in episodes]
                for folder in requests:
                    for pattern in ("*.png", "*.request.json", "*.reply.json"):
                        files.extend(sorted(folder.glob(pattern)))
                for file in files:
                    archive.write(file, Path(backend) / cohort / file.relative_to(path))
        for episode, source in experts.items():
            if (root / "expert").is_dir():
                source = root / "expert" / episode
            state = Path("physx/state/index.json")
            files = [Path("mission.json"), Path("geometry.json"), state]
            files.extend(Path("physx") / item["path"] for item in read(source / state))
            for file in files:
                archive.write(source / file, Path("expert") / episode / file)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--media", action="store_true")
    p.add_argument("--bundle", action="store_true")
    args = p.parse_args()
    dest = args.destination
    dest.mkdir(parents=True, exist_ok=True)
    release = args.root / "scene" if (args.root / "scene").is_dir() else RELEASE
    graph = scene_map(release)
    provenance = read(release / "release.json")["episodes"][0]["provenance"]
    metrics = []
    reels = defaultdict(list)
    for cohort, count in COHORTS.items():
        roots = [args.root / backend / cohort for backend in BACKENDS]
        if cohort == "original" and not roots[0].exists():
            roots[0] = ARCHIVE
        scores = [{r["episode"]: r for r in read(d / "progress.json")} for d in roots]
        assert len(scores[0]) == count and scores[0].keys() == scores[1].keys()
        for episode, trial in scores[0].items():
            other = scores[1][episode]
            for key in (
                "seed",
                "start",
                "instruction",
                "pitch",
                "budget_s",
                "task",
                "source",
            ):
                assert trial[key] == other[key]
            lanes = []
            for model, d, by_id in zip(BACKENDS, roots, scores, strict=True):
                folder = d / episode
                metrics.append(flight_row(model, folder, by_id[episode], cohort))
                if args.media:
                    lanes.append(Lane.read(model, folder, by_id[episode], provenance))
            if args.media:
                for name, view in (
                    ("astra", (0,)),
                    ("openvla", (1,)),
                    ("paired", (0, 1)),
                ):
                    directory = dest / "clips" / name
                    directory.mkdir(parents=True, exist_ok=True)
                    slug = trial["task"].removesuffix("_continuous")
                    clip = directory / f"{slug}.mp4"
                    frames = encode_views(
                        lanes, graph, trial, clip, DISPLAYS, view, speed=4
                    )
                    reels[name].append((clip, slug.replace("_", " "), frames))
    for name, entries in reels.items():
        join_chapters(entries, dest / f"{name}.mp4")
    write_csv(dest / "flights.csv", metrics)
    offline(args.root, dest)
    clauses(args.root, dest)
    if args.bundle:
        pack_evidence(args.root, dest / "flight-evidence.zip", release)


if __name__ == "__main__":
    main()
