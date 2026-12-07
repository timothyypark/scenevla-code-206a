"""Freeze, simulate and collect the paired gate-to-landmark pilot."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from drone_vla.collection_campaign import collect_batch, run
from drone_vla.episode_catalog import read_json
from drone_vla.missions import ROOT
from drone_vla.synthetic_recording import digest
from drone_vla.trajectory import dump_json

BASE = ROOT / "configs/vla/missions/collection_1000.yaml"
RELEASE = ROOT / "outputs/datasets/controller_scene_waypoints_1000_v1"
DEFAULT = ROOT / "outputs/synthetic/ben_gate_landmark_48_v2"
GATE_EPISODES = {(1, "lower"): 6, (1, "upper"): 9, (2, "upper"): 12, (2, "lower"): 15}


def prepare(root: Path, batch: Path) -> None:
    base = yaml.safe_load(BASE.read_text())
    old = read_json(RELEASE / "release.json")
    catalog = {row["task"]: row for row in old["episodes"] if row["split"] == "train"}
    holdout_steps = [("gate", 1, "upper"), ("observe", "christmas_dino")]
    for row in catalog.values():
        path = (
            ROOT
            / "outputs/synthetic"
            / old["source_campaign"]
            / row["source"]
            / "mission.json"
        )
        steps = read_json(path)["mission"]["steps"]
        signature = [
            (s["type"], s["gate"], s["opening"])
            if s["type"] == "gate"
            else ("observe", s.get("target"))
            for s in steps
        ]
        assert signature != holdout_steps
    for key in ("scene", "gate_layout", "hardware"):
        base[key] = str((BASE.parent / base[key]).resolve())
    base["missions"] = []
    expert = {
        r["episode_number"]: r
        for r in map(json.loads, (batch / "episodes.jsonl").read_text().splitlines())
    }
    graph = read_json(RELEASE / "scene_graph.json")
    for demo in sorted(batch.glob("episode_*")):
        pilot = read_json(demo / "manifest.json")
        source = old["episodes"][0]["provenance"]
        assert pilot["scene_config_sha256"] == source["scene_sha256"]
        assert pilot["composite_sha256"] == source["composite_sha256"]
        for gate_info in pilot["gate_layout"]["instances"]:
            normal = np.asarray(gate_info["world_from_gate"])[:2, 1]
            openings = [
                p for p in graph["portals"] if p["object_id"] == gate_info["id"]
            ]
            for opening in openings:
                upper = opening["id"].endswith("upper_opening")
                np.testing.assert_allclose(
                    opening["center"],
                    gate_info["passages"][int(upper)]["center_world_m"],
                )
                np.testing.assert_allclose(
                    normal, [np.cos(opening["yaw"]), np.sin(opening["yaw"])]
                )
    cases = []
    for (gate, opening), first in GATE_EPISODES.items():
        for target in ("dog", "dino"):
            test = (gate, opening, target) == (1, "upper", "dino")
            for start in range(3):
                fold = 7 if test else (0, 1, 3)[start]
                split = {0: "train", 1: "train", 3: "val", 7: "test"}[fold]
                rng = np.random.default_rng(
                    20261207 + 100 * test + 10 * (split == "val") + start
                )
                position = [
                    *rng.uniform(-0.09, 0.09, 2).tolist(),
                    float(rng.uniform(0.77, 0.84)),
                ]
                yaw = float(rng.uniform(-12, 12))
                gate_step = {
                    "id": "pass",
                    "type": "gate",
                    "gate": gate,
                    "opening": opening,
                    "direction": "forward",
                }
                speed, turn, provenance = 0.235, 12.0, {}
                if not test:
                    ix = first + int(split == "val")
                    row = expert[ix]
                    folder = batch / Path(row["episode"]).name
                    assert digest(folder / "telemetry.npz") == row["telemetry_sha256"]
                    manifest = read_json(folder / "manifest.json")
                    g = manifest["gate_layout"]["instances"][gate - 1]
                    center = np.array(
                        g["passages"][int(opening == "upper")]["center_world_m"]
                    )
                    axes = np.array(g["world_from_gate"])[:3, :3]
                    with np.load(folder / "telemetry.npz") as data:
                        local = (data["position"] - center) @ axes
                        indices = np.flatnonzero(
                            (local[:-1, 1] < 0) & (local[1:, 1] >= 0)
                        )
                        (i,) = [
                            j for j in indices if np.max(abs(local[j, [0, 2]])) < 0.5394
                        ]
                        v = data["velocity"][i] @ axes
                        gate_step["offset_xz_m"] = (
                            np.clip(local[i, [0, 2]], -0.20, 0.20) * 0.30
                        ).tolist()
                        gate_step["slope_xz"] = np.clip(
                            0.25 * v[[0, 2]] / v[1], -0.10, 0.10
                        ).tolist()
                        speed = float(np.clip(np.linalg.norm(v), 0.225, 0.245))
                        # Use the pilot's sustained turn rate before passage, with the
                        # original controller's yaw authority and timing limits.
                        w, x, y, z = data["orientation_wxyz"][:i].T
                        heading = np.unwrap(
                            np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                        )
                        yaw_rc = abs(data["rc"][: i - 1, 3] - 1500) > 25
                        rate = np.rad2deg(abs(np.diff(heading)) / 0.0025)
                        turn = (
                            float(np.clip(np.median(rate[yaw_rc]), 10, 15))
                            if yaw_rc.any()
                            else 10.0
                        )
                    provenance = {
                        "gate_expert": ix,
                        "telemetry_sha256": row["telemetry_sha256"],
                    }
                landmark = "christmas_" + target
                center_xy = np.array(
                    next(
                        o["position"][:2]
                        for o in graph["objects"]
                        if o["id"] == landmark
                    )
                )
                viewpoint_xy = np.zeros(2)
                if not test:
                    object_episode = (3 if target == "dog" else 0) + int(split == "val")
                    row = expert[object_episode]
                    telemetry = batch / Path(row["episode"]).name / "telemetry.npz"
                    assert digest(telemetry) == row["telemetry_sha256"]
                    with np.load(telemetry) as data:
                        viewpoint_xy = data["position"][-400:, :2].mean(axis=0)
                    provenance.update(
                        object_expert=object_episode,
                        object_sha256=row["telemetry_sha256"],
                    )
                delta = viewpoint_xy - center_xy
                bearing = float(np.rad2deg(np.arctan2(delta[1], delta[0])))
                for pace, factor in (("baseline", 1.0), ("faster", 1.15)):
                    name = f"g{gate}_{opening}_{target}_s{start}_{pace}"
                    ref = {
                        **base["reference"],
                        "speed_m_s": speed * factor,
                        "yaw_rate_deg_s": turn,
                    }
                    base["missions"].append(
                        {
                            "id": name,
                            "level": 3,
                            "reference": ref,
                            "start": {"position_m": position, "yaw_deg": yaw},
                            "variation": {
                                "start_xy_m": 0,
                                "view_jitter_deg": 0,
                                "speed_scale": [1, 1],
                            },
                            "steps": [
                                gate_step,
                                {
                                    "id": "view",
                                    "type": "observe",
                                    "target": landmark,
                                    "bearing_deg": bearing,
                                    "distance_m": 1.1 if target == "dog" else 1.0,
                                },
                            ],
                        }
                    )
                    cases.append(
                        {
                            "name": name,
                            "gate": gate,
                            "opening": opening,
                            "target": target,
                            "pace": pace,
                            "start": start,
                            "batch": fold,
                            "split": split,
                            **provenance,
                        }
                    )
    assert len(cases) == 48
    root.mkdir(parents=True, exist_ok=False)
    (root / "suite.yaml").write_text(yaml.safe_dump(base, sort_keys=False))
    dump_json(
        root / "design.json",
        {
            "cases": cases,
            "source_release_sha256": digest(RELEASE / "release.json"),
            "suite_sha256": digest(root / "suite.yaml"),
            "pilot_batch_sha256": digest(batch / "dataset_manifest.json"),
            "held_back_expert_episodes": list(range(2, 24, 3)),
        },
    )


def generate(root: Path, workers: int) -> None:
    design = read_json(root / "design.json")
    assert digest(root / "suite.yaml") == design["suite_sha256"]
    parts = root / "attempts"
    parts.mkdir(exist_ok=True)

    def simulate(case: dict) -> None:
        path = parts / case["name"]
        if not (path / "batch_manifest.json").exists():
            cmd = [
                "scripts/run_vla_cpu.sh",
                "-m",
                "drone_vla.flight_collection",
                "generate",
                "--suite",
                str(root / "suite.yaml"),
                "--output",
                str(path),
                "--count",
                "1",
                "--missions",
                case["name"],
                "--seed",
                "20261207",
                "--attempts",
                "1",
            ]
            try:
                run(cmd, path.with_suffix(".log"))
            except AssertionError:
                if not (path / "batch_manifest.json").is_file():
                    raise
        print(
            case["name"],
            len(read_json(path / "batch_manifest.json")["episodes"]),
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(simulate, design["cases"]))
    for fold in sorted({c["batch"] for c in design["cases"]}):
        group = root / f"batch_{fold:03d}"
        group.mkdir(exist_ok=True)
        episodes = []
        for case in (c for c in design["cases"] if c["batch"] == fold):
            path = parts / case["name"]
            report = read_json(path / "batch_manifest.json")
            if report["episodes"]:
                item = report["episodes"][0].copy()
                name = f"episode_{len(episodes):06d}"
                if not (group / name).exists():
                    (group / name).symlink_to(
                        path / item["folder"], target_is_directory=True
                    )
                item["folder"] = name
                episodes.append(item)
        dump_json(
            group / "batch_manifest.json",
            {
                **report,
                "episodes": episodes,
                "requested": len(episodes),
                "failures": [],
            },
        )
    print("See all candidate and rejection records under", parts, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "generate", "collect"])
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--expert", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    root = args.root.resolve()
    if args.stage == "prepare":
        assert args.expert is not None
        prepare(root, args.expert)
    elif args.stage == "generate":
        generate(root, args.workers)
    else:
        for group in sorted(root.glob("batch_*")):
            if (
                read_json(group / "batch_manifest.json")["episodes"]
                and not (group / "collection_complete.json").exists()
            ):
                collect_batch(
                    group,
                    ROOT / "outputs/synthetic/semantic_visibility_20261115.usdz",
                    os.environ.get("PILOT_GPU", "0"),
                )


if __name__ == "__main__":
    main()
