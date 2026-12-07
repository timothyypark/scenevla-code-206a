"""Qualify alternate gate crossings against the expert example that supplied each template."""

import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import numpy as np
import yaml

from docs.vla.evidence.ben_flights.analyze import crossings
from docs.vla.evidence.expert_pilot.collect import GATE_EPISODES
from drone_vla.collection_campaign import run
from drone_vla.episode_catalog import read_json
from drone_vla.missions import ROOT
from drone_vla.trajectory import dump_json


def cpu_candidate(folder: Path, definition: dict, seed: int) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    suite = folder / "suite.yaml"
    if suite.is_file():
        assert yaml.safe_load(suite.read_text()) == definition, suite
    else:
        suite.write_text(yaml.safe_dump(definition, sort_keys=False))
    raw = folder / "cpu"
    manifest = raw / "batch_manifest.json"
    if not manifest.is_file():
        if raw.exists():
            raw.rename(folder / f"interrupted-cpu-{uuid4().hex}")
        command = [
            "scripts/run_vla_cpu.sh",
            "-m",
            "drone_vla.flight_collection",
            "generate",
            "--suite",
            str(suite),
            "--output",
            str(raw),
            "--count",
            "1",
            "--attempts",
            "1",
            "--seed",
            str(seed),
        ]
        try:
            run(command, folder / "cpu.log")
        except AssertionError:
            if not manifest.is_file():
                raise
    return raw


def alternate_starts(rows: list[dict]) -> set[int]:
    groups = defaultdict(list)
    for r in rows:
        # Keep the 64-flight paired experiment and the unseen composition fixed.
        if r["wave"] == 2 and r["split"] != "test":
            groups[
                r["family"], r["gate"], r["opening"], r["target"], r["split"]
            ].append(r["seed"])
    return {seed for group in groups.values() for seed in sorted(group)[::2]}


@lru_cache
def template_crossings() -> dict[int, dict]:
    path = ROOT / "docs/vla/evidence/ben_flights/passages.csv"
    with path.open() as stream:
        return {
            int(r["episode"]): r
            for r in csv.DictReader(stream)
            if 6 <= int(r["episode"]) <= 17
        }


def achieved(source: Path) -> dict:
    folder = source / "episode_000000"
    layout = read_json(folder / "geometry.json")["gate_report"]
    with np.load(folder / "executed.npz") as d:
        (hit,) = crossings(layout, d["position"], d["velocity_world"], d["t_sim"])
    return {
        k: float(hit[k])
        for k in ("incidence_deg", "lateral_m", "vertical_m", "time_s", "speed_m_s")
    }


def qualify_aperture(root: Path, row: dict) -> None:
    slot = root / "starts" / str(row["seed"])
    marker = slot / "aperture.json"
    if marker.is_file():
        return
    (rel,) = read_json(slot / "accepted.json")["sources"]
    source = root / rel
    definition = yaml.safe_load((source.parent / "suite.yaml").read_text())
    step = definition["missions"][0]["steps"][0]
    step["offset_xz_m"] = np.clip(
        1.5 * np.array(step["offset_xz_m"]), -0.10, 0.10
    ).tolist()
    step["slope_xz"] = (2 * np.array(step["slope_xz"])).tolist()
    candidate = cpu_candidate(slot / "aperture", definition, row["seed"])
    source_episode = GATE_EPISODES[row["gate"], row["opening"]] + int(
        row["split"] == "val"
    )
    target = template_crossings()[source_episode]
    comparison = {
        "source": rel,
        "original": rel,
        "template_episode": source_episode,
        "proposed": str(candidate.relative_to(root)),
        "accepted": False,
    }
    if read_json(candidate / "batch_manifest.json")["episodes"]:
        a, b = achieved(source), achieved(candidate)

        def offset_error(hit: dict) -> float:
            return float(
                np.hypot(
                    hit["lateral_m"] - float(target["lateral_m"]),
                    hit["vertical_m"] - float(target["vertical_m"]),
                )
            )

        angle = float(target["incidence_deg"])
        closer = abs(b["incidence_deg"] - angle) < abs(
            a["incidence_deg"] - angle
        ) and offset_error(b) < offset_error(a)
        accepted = (
            closer
            and b["time_s"] <= 1.05 * a["time_s"]
            and b["speed_m_s"] >= 0.95 * a["speed_m_s"]
        )
        comparison.update(
            original_hit=a, proposed_hit=b, target=target, accepted=accepted
        )
        if accepted:
            comparison["source"] = comparison["proposed"]
    dump_json(marker, comparison)
