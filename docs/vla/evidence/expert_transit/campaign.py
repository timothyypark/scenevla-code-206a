"""Freeze the 256-flight roster and qualify matched controllers on independent starts."""

import argparse
import copy
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import numpy as np
import yaml

from docs.vla.evidence.expert_pilot.collect import DEFAULT as PILOT
from drone_vla.collection_campaign import finish_batch, record_batch, run
from drone_vla.episode_catalog import read_json
from drone_vla.missions import ROOT
from drone_vla.synthetic_recording import digest
from drone_vla.trajectory import dump_json

DEFAULT = ROOT / "outputs/synthetic/ben_continuous_256_v1"
VOLUME = ROOT / "outputs/synthetic/semantic_visibility_20261115.usdz"
OPENINGS = [(1, "lower"), (1, "upper"), (2, "lower"), (2, "upper")]
SEEN = [
    (g, h, obj)
    for g, h in OPENINGS
    for obj in ("dog", "dino")
    if (g, h, obj) != (1, "upper", "dino")
]


def prepare(root: Path) -> None:
    design = read_json(PILOT / "design.json")
    assert digest(PILOT / "suite.yaml") == design["suite_sha256"]
    roster = []

    def add(
        family: str,
        gate: int,
        opening: str,
        target: str,
        split: str,
        count: int,
        pairs: int,
    ) -> None:
        for index in range(count - pairs):
            seed = 730000 + len(roster)
            for controller in (
                ("baseline", "continuous") if index < pairs else ("continuous",)
            ):
                roster.append(
                    {
                        "name": f"{family}_g{gate}_{opening}_{target}_{split}_{index:02}_{controller}",
                        "family": family,
                        "gate": gate,
                        "opening": opening,
                        "target": target,
                        "split": split,
                        "seed": seed,
                        "controller": controller,
                        "paired": index < pairs,
                    }
                )

    for g, h, target in SEEN:
        add("transit", g, h, target, "train", 20, 2)
        add("transit", g, h, target, "val", 4, 0)
    for index, (g, h) in enumerate(OPENINGS):
        add("single", g, h, "gate", "train", 7, int(index < 2))
        add("single", g, h, "gate", "val", 1, 0)
        add("recovery", g, h, "dog", "train", 6, 0)
        add("recovery", g, h, "dog", "val", 2, 0)
    add("composition", 1, "upper", "dino", "test", 24, 0)
    assert Counter(r["split"] for r in roster) == {"train": 192, "val": 40, "test": 24}
    paired = [r for r in roster if r["paired"]]
    assert len(paired) == 32
    rng = np.random.default_rng(20261207)
    remaining = {
        s: [r for r in roster if r["split"] == s and not r["paired"]]
        for s in ("train", "val", "test")
    }
    for rows in remaining.values():
        rng.shuffle(rows)
    batches = []
    for split, rows in (
        ("train", paired + remaining["train"][:24]),
        ("val", remaining["val"][:8]),
        ("train", remaining["train"][24:]),
        ("val", remaining["val"][8:]),
        ("test", remaining["test"]),
    ):
        for i in range(0, len(rows), 8):
            group = len(batches)
            fold = {"train": 0, "val": 3, "test": 7}[split]
            batch = f"batch_{group * 10 + fold:03}"
            batches.append(batch)
            for row in rows[i : i + 8]:
                row["batch"] = batch
                row["wave"] = 1 if group < 8 else 2
    assert len(batches) == 32
    root.mkdir(parents=True, exist_ok=False)
    freeze_inputs(root)
    dump_json(
        root / "design.json",
        {
            "inputs_sha256": digest(root / "inputs.json"),
            "pilot_design_sha256": digest(PILOT / "design.json"),
            "pilot_suite_sha256": design["suite_sha256"],
            "cases": roster,
            "batches": batches,
        },
    )


def recovery_errors() -> np.ndarray:
    """Measure horizontal and yaw discrepancies from recorded gate rollouts."""
    flights = read_json(
        ROOT / "docs/vla/evidence/controller_robustness/all-flights.json"
    )
    samples = []
    for flight in flights:
        if not flight["task"].startswith("gate"):
            continue
        source = ROOT / flight["source"]
        event = read_json(source / "mission.json")["expected_passages"][0]
        gate = next(
            a
            for a in read_json(source / "geometry.json")["apertures"]
            if (a["gate"], a["opening"]) == (event["gate"], event["opening"])
        )
        axes = np.array(gate["rotation"])
        trace = (
            ROOT
            / "outputs/waypoint_validation/controller-all-live"
            / flight["episode"]
            / "trace.json"
        )
        for row in read_json(trace)[::20]:
            w, x, y, z = row["q"]
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            local = (np.asarray(row["p"]) - gate["center"]) @ axes
            if not -1.8 < local[1] < -0.40:
                continue
            delta = axes[:, 0] * local[0] + axes[:, 2] * local[2]
            angle = (yaw - np.arctan2(axes[1, 1], axes[0, 1]) + np.pi) % (
                2 * np.pi
            ) - np.pi
            if np.linalg.norm(delta[:2]) > 0.04 or abs(angle) > np.deg2rad(8):
                samples.append([*delta, np.rad2deg(angle)])
    assert samples
    return np.asarray(samples)


def freeze_inputs(root: Path) -> None:
    """Keep all fitted inputs needed to regenerate, including the map-relative error samples."""
    suite = yaml.safe_load((PILOT / "suite.yaml").read_text())
    for key in ("scene", "hardware", "gate_layout"):
        suite[key] = str(Path(suite[key]).relative_to(ROOT))
    dump_json(
        root / "inputs.json",
        {"suite": suite, "recovery_errors": recovery_errors().tolist()},
    )


def qualify(root: Path, wave: int, workers: int) -> None:
    design = read_json(root / "design.json")
    assert digest(root / "inputs.json") == design["inputs_sha256"]
    inputs = read_json(root / "inputs.json")
    base = inputs["suite"]
    for key in ("scene", "hardware", "gate_layout"):
        base[key] = str(ROOT / base[key])
    templates = {m["id"]: m for m in base.pop("missions")}
    errors = np.array(inputs["recovery_errors"])
    groups = defaultdict(list)
    selected = [r for r in design["cases"] if r["wave"] == wave]
    for row in selected:
        groups[row["seed"]].append(row)

    def qualify_start(pair: list[dict]) -> None:
        first = pair[0]
        source_target = "dog" if first["target"] == "gate" else first["target"]
        template = templates[
            f"g{first['gate']}_{first['opening']}_{source_target}_s{2 if first['split'] == 'val' else 0}_baseline"
        ]
        slot = root / "starts" / str(first["seed"])
        slot.mkdir(exist_ok=True, parents=True)
        if (slot / "accepted.json").is_file():
            return
        for attempt in range(32):
            rng = np.random.default_rng([first["seed"], attempt])
            position = np.asarray(template["start"]["position_m"]) + rng.uniform(
                [-0.17, -0.17, -0.09], [0.17, 0.17, 0.09]
            )
            yaw = template["start"]["yaw_deg"] + rng.uniform(-25, 25)
            err = []
            if first["family"] == "recovery":
                err = errors[rng.integers(len(errors))].tolist()
                position += np.clip(err[:3], [-0.2, -0.2, -0.1], [0.2, 0.2, 0.1])
                yaw += np.clip(err[3], -35, 35)
            accepted = []
            for row in pair:
                mission = copy.deepcopy(template)
                mission.update(
                    id=row["name"],
                    start={"position_m": position.tolist(), "yaw_deg": float(yaw)},
                )
                if row["family"] == "single":
                    mission["steps"] = mission["steps"][:1]
                if row["controller"] == "continuous":
                    mission["continuous_transit"] = True
                    mission["reference"].update(
                        speed_m_s=float(rng.uniform(0.38, 0.44)),
                        yaw_rate_deg_s=float(rng.uniform(36, 51)),
                        # Tight return turns occasionally saturate the rate servo.
                        # Keep the transit speed and qualify a more gradual turn.
                        yaw_acceleration_deg_s2=18
                        if attempt >= (10 if wave == 1 else 2)
                        else 55,
                        acceleration_m_s2=0.43,
                        jerk_m_s3=1.5,
                    )
                    mission["limits"] = {
                        **base["limits"],
                        "gate_speed_m_s": 0.50,
                        "body_rate_deg_s": 65,
                    }
                folder = slot / f"try_{attempt:02}" / row["controller"]
                folder.mkdir(parents=True, exist_ok=True)
                suite = folder / "suite.yaml"
                definition = {**base, "missions": [mission]}
                if suite.is_file():
                    assert yaml.safe_load(suite.read_text()) == definition, suite
                else:
                    suite.write_text(yaml.safe_dump(definition, sort_keys=False))
                raw = folder / "cpu"
                if not (raw / "batch_manifest.json").is_file():
                    if raw.exists():
                        raw.rename(folder / f"interrupted-cpu-{uuid4().hex}")
                    run_cmd = [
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
                        str(first["seed"]),
                    ]
                    try:
                        run(run_cmd, folder / "cpu.log")
                    except AssertionError:
                        if not (raw / "batch_manifest.json").is_file():
                            raise
                if not read_json(raw / "batch_manifest.json")["episodes"]:
                    break
                accepted.append(str(raw.relative_to(root)))
            if len(accepted) == len(pair):
                dump_json(
                    slot / "accepted.json",
                    {
                        "names": [r["name"] for r in pair],
                        "sources": accepted,
                        "attempt": attempt,
                        "rollout_error": err,
                        "position": position.tolist(),
                        "yaw_deg": float(yaw),
                    },
                )
                return
        raise RuntimeError(f"Exhausted qualification attempts for {first['name']}")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(qualify_start, groups.values()))
    for batch in sorted({r["batch"] for r in selected}):
        group = root / batch
        if (group / "collection_complete.json").is_file():
            assert read_json(group / "collection_complete.json")["qualified"] == 8
            continue
        group.mkdir(exist_ok=True)
        entries, missions = [], []
        for row in (r for r in selected if r["batch"] == batch):
            record = read_json(root / "starts" / str(row["seed"]) / "accepted.json")
            source = root / record["sources"][record["names"].index(row["name"])]
            info = read_json(source / "batch_manifest.json")
            item = info["episodes"][0].copy()
            missions.extend(yaml.safe_load(Path(info["suite"]).read_text())["missions"])
            original = source / item["folder"]
            item["folder"] = f"episode_{len(entries):06}"
            dest = group / item["folder"]
            if not dest.exists():
                dest.symlink_to(original, target_is_directory=True)
            assert dest.resolve() == original
            entries.append(item)
        suite = group / "suite.yaml"
        suite.write_text(
            yaml.safe_dump({**base, "missions": missions}, sort_keys=False)
        )
        dump_json(
            group / "batch_manifest.json",
            {
                **info,
                "suite": str(suite),
                "suite_sha256": digest(suite),
                "episodes": entries,
                "failures": [],
                "requested": len(entries),
            },
        )
        assert len(entries) == 8


def collect(root: Path, wave: int) -> None:
    rows = read_json(root / "design.json")["cases"]
    with ThreadPoolExecutor(1) as audit:
        pending = None
        for batch in sorted({r["batch"] for r in rows if r["wave"] == wave}):
            group = root / batch
            if (group / "collection_complete.json").exists():
                continue
            record_batch(group, VOLUME, os.environ.get("PILOT_GPU", "0"))
            if pending is not None:
                pending.result()
            pending = audit.submit(finish_batch, group, VOLUME)
        if pending is not None:
            pending.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "qualify", "collect"])
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--wave", type=int, choices=[1, 2], default=1)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == "prepare":
        prepare(root)
    elif args.stage == "qualify":
        qualify(root, args.wave, args.workers)
    else:
        collect(root, args.wave)
