"""Recheck all retained motor-driven trial traces, including rejected experiments."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from drone_vla.episode_catalog import read_json
from drone_vla.flight_validation import validate_trace
from drone_vla.missions import ROOT, Mission
from drone_vla.synthetic_recording import digest
from drone_vla.trajectory import dump_json


def audit(root: Path, output: Path, batch_prefix: str = "") -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    base = Mission.read(
        ROOT / "configs/vla/missions/curriculum_faces.yaml", "gate_pass"
    )
    sources: list[tuple[Path, Path, dict[str, Any]]] = []
    missing = []
    for report in sorted(root.glob("dynamic_*/episode_*/cpu_*.json")):
        for entry in read_json(report):
            if "trace" not in entry:
                missing.append(
                    {
                        "report": str(report),
                        "trial": entry.get("trial"),
                        "status": "no_retained_stress_trace",
                    }
                )
                continue
            path = report.parent / entry["trace"]
            sources.append((path, report.parent / "mission.json", entry))
    for prefix in ("mpcc_probe*", "acados_*"):
        for report in sorted(root.glob(f"{prefix}/*/report.json")):
            entry = read_json(report)
            if (report.parent / "physics.npz").exists():
                sources.append(
                    (
                        report.parent / "physics.npz",
                        report.parent / "mission.json",
                        entry,
                    )
                )
            else:
                missing.append(
                    {
                        "report": str(report),
                        "status": "build_or_execution_did_not_complete",
                        "error": entry.get("error", "No trace"),
                    }
                )
    for path in sorted(root.glob("dynamic_*/episode_*/physx/physics.npz")):
        sources.append(
            (
                path,
                path.parents[1] / "mission.json",
                read_json(path.parent / "validation.json"),
            )
        )
    sources = [
        source
        for source in sources
        if source[0].relative_to(root).parts[0].startswith(batch_prefix)
    ]
    missing = [
        row
        for row in missing
        if Path(row["report"]).relative_to(root).parts[0].startswith(batch_prefix)
    ]
    records: dict[str, dict[str, Any]] = {}
    for path, metadata, saved in sources:
        fingerprint = digest(path)
        assert fingerprint == saved.get("trace_sha256", fingerprint), (
            f"Trace changed: {path}"
        )
        if fingerprint in records:
            records[fingerprint]["aliases"].append(str(path))
            continue
        meta = read_json(metadata)
        assert (
            meta["mission"]["scene"] == base.data["scene"]
            and meta["mission"]["gate_layout"] == base.data["gate_layout"]
        )
        mission = Mission(meta["mission"], base.scene, base.geometry, base.hardware)
        with np.load(path, allow_pickle=False) as data:
            trace = {key: data[key] for key in data.files}
        checked = validate_trace(mission, meta, trace)
        faults = saved.get("faults", [])
        deadlines = saved.get("deadline_failures", [])
        phases = []
        for index, phase in enumerate(meta["phases"]):
            ticks = np.flatnonzero(trace["step_index"] == index)
            if len(ticks):
                phases.append(
                    {
                        "id": phase["id"],
                        "kind": phase["kind"],
                        "target": phase["target"].get("name", ""),
                        "start_s": float(trace["t_sim"][ticks[0]]),
                        "end_s": float(trace["t_sim"][ticks[-1]]),
                        "start_position_m": trace["position"][ticks[0]].tolist(),
                        "end_position_m": trace["position"][ticks[-1]].tolist(),
                    }
                )
        record = {
            "trace_sha256": fingerprint,
            "aliases": [str(path)],
            "mission": meta["mission"]["id"],
            "trial": saved.get("trial", {"name": "physx_nominal"}),
            "validation": checked,
            "controller_faults": faults,
            "deadline_failures": deadlines,
            "passed": checked["passed"] and not faults and not deadlines,
            "intended_steps": meta["mission"]["steps"],
            "executed_phases": phases,
            "executed_events": checked.get("events", []),
            "language": {
                "instruction": "",
                "outcome_description": "",
                "review_status": "unreviewed",
            },
            "scope": "Actual retained rigid-body trace; CPU traces have no camera recording; rendered attention is separate",
        }
        records[fingerprint] = record
        print("TRIAL_AUDIT", len(records), path, record["passed"], flush=True)
    (output / "trials.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records.values())
    )
    summary = {
        "unique_traces": len(records),
        "batch_prefix": batch_prefix,
        "source_trace_entries": len(sources),
        "passed_dynamics_and_task_checks": sum(r["passed"] for r in records.values()),
        "rejected_traces": sum(not r["passed"] for r in records.values()),
        "missing_evidence": missing,
        "missing_evidence_count": len(missing),
        "scope": "All retained dynamic, MPCC and acados trial traces found at audit time; identical traces audited once with every alias retained",
        "trials_sha256": digest(output / "trials.jsonl"),
    }
    dump_json(output / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/synthetic")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-prefix", default="")
    args = parser.parse_args()
    result = audit(args.root, args.output, args.batch_prefix)
    print({k: v for k, v in result.items() if k != "missing_evidence"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
