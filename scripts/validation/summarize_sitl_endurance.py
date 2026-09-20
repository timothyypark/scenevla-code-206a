# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Retain every long SITL attempt, with configuration-specific qualification."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pending", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    paths = sorted(
        {
            *args.root.glob("*endurance*/report.json"),
            *args.root.glob("*sitl_comparison_*/endurance/report.json"),
        }
    )
    rows: list[dict] = []
    excluded = []
    for path in paths:
        report = json.loads(path.read_text())
        requested = report.get("acceptance", {}).get("requested_duration_s", 0)
        if requested < 1800:
            excluded.append(str(path))
            continue
        metrics, transport = report["metrics"], report["transport"]
        qualified = report["qualified"]
        if qualified:
            assert report["completed"] and not report["failure"]
            assert not report["changed_inputs"]
            assert not any(report["worker_errors"].values())
            assert metrics["simulated_s"] >= requested
            assert transport["timeouts"] == 0
            assert transport["maximum_exchange_gap_s"] <= 0.05
            assert transport["maximum_roundtrip_s"] <= 0.05
            assert transport["maximum_output_age_s"] <= 0.05
            for actual, limit in [
                ("max_position_error_m", "maximum_position_error_m"),
                ("max_tilt_deg", "maximum_tilt_deg"),
                ("settled_position_rmse_m", "settled_position_rmse_m"),
            ]:
                assert metrics[actual] <= report["acceptance"][limit]
        rows.append(
            {
                "name": str(path.parent.relative_to(args.root)),
                "report": str(path.resolve()),
                "report_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "qualified": qualified,
                "requested_s": requested,
                "simulated_s": metrics["simulated_s"],
                "wall_s": metrics["wall_s"],
                "metrics": metrics,
                "failure": report["failure"],
                "worker_errors": report.get("worker_errors", {}),
                "changed_inputs": report["changed_inputs"],
                "response": report["response"],
                "cpu_affinity": report["cpu_affinity"],
                "transport": {
                    k: v
                    for k, v in transport.items()
                    if not isinstance(v, (list, dict))
                },
            }
        )
    assert rows
    for path in args.pending:
        assert path.is_dir() and not (path / "report.json").exists(), path
    report = {
        "summarized_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "runs": rows,
        "qualified": sum(row["qualified"] for row in rows),
        "finished_attempts": len(rows),
        "pending": [str(path.resolve()) for path in args.pending],
        "excluded_audits_and_short_runs": excluded,
        "limits": [
            "All discovered endurance reports requesting at least 1800 simulated seconds are retained, including timed-clock predecessors and failed configurations.",
            "Different models, clocks, buffers, CPU layouts and sequential host loads are not repeated independent reliability trials of one system. Do not pool them into a reliability probability.",
            "Qualification applies only to each report's frozen inputs and observed workload. Pending attempts are not passes.",
            "This summary checks recorded acceptance metrics; full archive audits are separate. An ideal-state stability controller does not qualify a learned policy or physical flight.",
        ],
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    fig, axis = plt.subplots(figsize=(12, 0.46 * len(rows) + 2.2), layout="constrained")
    for index, row in enumerate(rows):
        achieved, requested = row["simulated_s"] / 60, row["requested_s"] / 60
        axis.barh(index, achieved, color="#238466" if row["qualified"] else "#be554a")
        axis.plot(requested, index, "|", color="#222222", markersize=16)
        axis.text(
            achieved + 0.4,
            index,
            f"{row['simulated_s']:.2f} s" + ("  PASS" if row["qualified"] else ""),
            va="center",
            fontsize=8,
        )
    axis.set_yticks(range(len(rows)), [row["name"] for row in rows], fontsize=8)
    axis.invert_yaxis()
    axis.set_xlim(0, max(row["requested_s"] for row in rows) / 60 + 4)
    axis.set_xlabel("Achieved simulation minutes; black marker = requested duration")
    axis.grid(axis="x", alpha=0.2)
    axis.set_title("SITL endurance: every completed long-run attempt")
    fig.supxlabel(
        f"{report['qualified']} qualified configurations / {len(rows)} finished attempts; "
        f"{len(args.pending)} pending. Different configurations and host loads; no pooled reliability claim.",
        fontsize=9,
    )
    fig.savefig(args.output / "endurance.svg")
    fig.savefig(args.output / "endurance.png", dpi=160)
    plt.close(fig)
    print(
        json.dumps(
            {k: report[k] for k in ["qualified", "finished_attempts", "pending"]}
        )
    )


if __name__ == "__main__":
    main()
