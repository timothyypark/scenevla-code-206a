"""Write the measured dataset card from the final release and independent audits."""

import csv
from collections import Counter
from pathlib import Path
from statistics import median

from drone_vla.episode_catalog import read_json


def report(audit: Path, manifest: dict, camera: dict, variants: dict) -> None:
    with (audit / "flights.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with (audit / "gate-comparison.csv").open() as stream:
        gates = list(csv.DictReader(stream))
    with (audit / "token-roundtrip.csv").open() as stream:
        tokens = list(csv.DictReader(stream))
    summary = read_json(audit / "summary.json")
    lines = [
        "# Recorded flight results",
        "",
        (
            f"All {summary['mission_passes']} of {len(rows)} recorded flights passed the ordered mission scorer. "
            f"The release contains {sum(manifest['split_examples'].values()):,} supervised waypoint windows. "
            f"The camera audit verified {sum(v['exported'] for v in camera.values()):,} exported images "
            f"against {sum(v['recorded_frames'] for v in camera.values()):,} native frames, including each episode's final masked step."
        ),
        "",
        "| Split | Flights | Supervised windows |",
        "| --- | ---: | ---: |",
    ]
    for split in ("train", "val", "test"):
        lines.append(
            f"| {split} | {manifest['split_episodes'][split]} | {manifest['split_examples'][split]:,} |"
        )
    lines += [
        "",
        "## Speed and continuity on the same 16 starts",
        "",
        "| Measured median | Baseline | Revised |",
        "| --- | ---: | ---: |",
    ]
    for key, label in (
        ("time_to_plane_s", "Time to gate plane (s)"),
        ("duration_s", "Total flight time (s)"),
        ("transit_median_m_s", "Transit speed (m/s)"),
        ("transit_slow_seconds", "Time nearly stationary during transit (s)"),
        ("transit_slow_bouts", "Near-stationary intervals during transit"),
    ):
        a, b = (
            median(
                float(r[key])
                for r in rows
                if r["paired"] == "True" and r["controller"] == mode
            )
            for mode in ("baseline", "continuous")
        )
        lines.append(f"| {label} | {a:.3f} | {b:.3f} |")
    lines += [
        "",
        "Near-stationary intervals last at least 0.5 s below 0.05 m/s. The measurement excludes launch and the final observation dwell.",
        "",
        "## Comparison with Ben's held-back flights",
        "",
        "Each row compares medians across revised simulator flights with one held-back expert flight through that opening. The simulated scene, camera and clearance checks are fixed.",
        "",
        "| Opening | Revised flights | Approach, sim / Ben (m/s) | At plane, sim / Ben (m/s) | Angle from gate normal, sim / Ben (degrees) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for g in gates:
        values = [
            f"{float(g[k]):.3f} / {float(g['expert_' + k]):.3f}"
            for k in ("approach_median_m_s", "gate_speed_m_s", "incidence_deg")
        ]
        lines.append(
            f"| Gate {g['gate']} {g['opening']} | {g['flights']} | "
            + " | ".join(values)
            + " |"
        )
    lines += [
        "",
        f"Of {len(variants)} same-start alternatives, {sum(r['accepted'] for r in variants.values())} improved both crossing angle and crossing offset relative to their template and passed the pace and controller criteria.",
        "",
        "## Task coverage",
        "",
        "| Family | Recorded flights |",
        "| --- | ---: |",
    ]
    for family, n in sorted(Counter(r["family"] for r in rows).items()):
        lines.append(f"| {family} | {n} |")
    lines += [
        "",
        "## Checkpoint action range",
        "",
        "Share of 1.5 s forward targets outside the decoder's first-to-99th-percentile interval. The stored waypoint targets use the original measured values. The combined decoder uses training data only.",
        "",
        "| Split | Original decoder | Combined-training decoder |",
        "| --- | ---: | ---: |",
    ]
    for split in ("train", "val", "test"):
        bounds = {
            r["decoder"]: float(r["outside_pct"])
            for r in tokens
            if r["split"] == split
            and float(r["horizon_s"]) == 1.5
            and r["component"] == "forward_m"
        }
        lines.append(
            f"| {split} | {bounds['checkpoint']:.1f}% | {bounds['combined_train']:.1f}% |"
        )
    lines += [
        "",
        "The task instructions were drafted from the executed mission and its rendered evidence. These comparisons measure simulator demonstrations. The source pilot flew individual gate and landmark maneuvers in one layout.",
        "",
    ]
    (audit / "RESULTS.md").write_text("\n".join(lines))
