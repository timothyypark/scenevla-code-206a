"""Bounded-cost loop diagnostics and explicit manual-flight qualification."""

import json
from pathlib import Path

import numpy as np


class Timing:
    def __init__(self) -> None:
        self.rows: list[dict[str, float]] = []

    def add(self, **values: float) -> None:
        self.rows.append(values)

    def save(self, output: Path) -> dict:
        arrays = (
            {key: np.array([row[key] for row in self.rows]) for key in self.rows[0]}
            if self.rows
            else {}
        )
        np.savez_compressed(output / "timing_trace.npz", **arrays)
        powered = arrays.get("powered", np.array([])) > 0
        report: dict = {
            "latency_scope": "Pipeline timing only; input-to-display latency requires an external measurement",
            "input_to_display_p95_ms": None,
            "human_signoff": False,
            "verdict": "NO-GO",
            "powered_wall_s": 0.0,
            "real_time_factor": 0.0,
        }
        intervals = []
        edges = np.flatnonzero(np.diff(np.r_[False, powered, False]))
        for start, stop in zip(edges[::2], edges[1::2], strict=True):
            if stop - start > 1:
                elapsed = arrays["wall"][stop - 1] - arrays["wall"][start]
                simulated = arrays["simulation"][stop - 1] - arrays["simulation"][start]
                intervals.append(
                    {
                        "wall_s": float(elapsed),
                        "sim_s": float(simulated),
                        "rtf": float(simulated / elapsed),
                    }
                )
        if intervals:
            elapsed = sum(interval["wall_s"] for interval in intervals)
            simulated = sum(interval["sim_s"] for interval in intervals)
            report.update(powered_wall_s=elapsed, real_time_factor=simulated / elapsed)
        report["powered_intervals"] = intervals
        for key, values in arrays.items():
            if key.endswith("_s") and key != "step_dt_s":
                mask = (
                    powered
                    if key
                    in (
                        "input_age_s",
                        "motor_age_s",
                        "schedule_lag_s",
                        "physics_s",
                        "gc_s",
                    )
                    else np.ones(len(values), dtype=bool)
                )
                selected = values[(values > 0) & mask]
                report[key] = (
                    {
                        "p50_ms": float(np.percentile(selected, 50) * 1000),
                        "p95_ms": float(np.percentile(selected, 95) * 1000),
                        "p99_ms": float(np.percentile(selected, 99) * 1000),
                        "max_ms": float(selected.max() * 1000),
                    }
                    if len(selected)
                    else {}
                )
        frames = arrays.get("render_s", np.array([])) > 0
        stamps = arrays.get("wall", np.array([]))[frames]
        report["render_fps"] = (
            float((len(stamps) - 1) / (stamps[-1] - stamps[0]))
            if len(stamps) > 1
            else 0.0
        )
        report["timing_target_met"] = bool(
            any(interval["wall_s"] >= 60 for interval in intervals)
            and report["real_time_factor"] >= 0.90
            and report["render_fps"] >= 20
            and all(
                report.get(key, {}).get("max_ms", float("inf")) < 200
                for key in ("input_age_s", "motor_age_s")
            )
        )
        report["minimum_real_time_factor"] = 0.90
        report["rtf_tolerance"] = (
            "Original target 1.0; pilot permits modest slowdown. Working minimum 0.90; dt and timestamps remain unchanged."
        )
        (output / "timing_summary.json").write_text(json.dumps(report, indent=2))
        return report
