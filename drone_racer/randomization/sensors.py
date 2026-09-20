"""Causal, paired camera/IMU timing drawn from the recorded ROS bags."""

import hashlib
import json
from pathlib import Path

import numpy as np

TIMING_ROOT = Path(__file__).parents[2] / "hardware/calibrations/aigp_drone691460/sensor_timing"


def timing_traces(
    role: str, steps: int, root: Path = TIMING_ROOT
) -> list[tuple[str, np.ndarray]]:
    """Keep split membership, joint ages and contiguous dropout bursts intact."""
    assert role in {"clean", "train", "validation_stress", "reserved"}
    assert steps > 0
    if role == "clean":
        return [("clean", np.zeros((steps, 2), dtype=np.float32))]
    manifest = json.loads((root / "SOURCE.json").read_text())
    assert manifest["policy_dt_s"] == 0.02
    result = []
    for name, source in manifest["files"].items():
        if source["role"] != role:
            continue
        path = root / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]
        with np.load(path) as data:
            ages = data["age_s"].copy()
        assert ages.ndim == 2 and ages.shape[1] == 2
        assert np.isfinite(ages).all() and (ages >= 0).all()
        assert len(ages) >= steps, f"{name}: too short for {steps} policy ticks"
        result.append((name, ages))
    assert result, f"no timing recordings for {role}"
    return result


def timing_window(role: str, steps: int, seed: int) -> tuple[str, np.ndarray]:
    traces = timing_traces(role, steps)
    rng = np.random.default_rng(seed)
    name, ages = traces[int(rng.integers(len(traces)))]
    start = int(rng.integers(len(ages) - steps + 1))
    label = "clean" if role == "clean" else f"{name}:{start}"
    return label, ages[start : start + steps].copy()
