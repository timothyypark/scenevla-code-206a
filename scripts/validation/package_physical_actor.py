# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Package a normalized actor after replaying its recorded inference on CPU."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report_path = args.screen_report.resolve()
    report = json.loads(report_path.read_text())
    assert not report["stochastic"] and not report["changed_inputs"]
    assert report["max_export_error"] < 1e-6
    source = report_path.parent / "actor_normalized.pt"
    assert digest(source) == report["hashes"][str(source)]
    checkpoint = next(
        Path(path)
        for path in report["hashes"]
        if path.endswith(".pt") and Path(path).name != source.name
    )
    assert digest(checkpoint) == report["hashes"][str(checkpoint)]
    trace_path = report_path.parent / "trace.npz"
    with np.load(trace_path, allow_pickle=False) as archive:
        recorded = archive["observation_action"][archive["first_episode_active"]]
    assert recorded.ndim == 2 and recorded.shape[1] == 43 and len(recorded) > 0
    observations = np.ascontiguousarray(recorded[:, :39], dtype=np.float32)
    expected = recorded[:, 39:]
    torch.set_num_threads(1)
    actor = torch.jit.load(str(source), map_location="cpu").eval()
    with torch.inference_mode():
        actual = actor(torch.from_numpy(observations)).numpy()
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    maximum_error = float(np.max(np.abs(actual - expected)))
    assert maximum_error < 1e-5, maximum_error
    args.output.mkdir(parents=True, exist_ok=False)
    target = args.output / "actor_normalized.pt"
    shutil.copy2(source, target)
    assert digest(target) == digest(source)
    manifest = {
        "schema": "aigp.physical-actor-artifact/1",
        "actor_sha256": digest(target),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest(checkpoint),
        "source_report": str(report_path),
        "source_report_sha256": digest(report_path),
        "source_trace_sha256": digest(trace_path),
        "packager_sha256": digest(Path(__file__)),
        "cpu_replay": {
            "samples": len(recorded),
            "maximum_absolute_action_error": maximum_error,
            "tolerance": 1e-5,
            "torch_version": torch.__version__,
        },
        "input": {
            "dtype": "float32",
            "shape": ["batch", 39],
            "features": [
                {"indices": [0, 3], "name": "body_gravity_unit_vector"},
                {"indices": [3, 6], "name": "body_rate_rad_s"},
                {"indices": [6, 9], "name": "body_velocity_m_s"},
                {
                    "indices": [9, 33],
                    "name": "current_then_next_gate_four_corners_uv_visible",
                },
                {"indices": [33, 35], "name": "camera_then_imu_age_s"},
                {"indices": [35, 39], "name": "previous_clipped_action"},
            ],
            "index_convention": "Half-open intervals. Feature construction and corner ordering must match docs/physical_training_contract.md and the calibrated physical observation adapter.",
            "normalization": "Learned observation normalization is included in the TorchScript artifact; do not normalize inputs twice.",
        },
        "output": {
            "shape": ["batch", 4],
            "order": ["roll", "pitch", "yaw", "collective"],
            "command_contract": "Clip each raw output to [-1, 1], then use the recorded-profile PhysicalCommandBoundary.action_to_rc conversion. Output is not a motor command.",
            "rate_limits_rad_s": [2, 1, 2],
            "throttle_rc_range": [1100, 1400],
            "policy_hz": 50,
        },
        "screen_outcome": {
            key: report[key]
            for key in ["seed", "num_envs", "mean_gates", "completed", "mean_reward"]
        },
        "physical_flight_qualified": False,
        "limits": [
            "This packages an already evaluated actor; it does not select a checkpoint or infer readiness from its score.",
            "CPU replay verifies exported inference on recorded active first-episode observations, not end-to-end hardware perception/control latency.",
            "This physical 39-D actor is incompatible with competition 33-D policies and their observation/calibration contract.",
            "Ideal-estimator simulation evidence and SITL results remain distinct from zero-shot physical transfer.",
        ],
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
