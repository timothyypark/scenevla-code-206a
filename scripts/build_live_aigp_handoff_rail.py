#!/usr/bin/env python3
"""Convert live AIGP gate-tracker telemetry into Isaac reset states."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def quaternion_wxyz(rotation: np.ndarray) -> list[float]:
    """Convert one proper 3-D rotation matrix to a normalized quaternion."""
    matrix = np.asarray(rotation, dtype=float)
    assert matrix.shape == (3, 3)
    values, vectors = np.linalg.eigh(
        np.array(
            [
                [
                    matrix[0, 0] - matrix[1, 1] - matrix[2, 2],
                    matrix[1, 0] + matrix[0, 1],
                    matrix[2, 0] + matrix[0, 2],
                    matrix[2, 1] - matrix[1, 2],
                ],
                [
                    matrix[1, 0] + matrix[0, 1],
                    matrix[1, 1] - matrix[0, 0] - matrix[2, 2],
                    matrix[2, 1] + matrix[1, 2],
                    matrix[0, 2] - matrix[2, 0],
                ],
                [
                    matrix[2, 0] + matrix[0, 2],
                    matrix[2, 1] + matrix[1, 2],
                    matrix[2, 2] - matrix[0, 0] - matrix[1, 1],
                    matrix[1, 0] - matrix[0, 1],
                ],
                [
                    matrix[2, 1] - matrix[1, 2],
                    matrix[0, 2] - matrix[2, 0],
                    matrix[1, 0] - matrix[0, 1],
                    matrix[0, 0] + matrix[1, 1] + matrix[2, 2],
                ],
            ]
        )
        / 3.0
    )
    xyzw = vectors[:, int(np.argmax(values))]
    if xyzw[3] < 0.0:
        xyzw = -xyzw
    xyzw /= np.linalg.norm(xyzw)
    return [float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2])]


def main() -> None:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=repository.parent
        / "q2-bc-live/q2ppo/runs/live_handoff_rail_capture_20260802.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repository / "drone_racer/tracks/q2_aigp_live_handoff_rail.json",
    )
    parser.add_argument("--max-time-s", type=float, default=13.0)
    parser.add_argument("--minimum-gate-index", type=int, default=1)
    parser.add_argument("--isaac-height-offset-m", type=float, default=0.841)
    args = parser.parse_args()
    assert args.input.is_file() and args.max_time_s > 0.0

    all_rows = [json.loads(line) for line in args.input.read_text().splitlines()]
    rows = [
        row
        for row in all_rows
        if row["time_s"] <= args.max_time_s
        and row["active_gate_index"] >= args.minimum_gate_index
    ]
    assert rows and all("rotation_world_body" in row for row in rows)
    # Keep the controller clock: it is the join key into canonical_tape.csv.
    # Re-zeroing after filtering launch states silently pairs each observation
    # with an action from several seconds earlier.
    tau = [float(row["time_s"]) for row in rows]
    position = np.asarray([row["vio_position"] for row in rows], dtype=float)
    position[:, 2] += args.isaac_height_offset_m
    velocity = np.asarray(
        [row["gate_route_velocity_world"] for row in rows], dtype=float
    )
    rotations = np.asarray([row["rotation_world_body"] for row in rows], dtype=float)
    omega = np.asarray([row["gyro_body"] for row in rows], dtype=float)
    next_gate = np.asarray([row["active_gate_index"] for row in rows], dtype=int)
    quaternion = [quaternion_wxyz(rotation) for rotation in rotations]
    yaw = [math.atan2(rotation[1, 0], rotation[0, 0]) for rotation in rotations]
    crossing_times = {
        str(gate): tau[int(np.flatnonzero(next_gate == gate)[0])]
        for gate in range(1, int(next_gate.max()) + 1)
    }
    assert np.all(np.isfinite(position)) and np.all(np.isfinite(velocity))

    rail = {
        "tau": tau,
        "p_enu": position.tolist(),
        "v_enu": velocity.tolist(),
        "yaw": yaw,
        "quat_wxyz": quaternion,
        "omega_flu": omega.tolist(),
        "next_gate": next_gate.tolist(),
        # These are mid-course handoff states. Valid seated-pad states come
        # from the full-course flatness rail when the two are merged.
        "pad_idx": [],
        "meta": {
            "source": str(args.input.resolve()),
            "frame": "Isaac environment-local ENU from live AIGP gate-chain telemetry",
            "grid_hz": 100.0,
            "first_source_time_s": tau[0],
            "crossings_tau": crossing_times,
            "last_credited_gate": int(next_gate.max()),
            "construction": "live attitude/rates plus known-map route velocity and gate anchors",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rail, indent=2) + "\n")
    print(
        f"saved {len(rows)} live states through gate {int(next_gate.max())} "
        f"to {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
