"""Reconstruct a coherent Isaac reset rail from an AIGP control tape.

The tape has exact race-progress timestamps and IMU samples but no position or
absolute-attitude telemetry. Race progress supplies exact position anchors: when the
active gate index advances from N to N+1, the drone is inside gate N's known
opening. A cubic Hermite curve through those anchors provides position and
velocity. Differential flatness supplies a dynamically coherent attitude and
body rate without treating integrated gyro as an absolute heading source.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import yaml
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

REPO = Path(__file__).resolve().parents[1]
DEFAULT_TAPE = REPO.parent / "q2-bc-live/q2ppo/runs/canonical_tape.csv"
DEFAULT_TRACK = REPO / "drone_racer/tracks/q2_17gate.source.yaml"
DEFAULT_OUTPUT = REPO / "drone_racer/tracks/q2_aigp_tape_rail.json"
ISAAC_GLOBAL_LIFT_M = 0.841
GRAVITY_MPS2 = 9.81


@dataclass(frozen=True)
class TapeData:
    time_s: FloatArray
    active_gate_index: IntArray


def rotation_to_quaternion_wxyz(rotation: FloatArray) -> FloatArray:
    assert rotation.shape == (3, 3)
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = np.array(
            [
                0.25 * scale,
                (rotation[2, 1] - rotation[1, 2]) / scale,
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[1, 0] - rotation[0, 1]) / scale,
            ]
        )
    else:
        diagonal = np.diag(rotation)
        axis = int(np.argmax(diagonal))
        following = (axis + 1) % 3
        remaining = (axis + 2) % 3
        scale = (
            math.sqrt(
                1.0
                + rotation[axis, axis]
                - rotation[following, following]
                - rotation[remaining, remaining]
            )
            * 2.0
        )
        vector = np.zeros(3)
        vector[axis] = 0.25 * scale
        vector[following] = (
            rotation[following, axis] + rotation[axis, following]
        ) / scale
        vector[remaining] = (
            rotation[remaining, axis] + rotation[axis, remaining]
        ) / scale
        quaternion = np.array(
            [
                (rotation[remaining, following] - rotation[following, remaining])
                / scale,
                *vector,
            ]
        )
    quaternion /= np.linalg.norm(quaternion)
    return quaternion


def read_tape(path: Path) -> TapeData:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows

    def values(name: str) -> FloatArray:
        return np.asarray([float(row[name]) for row in rows], dtype=np.float64)

    wall_time_ns = values("wall_time_ns")
    time_s = (wall_time_ns - wall_time_ns[0]) * 1e-9 + float(rows[0]["race_elapsed_s"])
    return TapeData(
        time_s=time_s,
        active_gate_index=values("active_gate_index").astype(np.int64),
    )


def load_gate_centers(path: Path) -> FloatArray:
    with path.open() as stream:
        config = yaml.safe_load(stream)
    track = config["track_config"]
    keys = sorted(track, key=int)
    centers = np.asarray(
        [track[key].get("localization_center", track[key]["pos"]) for key in keys],
        dtype=np.float64,
    )
    centers[:, 2] += ISAAC_GLOBAL_LIFT_M
    assert centers.shape == (17, 3)
    return centers


def crossing_times(tape: TapeData) -> tuple[IntArray, FloatArray]:
    changed = (
        np.flatnonzero(tape.active_gate_index[1:] > tape.active_gate_index[:-1]) + 1
    )
    indices = tape.active_gate_index[changed]
    assert np.array_equal(indices, np.arange(1, int(indices[-1]) + 1))
    return indices, tape.time_s[changed]


def hermite_rail(
    knot_time: FloatArray, knot_position: FloatArray, sample_time: FloatArray
) -> tuple[FloatArray, FloatArray]:
    assert np.all(np.diff(knot_time) > 0.0)
    tangent = np.empty_like(knot_position)
    tangent[0] = (knot_position[1] - knot_position[0]) / (knot_time[1] - knot_time[0])
    tangent[-1] = (knot_position[-1] - knot_position[-2]) / (
        knot_time[-1] - knot_time[-2]
    )
    tangent[1:-1] = (knot_position[2:] - knot_position[:-2]) / (
        knot_time[2:, None] - knot_time[:-2, None]
    )

    segment = np.searchsorted(knot_time, sample_time, side="right") - 1
    segment = np.clip(segment, 0, len(knot_time) - 2)
    start_time, end_time = knot_time[segment], knot_time[segment + 1]
    duration = end_time - start_time
    phase = (sample_time - start_time) / duration
    p0, p1 = knot_position[segment], knot_position[segment + 1]
    m0, m1 = tangent[segment], tangent[segment + 1]
    u = phase[:, None]
    position = (
        (2.0 * u**3 - 3.0 * u**2 + 1.0) * p0
        + (u**3 - 2.0 * u**2 + u) * duration[:, None] * m0
        + (-2.0 * u**3 + 3.0 * u**2) * p1
        + (u**3 - u**2) * duration[:, None] * m1
    )
    velocity = (
        (6.0 * u**2 - 6.0 * u) * p0
        + (3.0 * u**2 - 4.0 * u + 1.0) * duration[:, None] * m0
        + (-6.0 * u**2 + 6.0 * u) * p1
        + (3.0 * u**2 - 2.0 * u) * duration[:, None] * m1
    ) / duration[:, None]
    return position, velocity


def flatness_attitude_enu_flu(
    velocity: FloatArray, sample_period: float
) -> tuple[FloatArray, FloatArray]:
    """Return body-to-world attitude and body rates implied by the trajectory."""
    acceleration = np.gradient(velocity, sample_period, axis=0)
    window = 21
    padded = np.pad(acceleration, ((window // 2, window // 2), (0, 0)), mode="edge")
    kernel = np.ones(window) / window
    acceleration = np.stack(
        [np.convolve(padded[:, axis], kernel, mode="valid") for axis in range(3)],
        axis=1,
    )
    thrust_axis = acceleration + np.array([0.0, 0.0, GRAVITY_MPS2])
    body_z = thrust_axis / np.linalg.norm(thrust_axis, axis=1, keepdims=True)

    yaw = np.unwrap(np.arctan2(velocity[:, 1], velocity[:, 0]))
    course_x = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], axis=1)
    body_y = np.cross(body_z, course_x)
    body_y /= np.linalg.norm(body_y, axis=1, keepdims=True)
    body_x = np.cross(body_y, body_z)
    rotation = np.stack([body_x, body_y, body_z], axis=2)

    rotation_derivative = np.gradient(rotation, sample_period, axis=0)
    skew = np.einsum("nji,njk->nik", rotation, rotation_derivative)
    omega = np.stack([skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]], axis=1)
    return rotation, np.clip(omega, -8.0, 8.0)


def build_rail(
    tape: TapeData, gate_centers: FloatArray, hz: float
) -> dict[str, object]:
    gate_indices, gate_times = crossing_times(tape)
    knot_time = np.concatenate([[tape.time_s[0]], gate_times])
    knot_position = np.vstack(
        [[0.0, 0.0, ISAAC_GLOBAL_LIFT_M], gate_centers[gate_indices - 1]]
    )
    sample_time = np.arange(knot_time[0], knot_time[-1] + 0.5 / hz, 1.0 / hz)
    if sample_time[-1] < knot_time[-1]:
        sample_time = np.concatenate([sample_time, knot_time[-1:]])
    else:
        sample_time[-1] = knot_time[-1]
    position, velocity = hermite_rail(knot_time, knot_position, sample_time)

    rotation, omega_flu = flatness_attitude_enu_flu(velocity, 1.0 / hz)
    quaternions = np.stack(
        [rotation_to_quaternion_wxyz(sample_rotation) for sample_rotation in rotation]
    )
    next_gate = np.searchsorted(gate_times, sample_time, side="right").clip(0, 16)
    pad_indices = np.flatnonzero(sample_time <= sample_time[0] + 0.5)

    return {
        "tau": sample_time.tolist(),
        "p_enu": position.tolist(),
        "v_enu": velocity.tolist(),
        "yaw": [math.atan2(float(r[1, 0]), float(r[0, 0])) for r in rotation],
        "quat_wxyz": quaternions.tolist(),
        "omega_flu": omega_flu.tolist(),
        "next_gate": next_gate.tolist(),
        "pad_idx": pad_indices.tolist(),
        "meta": {
            "source": str(DEFAULT_TAPE),
            "frame": "Isaac environment-local ENU, exact official Q2 gate centers",
            "grid_hz": hz,
            "crossings_tau": {
                str(int(index)): float(time)
                for index, time in zip(gate_indices, gate_times, strict=True)
            },
            "last_credited_gate": int(gate_indices[-1]),
            "construction": "Hermite position/velocity through exact gate-credit anchors; differential-flatness attitude/rates",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tape", type=Path, default=DEFAULT_TAPE)
    parser.add_argument("--track", type=Path, default=DEFAULT_TRACK)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--hz", type=float, default=100.0)
    args = parser.parse_args()
    assert args.tape.is_file() and args.track.is_file() and args.hz >= 50.0

    rail = build_rail(read_tape(args.tape), load_gate_centers(args.track), args.hz)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rail, separators=(",", ":")) + "\n")
    samples = cast(list[float], rail["tau"])
    metadata = cast(dict[str, object], rail["meta"])
    last_credited_gate = metadata["last_credited_gate"]
    assert isinstance(last_credited_gate, int)
    print(f"wrote {len(samples)} coherent tape states to {args.out}")
    print(f"credited gates: 1..{last_credited_gate}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
