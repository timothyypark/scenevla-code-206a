#!/usr/bin/env python3
"""Verify the official Q2 track survived conversion, without an Isaac runtime.

The one class of error that matters here is silent: a converted track whose
gates are all displaced by a constant still looks like a track, still trains,
and still scores near-zero gates — commit e52a074 is exactly that, 1.36 m of
z convention costing an entire run. So this checks the invariants that a
displacement breaks, against the source file rather than against itself:

1. every credited opening centre (prim z + gate_center_z_offset) equals the
   source centre plus one uniform lift, the same lift for all 17 gates;
2. gate-to-gate distances are preserved exactly (no scale crept in);
3. final world yaws equal the source yaws once the loader re-adds
   gate_yaw_offset;
4. nothing is underground, and the lowest gate is the one resting on it;
5. the course is long enough that the sub-12 s target is a speed we can name.

Run: python scripts/check_q2_official_track.py
"""

from __future__ import annotations

import math
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
TRACKS = os.path.join(os.path.dirname(HERE), "drone_racer", "tracks")
GATE_CENTER_Z_OFFSET = 1.36  # q1._post_init_106b: the asset's opening centre
TARGET_LAP_S = 12.0


def main() -> int:
    source = yaml.safe_load(open(os.path.join(TRACKS, "q2_17gate.source.yaml")))
    track = yaml.safe_load(open(os.path.join(TRACKS, "q2_17gate_official.yaml")))
    keys = [str(k) for k in range(1, 18)]
    src = source["track_config"]
    dst = track["gates"]
    failures: list[str] = []

    assert not source["track_config_pos_is_bottom_middle"], "source convention changed"

    # 1. One uniform lift, and the credited opening lands on the source centre.
    # Tolerances are 1.5 mm throughout: the generated YAML rounds positions to
    # three decimals, so half a millimetre of disagreement is the file format,
    # not the conversion. A convention error is 1.36 m — three orders of
    # magnitude clear of anything rounding can produce.
    tol = 1.5e-3
    lifts = [dst[k]["pos"][2] + GATE_CENTER_Z_OFFSET - src[k]["pos"][2] for k in keys]
    lift = round(sum(lifts) / len(lifts), 3)
    if max(abs(v - lift) for v in lifts) > tol:
        failures.append(f"z lift is not uniform: {min(lifts):.4f}..{max(lifts):.4f}")

    # 2. Shape: every gate-to-gate distance preserved.
    worst_leg = 0.0
    total = 0.0
    for a, b in zip(keys, keys[1:]):
        d_src = math.dist(src[a]["pos"], src[b]["pos"])
        d_dst = math.dist(dst[a]["pos"], dst[b]["pos"])
        worst_leg = max(worst_leg, abs(d_src - d_dst))
        total += d_src
    if worst_leg > tol:
        failures.append(f"leg lengths changed by up to {worst_leg:.4f} m")
    pad_to_first = math.dist((0.0, 0.0, 0.0), src["1"]["pos"])

    # 3. Yaw: the loader re-adds gate_yaw_offset, so it must cancel.
    offset = track["gate_yaw_offset"]
    worst_yaw = max(abs(dst[k]["yaw"] + offset - src[k]["yaw"]) for k in keys)
    if worst_yaw > 1e-5:
        failures.append(f"yaw round-trip off by {worst_yaw:.2e} rad")

    # 4. Ground. The prim origin IS the frame bottom for grand_prix_gate.usda.
    bottoms = {k: dst[k]["pos"][2] for k in keys}
    lowest = min(bottoms, key=bottoms.get)
    if bottoms[lowest] < -tol:
        failures.append(f"gate {lowest} frame bottom is underground at {bottoms[lowest]:.3f} m")
    pad_z = track["robot_init_pos"][2]
    if not math.isclose(pad_z, lift, abs_tol=tol):
        failures.append(f"pad z {pad_z:.3f} does not ride the gate lift {lift:.3f}")

    print(f"gates              : {len(keys)}")
    print(f"uniform z lift     : {lift:.3f} m  (pad at z={pad_z:.3f})")
    print(f"lowest gate        : {lowest}, frame bottom z={bottoms[lowest]:.3f} m")
    print(f"opening centres    : {min(src[k]['pos'][2] for k in keys) + lift:.2f}"
          f" .. {max(src[k]['pos'][2] for k in keys) + lift:.2f} m above ground")
    print(f"leg length error   : {worst_leg:.2e} m")
    print(f"yaw round-trip err : {worst_yaw:.2e} rad")
    print(f"gate-path length   : {pad_to_first + total:.1f} m"
          f"  (pad->gate1 {pad_to_first:.1f} + {total:.1f})")
    print(f"mean speed for {TARGET_LAP_S:.0f} s : "
          f"{(pad_to_first + total) / TARGET_LAP_S:.1f} m/s along the gate polyline")

    if failures:
        print("\nFAIL")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nOK — conversion preserves shape, yaw and the credited opening.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
