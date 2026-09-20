#!/usr/bin/env python3
"""Generate a procedural AI Grand Prix gate as a single-gate USD asset.

The official AI Grand Prix simulator does not ship a gate mesh we can rip; it
only broadcasts each gate's pose + dimensions over MAVLink (decoded by
drone_racer/tools/export_track_config.py). The shipped ``maps/assets/gate/gate_a2rl.usd`` is a
2.5 m gate with a 1.25 m half-height, but the real grand-prix gate is a 2.72 m
outer frame with a flyable 1.5 m inner opening (spec VADR-TS-002 3.7). This
script rebuilds that exact geometry as a single canonical gate so the qualifier
track renders true-to-sim gates for vision-based RL.

Asset conventions (match the existing gate assets / track_generator):
  * z-up, metersPerUnit = 1, defaultPrim = "Gate".
  * Local origin = bottom-middle of the OUTER frame. track_generator places the
    gate at the YAML ``pos`` (frame bottom-middle); the opening centre ends up
    half_height above, exactly like the a2rl gate (gate-1 bottom 27.032 +
    half -> robot init 28.28 / true-dim 28.39).
  * Opening normal (flight-through direction) = local +X. The qualifier track's
    final applied yaw is -pi/2, and rotateZ(-90 deg) maps +X onto the -north
    flight direction.

Each of the four frame bars carries a PhysicsCollisionAPI so the robot's
contact sensor registers gate crashes, and a displayColor primvar you can
randomise downstream for sim-to-real robustness.

Usage:
    python drone_racer/tools/make_grand_prix_gate.py --out maps/assets/gate/grand_prix_gate.usda
"""

from __future__ import annotations

import argparse
import os


def box(name: str, center, half_extents, color) -> str:
    """A UsdGeom.Cube (unit cube, size=2 -> +/-1) scaled to a box, with collider."""
    cx, cy, cz = center
    hx, hy, hz = half_extents
    r, g, b = color
    return f"""\
    def Cube "{name}" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {{
        double size = 2
        double3 xformOp:translate = ({cx:.5f}, {cy:.5f}, {cz:.5f})
        double3 xformOp:scale = ({hx:.5f}, {hy:.5f}, {hz:.5f})
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        color3f[] primvars:displayColor = [({r}, {g}, {b})]
    }}
"""


def render_gate(
    outer_w: float,
    outer_h: float,
    opening_w: float,
    opening_h: float,
    depth: float,
    color,
) -> str:
    hw_out, hh_out = outer_w / 2.0, outer_h / 2.0
    hw_in, hh_in = opening_w / 2.0, opening_h / 2.0
    dh = depth / 2.0
    band_w = (hw_out - hw_in) / 2.0  # half-thickness of a vertical (left/right) bar
    band_h = (hh_out - hh_in) / 2.0  # half-thickness of a horizontal (top/bottom) bar

    # Local frame: X = through/opening-normal (thin), Y = width, Z = height.
    # Origin at frame BOTTOM, so Z runs 0 .. 2*hh_out; opening centre at hh_out.
    bars = [
        box("bar_bottom", (0.0, 0.0, band_h), (dh, hw_out, band_h), color),
        box("bar_top", (0.0, 0.0, 2.0 * hh_out - band_h), (dh, hw_out, band_h), color),
        box("bar_left", (0.0, -(hw_in + hw_out) / 2.0, hh_out), (dh, band_w, hh_in), color),
        box("bar_right", (0.0, (hw_in + hw_out) / 2.0, hh_out), (dh, band_w, hh_in), color),
    ]
    header = """\
#usda 1.0
(
    defaultPrim = "Gate"
    upAxis = "Z"
    metersPerUnit = 1
)

"""
    root = (
        'def Xform "Gate" (\n'
        '    prepend apiSchemas = ["PhysicsRigidBodyAPI"]\n'
        ')\n{\n'
        '    bool physics:kinematicEnabled = 1\n'
        '    bool physics:rigidBodyEnabled = 1\n'
    )
    return header + root + "".join(bars) + "}\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument(
        "--out",
        default=os.path.join(here, os.pardir, os.pardir, "maps", "assets", "gate", "grand_prix_gate.usda"),
        help="Output .usda asset path.",
    )
    parser.add_argument("--outer-width", type=float, default=2.72)
    parser.add_argument("--outer-height", type=float, default=2.72)
    parser.add_argument("--opening-width", type=float, default=1.5)
    parser.add_argument("--opening-height", type=float, default=1.5)
    parser.add_argument(
        "--depth", type=float, default=0.12, help="Frame thickness along the flight axis (m)."
    )
    parser.add_argument(
        "--color",
        type=float,
        nargs=3,
        default=(0.98, 0.04, 0.003),
        metavar=("R", "G", "B"),
        help="Frame display colour, linear RGB. Default is the official sim's gate "
        "orange, measured from r003 FPV frames (median sRGB 253,55,10). "
        "Randomise at episode reset for sim-to-real.",
    )
    args = parser.parse_args()

    usda = render_gate(
        args.outer_width,
        args.outer_height,
        args.opening_width,
        args.opening_height,
        args.depth,
        tuple(args.color),
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write(usda)
    print(
        f"Wrote gate asset to {args.out} "
        f"(outer {args.outer_width}x{args.outer_height}, opening "
        f"{args.opening_width}x{args.opening_height}, origin at frame bottom, +X normal)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
