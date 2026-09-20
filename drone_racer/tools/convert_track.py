#!/usr/bin/env python3
"""Convert a live-sim track export into a repo training track.

Pipeline:  export_track_config.py  ->  *.source.yaml  ->  convert_track.py  ->  tracks/*.yaml

The source (deployment) schema is already z-up ENU but uses `track_config:`
gates whose `pos` is the frame bottom-middle, yaws in world ENU, and a z that
can dip below the ground plane. This applies the three transforms the trainer
needs and writes a repo-schema track YAML (`gates:`, gate_yaw_offset, etc.):

  1. track_config: -> gates:
  2. uniform z lift so the lowest gate frame clears the ground plane
  3. yaw <- world_yaw - gate_yaw_offset  (the loader re-adds gate_yaw_offset,
     keeping the final world heading identical to the source)

Defaults reproduce the repo convention, so a new round is one command:

    python drone_racer/tools/convert_track.py tracks/qualifierN.source.yaml \
        -o tracks/qualifierN_Ngate.yaml --name "Qualifier N"
"""

from __future__ import annotations

import argparse
import os


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("source", help="Deployment-schema track YAML from export_track_config.py.")
    p.add_argument("-o", "--out", help="Output repo-schema YAML (default: stdout).")
    p.add_argument("--name", help="Track display name (default: derived from the source filename).")
    p.add_argument("--gate-usd", default="maps/assets/gate/grand_prix_gate.usda", help="Gate USD asset path.")
    p.add_argument("--gate-yaw-offset", type=float, default=1.5707963,
                   help="Yaw offset the loader re-adds (repo convention +pi/2).")
    p.add_argument("--gate-half-height", type=float, default=None,
                   help="Opening-centre lift above pos for the spawned gate asset (sets the "
                        "robot spawn height). Default: source gate_height/2 — correct for a "
                        "spec-built gate; override for an off-spec asset (e.g. 1.25 for gate_a2rl.usd).")
    p.add_argument("--gate-center-z-offset", type=float, default=None,
                   help="Where the ASSET puts the opening centre above its prim origin, i.e. the "
                        "env's commands.target.gate_center_z_offset. Only used when the source "
                        "declares track_config_pos_is_bottom_middle: false, where pos is the "
                        "opening centre and the prim must be dropped by this much to put the "
                        "credited opening back on it. Default: --gate-half-height.")
    p.add_argument("--z-lift", type=float, default=None,
                   help="Explicit uniform z lift (m). Default: auto from --ground-clearance.")
    p.add_argument("--ground-clearance", type=float, default=1.0,
                   help="When --z-lift is omitted, lift so the lowest gate's frame bottom "
                        "sits this many metres above z=0.")
    p.add_argument("--pad", metavar="X,Y,Z",
                   help="Launch pad in SOURCE coordinates, e.g. '0,0,0' when the source frame's "
                        "origin is the pad. It rides the same z lift as the gates. Omit to keep "
                        "the Q1 default (gate 1's x, y=0, opening-centre height).")
    return p


def convert(src: dict, *, name: str, source_name: str, gate_usd: str, yaw_offset: float,
            gate_half_height: float, gate_center_z_offset: float | None,
            z_lift: float | None, ground_clearance: float,
            pad_xy: tuple[float, float, float] | None = None) -> str:
    gates = src.get("track_config")
    if not gates:
        raise ValueError("Source has no 'track_config' gates — is this an export_track_config.py file?")
    keys = sorted(gates, key=lambda k: int(k))

    outer_w = float(src.get("gate_width", 2.72))
    outer_h = float(src.get("gate_height", 2.72))
    opening_w = float(src.get("gate_opening_width", outer_w))
    opening_h = float(src.get("gate_opening_height", outer_h))
    inner_hw, inner_hh = opening_w / 2.0, opening_h / 2.0
    outer_hw, outer_hh = outer_w / 2.0, outer_h / 2.0
    # Spawn lift = where the spawned asset's opening centre sits above `pos`.
    # For a spec-built gate that equals outer_h/2; an off-spec asset overrides.
    if gate_half_height is None:
        gate_half_height = outer_hh
    if gate_center_z_offset is None:
        gate_center_z_offset = gate_half_height

    # Which point of the gate does the source's `pos` name? The Q1 export puts
    # it at the frame bottom-middle, so the prim (whose origin is also the
    # frame bottom) goes straight there. A source that declares
    # `track_config_pos_is_bottom_middle: false` names the gate CENTRE instead,
    # and the prim has to be dropped by the asset's opening-centre offset so
    # that the env's credited opening — prim z + gate_center_z_offset — lands
    # back on the centre the source gave. Getting this backwards is not a
    # cosmetic error: it displaces every gate by 1.36 m, which is most of a
    # 1.5 m opening, and the task scores near-zero gates (commit e52a074).
    pos_is_bottom = bool(src.get("track_config_pos_is_bottom_middle", True))
    prim_drop = 0.0 if pos_is_bottom else gate_center_z_offset

    # The lift clears the ground with whichever part of the gate is lowest:
    # the frame bottom, which is the prim origin.
    src_z = [float(gates[k]["pos"][2]) - prim_drop for k in keys]
    if z_lift is None:
        z_lift = ground_clearance - min(src_z)

    rows = []
    for k in keys:
        p = gates[k]["pos"]
        y = float(gates[k]["yaw"])
        rows.append((k, round(float(p[0]), 3), round(float(p[1]), 3),
                     round(float(p[2]) - prim_drop + z_lift, 3), round(y - yaw_offset, 7), float(p[2])))
    g1 = rows[0]
    if pad_xy is None:
        # Q1 default: the pad shares gate 1's x and sits on the track centreline.
        pad_x, pad_y, pad_z = g1[1], 0.0, g1[3] + gate_half_height
    else:
        # The source frame's own origin is the pad (`RouteGuide.at_start`
        # dead-reckons from (0, 0, 0)), so the pad rides the same z lift as
        # the gates and nothing else has to be inferred.
        pad_x, pad_y, pad_z = pad_xy[0], pad_xy[1], pad_xy[2] + z_lift
    robot_init = [round(pad_x, 3), round(pad_y, 3), round(pad_z, 3)]

    lines = [
        f"# {name}",
        f"# Generated by drone_racer/tools/convert_track.py from {source_name}",
        "# (export_track_config.py output). Transforms: track_config->gates, "
        + ("pos is the frame bottom" if pos_is_bottom
           else f"pos is the gate CENTRE so the prim drops {prim_drop:.3f} m")
        + f", +{z_lift:.3f} m z lift, yaw -= gate_yaw_offset. Re-run to regenerate.",
        f'name: "{name}"',
        "",
        "origin_offset: [0.0, 0.0]",
        f"gate_yaw_offset: {yaw_offset:.7f}",
        f"gate_usd_path: {gate_usd}",
        f"robot_init_pos: [{robot_init[0]}, {robot_init[1]}, {robot_init[2]}]",
        "",
        f"gate_size: {opening_w}",
        f"gate_inner_half_width:  {inner_hw}",
        f"gate_inner_half_height: {inner_hh}",
        f"gate_outer_half_width:  {outer_hw}",
        f"gate_outer_half_height: {outer_hh}",
        "",
        "gates:",
    ]
    for k, x, yy, z, yaw, src_zi in rows:
        lines += [f'  "{k}":', f"    pos: [{x}, {yy}, {z}]    # source z {src_zi:+.3f}",
                  f"    yaw: {yaw}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    import yaml

    args = build_arg_parser().parse_args()
    with open(args.source) as f:
        src = yaml.safe_load(f)
    name = args.name or os.path.splitext(os.path.basename(args.source))[0].replace(".source", "")

    pad = tuple(float(v) for v in args.pad.split(",")) if args.pad else None
    if pad is not None and len(pad) != 3:
        raise SystemExit("--pad takes three comma-separated numbers: X,Y,Z")

    out = convert(
        src, name=name, source_name=os.path.basename(args.source), gate_usd=args.gate_usd,
        yaw_offset=args.gate_yaw_offset, gate_half_height=args.gate_half_height,
        gate_center_z_offset=args.gate_center_z_offset,
        z_lift=args.z_lift, ground_clearance=args.ground_clearance, pad_xy=pad,
    )

    if args.out:
        with open(args.out, "w") as f:
            f.write(out)
        print(f"[convert] wrote {args.out}", flush=True)
    else:
        print(out, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
