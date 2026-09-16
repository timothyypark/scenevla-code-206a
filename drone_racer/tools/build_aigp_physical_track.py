#!/usr/bin/env python3
"""Build the AI Grand Prix PHYSICAL qualifier track (VADR-TS-004 v00.01) from the
digitised top-down drawing (Richik, 2026-09-09) into the repo track schema.

Source: ``tracks/aigp_physical.digitized.yaml`` -- gate centres and bar
directions in DRAWING GRID CELLS (``m_per_cell`` there is a placeholder 1.0),
plus 8 cone obstacles and the start box.  This tool applies:

  1. scale     cells -> metres (``--m-per-cell``; see the header of the output)
  2. yaw       bar direction -> fly-through normal, sign chosen by the route
               (the S-curve gate G3 is crossed westbound between two
               eastward legs, so "prev -> next" would be ambiguous; the
               incoming leg "prev -> gate" is used instead)
  3. order     the race sequence  start -> G9 -> G0 -> G1..G8 -> G9 -> G0 -> G1..G8 -> G9 -> G0
               = 2 laps (22 passes, G0 = start/finish); gates crossed twice are
               listed twice so the env's non-looping pass/complete logic and the
               lap timer work unchanged
  4. z         frames stand on the floor (pos = frame bottom-middle at z=0,
               106B convention: gate_yaw_offset 0, opening normal = gate +X),
               opening centre 1.35 m up -- the official 2700/1500 mm gate asset

    python drone_racer/tools/build_aigp_physical_track.py \
        drone_racer/tracks/aigp_physical.digitized.yaml -o drone_racer/tracks/aigp_physical_2lap.yaml --m-per-cell 4.5
"""
from __future__ import annotations
import argparse, math
import yaml

MID = [1, 2, 3, 4, 5, 6, 7, 8]                 # the gates between the start/finish G0 and G9, in race order
STACK_DZ = 2.7                                 # the upper opening of the double gate sits one 2.7 m frame higher
# Virtual WAYPOINT gates (training scaffold, marked virtual: true): the course's two blind
# manoeuvres -- the climbing loop between G0's openings and the G3 hairpin -- put the next real
# gate behind the drone and out of view, and no warm start discovers a 180-degree turn from an
# invisible target (v3: gate-3 pass rate 0.0 after 1500 it). Each waypoint is a normal gate entry
# the policy can see and the sim scores; in the deployed map they would be map-only entries.
# Offsets are in metres relative to the real gate, (dx, dy, opening-centre z, normal deg).
LOOP_L, LOOP_R = 6.0, 5.0                      # v5: straight south L, then a wide left-hand arc of radius R
LOOP_STEP_DEG = 45.0                           # one waypoint per 45 deg of heading change (a racing policy turns ~60)
HAIRPIN = [(-3.0, 1.5, 1.35, 120.0), (-2.0, 4.0, 1.35, 60.0)]   # two 60-deg steps behind G3, exit toward G4
NORMAL_OVERRIDE_DEG = {4: 40.0}                # G4 is crossed heading ~35-40 deg (the drawn bar is schematic)

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source"); ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--m-per-cell", type=float, default=4.5, help="drawing grid cell size in metres")
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--gate-usd", default="assets/gate/aigp_physical_qualifier_gate_ben.usda")
    ap.add_argument("--opening-centre-z", type=float, default=1.35, help="opening centre above the frame bottom (official gate)")
    a = ap.parse_args()
    src = yaml.safe_load(open(a.source))
    s = a.m_per_cell
    gates = {g["id"]: g for g in src["gates"]}
    # start -> G9 -> G0 lower -> (loop) -> G0 UPPER -> G1..G8 -> G9 -> G0 lower -> ... ; finish at G0 lower.
    # 'H' marks the upper opening of the stacked double gate: same x,y, one frame higher, crossed on the way
    # back north after the loop below the gate (the tight loop at the tall blue gate in the 3D render).
    seq = None  # built below once the waypoint names exist
    def xy(gid): c = gates[0 if gid == "H" else gid]["center"]; return (c[0] * s, c[1] * s)
    out_gates = {}
    prev_yaw = 0.0
    x0, y0 = xy(0); x3, y3 = xy(3)
    virtual = {}  # name: (x, y, opening-centre z, normal deg)
    # the climbing loop below the double gate: W1 straight south of G0 (heading -90), then an arc of
    # radius R centred (x0+R, y0-L) traversed left-hand, one waypoint per LOOP_STEP_DEG, from heading
    # -45 up to 135, climbing linearly from the lower opening (1.35) to the upper (4.05)
    cx, cy = x0 + LOOP_R, y0 - LOOP_L
    headings = [-90.0] + [h for h in range(-45, 136, int(LOOP_STEP_DEG))]
    for i, h in enumerate(headings):
        z = a.opening_centre_z + (STACK_DZ) * (i + 1) / (len(headings) + 1)
        if h == -90.0:
            virtual[f"W{i+1}"] = (x0, y0 - LOOP_L, z, -90.0)
        else:
            ang = math.radians(h + 270.0)
            virtual[f"W{i+1}"] = (cx + LOOP_R * math.cos(ang), cy + LOOP_R * math.sin(ang), z, float(h))
    for i, (dx, dy, z, deg) in enumerate(HAIRPIN):
        virtual[f"H{i+1}"] = (x3 + dx, y3 + dy, z, deg)
    loop_names = [f"W{i+1}" for i in range(len(headings))]
    hair_names = [f"H{i+1}" for i in range(len(HAIRPIN))]
    seq = [9, 0] + sum(([*loop_names, 'H', 1, 2, 3, *hair_names, 4, 5, 6, 7, 8, 9, 0] for _ in range(a.laps)), [])
    for k, gid in enumerate(seq):
        upper = gid == "H"
        if gid in virtual:
            vx, vy, vz, vdeg = virtual[gid]
            yaw = math.radians(vdeg)
            out_gates[str(k + 1)] = {"pos": [round(vx, 3), round(vy, 3), round(vz - a.opening_centre_z, 3)], "yaw": round(yaw, 4),
                                     "id": gid, "virtual": True}
            prev_yaw = yaw
            continue
        x, y = xy(gid)
        bar = math.radians(gates[0 if upper else gid]["yaw_deg"])
        cands = (bar + math.pi / 2, bar - math.pi / 2)         # the two normals of the bar
        prev = seq[k - 1] if k > 0 else None
        if prev is None:                                      # first gate: from the start box
            px, py = (src["start_position"]["center"][0] * s, src["start_position"]["center"][1] * s)
        elif prev in virtual:
            px, py = virtual[prev][0], virtual[prev][1]
        else:
            px, py = xy(prev)
        inc = math.atan2(y - py, x - px)                      # incoming leg direction
        if upper:                                             # back through the stacked gate the other way
            yaw = math.pi / 2 if math.cos(inc) > -1 else math.pi / 2
            yaw = math.pi / 2                                  # northbound (the lower pass is southbound)
        elif (0 if upper else gid) in NORMAL_OVERRIDE_DEG:
            yaw = math.radians(NORMAL_OVERRIDE_DEG[gid])
        else:
            yaw = max(cands, key=lambda c: math.cos(c - inc)) # the normal the drone actually crosses along
        yaw = math.atan2(math.sin(yaw), math.cos(yaw))
        prev_yaw = yaw
        out_gates[str(k + 1)] = {"pos": [round(x, 3), round(y, 3), STACK_DZ if upper else 0.0], "yaw": round(yaw, 4),
                                 "id": "G0-upper" if upper else f"G{gid}",
                                 "stacked": True if upper else bool(gates[gid].get("stacked", False))}
    sx, sy = (src["start_position"]["center"][0] * s, src["start_position"]["center"][1] * s)
    obstacles = [{"id": f"O{o['id']}", "color": o["color"], "pos": [round(o["center"][0] * s, 3), round(o["center"][1] * s, 3), 0.0],
                  "radius": round(o["radius"] * s, 2)} for o in src["obstacles"]]
    xs = [g["pos"][0] for g in out_gates.values()]; ys = [g["pos"][1] for g in out_gates.values()]
    header = f"""# AI Grand Prix -- PHYSICAL QUALIFIER course (VADR-TS-004 v00.01), digitised from the
# top-down drawing + the 3D render (Richik, 2026-09-09); built by
# drone_racer/tools/build_aigp_physical_track.py from tracks/aigp_physical.digitized.yaml.
#
# SCALE: the drawing is in grid cells; VADR-TS-004 gives only the 60 m x 21 m footprint and
# the 2.7 m gate frame. {s} m/cell is the fit that keeps the gate row inside the 21 m width
# ({min(xs):.1f}..{max(xs):.1f} m centres + 2.7 m frames) and the course {max(ys)-min(ys):.1f} m long; re-run the tool with
# --m-per-cell when the organisers publish gate coordinates. Everything else is exact.
#
# Sequence: start box -> G9 -> G0 LOWER opening (southbound) -> W1..W6 (virtual: a wide left-hand climbing arc
# below the gate, 45 deg of heading per waypoint) -> G0 UPPER opening (+2.7 m, northbound; the stacked double
# gate) -> G1 -> G2 -> G3 (hairpin, westbound) -> H1, H2 (virtual: two 60-deg steps behind G3) -> G4 (crossed
# heading ~40 deg) -> G5..G8 -> G9 -> G0 lower -> ... = {a.laps} laps, {len(seq)} passes incl. the virtual waypoints,
# finishing through G0's lower opening. Waypoints are a training scaffold (virtual: true); the physical race
# scores only the real openings. v4's two-waypoint loop (W1 side-on, 90 deg off the approach) was never reached.
# Repeated gates are listed as separate entries at the same pose (kinematic, identical
# colliders overlap harmlessly) so pass credit, track_complete and the lap timer are unchanged.
#
# 106B convention: `pos` is the frame bottom-middle (frames stand on the floor, z=0); `yaw` is the
# gate's direct z-rotation and the opening normal is gate-local +X (= yaw), gate_yaw_offset 0.
# The normal's sign follows the race direction through each gate. The official gate asset puts
# the 1.5 m opening centre {a.opening_centre_z} m above the frame bottom (commands.target.gate_center_z_offset).
# Obstacles (8 cones, red/orange pairs beside the course) are recorded under `obstacles:` for a
# future asset; the track generator ignores the key.
"""
    doc = {
        "name": f"AI Grand Prix Physical Qualifier ({a.laps} laps, {len(seq)} passes, {s} m/cell)",
        "origin_offset": [0.0, 0.0],
        "gate_yaw_offset": 0.0,
        "gate_usd_path": a.gate_usd,
        "gate_size": 0.75,
        "gate_inner_half_width": 0.75, "gate_inner_half_height": 0.75,
        "gate_outer_half_width": 1.35, "gate_outer_half_height": 1.35,
        # airborne at reset: the env terminates below 0.3 m (mdp.below_floor), and the Q2 policies
        # start from a pad 0.84 m up -- 1.0 m keeps the start clear of the floor and under the opening
        "robot_init_pos": [round(sx, 3), round(sy, 3), 1.0],
        "robot_init_yaw_deg": src["start_position"]["heading_deg"],
        "episode_length_s": 45,
        "gates": out_gates,
        "obstacles": obstacles,
    }
    with open(a.out, "w") as f:
        f.write(header); yaml.safe_dump(doc, f, sort_keys=False, default_flow_style=None)
    print(f"wrote {a.out}: {len(out_gates)} passes, x {min(xs):.1f}..{max(xs):.1f} m, y {min(ys):.1f}..{max(ys):.1f} m, start ({sx:.1f},{sy:.1f})")
    for k, g in out_gates.items():
        print(f"  {k:>2} {g['id']:>3} pos {g['pos']} yaw {math.degrees(g['yaw']):7.1f} deg{'  (stacked)' if g.get('stacked') else ''}{'  (virtual)' if g.get('virtual') else ''}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
