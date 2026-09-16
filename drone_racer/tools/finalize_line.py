#!/usr/bin/env python3
"""Turn an optimizer line into shadow gates: apex position + a facing that keeps the previous
gate's whole opening on the approach side (a gate faced along the line tangent can cut through
the opening the drone just came out of, which strands or kills it: E55)."""
import json, math, sys
import numpy as np
import yaml

src, track_yaml_for_gates, out = sys.argv[1], sys.argv[2], sys.argv[3]
L = json.load(open(src))
pts = np.array(L["line"])[:, :4]; K = len(L["knots"]); SEG = len(pts) // K
g0 = np.array(L["knots"][0]["p"]); g3 = np.array(L["knots"][5]["p"])
T = yaml.safe_load(open(track_yaml_for_gates))
gates = {T["gates"][k]["id"]: T["gates"][k] for k in T["gates"]}

def heading(i):
    a, b = pts[max(i - 1, 0)], pts[min(i + 1, len(pts) - 1)]
    return math.atan2(b[1] - a[1], b[0] - a[0])

span0 = np.arange(0, 2 * SEG); i0 = int(span0[np.argmin(pts[span0, 1])])          # G0 turn apex: farthest south
span3 = np.arange(5 * SEG, 7 * SEG); hs = np.unwrap([heading(i) for i in span3])  # G3 hook: half the heading change
i3 = int(span3[np.argmin(np.abs(hs - (hs[0] + 0.5 * (hs[-1] - hs[0]))))])

def opening_corners(g, half=0.75):
    c = np.array(g["pos"], float) + [0, 0, 1.35]; lat = np.array([-math.sin(g["yaw"]), math.cos(g["yaw"]), 0])
    return np.array([c + a * half * lat + [0, 0, b * half] for a in (-1, 1) for b in (-1, 1)])

shadows = []
for sid, i, gate, prev_id, j0, j1 in (("S0", i0, g0, "G0", 0, 2 * SEG), ("S3", i3, g3, "G3", 5 * SEG, 7 * SEG)):
    c = np.array([pts[i][0], pts[i][1], max(pts[i][2], 1.35)])
    d = pts[min(i + 1, len(pts) - 1)][:3] - pts[i - 1][:3]
    best = None
    for ydeg in range(-180, 181, 5):
        n = np.array([math.cos(math.radians(ydeg)), math.sin(math.radians(ydeg)), 0])
        fwd = float(d @ n / np.linalg.norm(d))
        if fwd < 0.15:      # a near-vertical apex (a wide, looping turnaround) has little horizontal motion
            continue
        prev_open = float(((opening_corners(gates[prev_id]) - c) @ n).max())   # want < 0
        approach = float(((pts[j0:i, :3] - c) @ n).max())                      # want < 0
        score = min(-prev_open, -approach) + 0.5 * fwd
        if best is None or score > best[0]:
            best = (score, ydeg, prev_open, approach, fwd)
    assert best is not None, sid
    _, ydeg, prev_open, approach, fwd = best
    shadows.append({"id": sid, "x": round(float(c[0]), 3), "y": round(float(c[1]), 3), "z_centre": round(float(c[2]), 3),
                    "yaw": round(math.radians(ydeg), 4), "yaw_line_tangent": round(heading(i), 4),
                    "dist_from_gate_m": round(float(np.hypot(c[0] - gate[0], c[1] - gate[1])), 2),
                    "speed_mps": round(float(pts[i][3]), 2), "line_index": i,
                    "clearance_prev_opening_m": round(-prev_open, 2)})
    print(f"{sid}: ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}) facing {ydeg} deg (tangent {math.degrees(heading(i)):.0f}), "
          f"{shadows[-1]['dist_from_gate_m']:.2f} m from {prev_id}, {pts[i][3]:.1f} m/s, prev-opening clearance {-prev_open:.2f} m")
L["optimizer_free_knots"] = L["shadows"]; L["shadows"] = shadows
json.dump(L, open(out, "w")); print("wrote", out)
