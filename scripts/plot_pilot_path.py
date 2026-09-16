#!/usr/bin/env python3
"""Plot the pilot's planned path over the gates: top view of lap 1 and a side view of the double gate. No Isaac,
no GPU - numpy + matplotlib only, so it runs on any laptop.

    python scripts/plot_pilot_path.py [drone_racer/tracks/aigp_costa_mesa_2lap_splits.yaml] [out.png]

The path comes from scripts/replay_view.py with the same path settings as scripts/run_pilot_costa_mesa.sh.
"""
import json
import math
import os
import re
import subprocess
import sys
import tempfile

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
track = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "drone_racer", "tracks", "aigp_costa_mesa_2lap_splits.yaml")
out = sys.argv[2] if len(sys.argv) > 2 else "pilot_path.png"
with tempfile.TemporaryDirectory() as tmp:
    rail = os.path.join(tmp, "path.json")
    subprocess.run([sys.executable, os.path.join(here, "replay_view.py"), track, "--level_turn_m", "3", "--level_climb_k", "1",
                    "--turn_out_m", "3.5", "--turn_z_frac", "1.0", "--rail_out", rail, "--rail_cruise", "2.8",
                    "--rail_gate_speed", "2.5", "--rail_acc", "1.5", "--rail_acc_lat", "2.0", "--rail_tilt_max_deg", "35"],
                   check=True, stdout=subprocess.DEVNULL)
    r = json.load(open(rail))
P, ng, npad = np.array(r["p_enu"]), np.array(r["next_gate"]), len(r["pad_idx"])
txt = open(track).read().split("\ngates:")[1].split("\nobstacles:")[0]
G = [(float(m[1]), float(m[2]), float(m[3]), float(m[4]), m[5], "virtual: true" in (m[6] or ""))
     for m in re.finditer(r"  '\d+':\n    pos:\n    - (\S+)\n    - (\S+)\n    - (\S+)\n    yaw: (\S+)\n    id: (\S+)((?:\n    [^\n]*)*)", txt)]
names = [g[4] for g in G]
lap_end = names.index("FINISH") if "FINISH" in names else len(names) // 2
lap1 = P[npad:][ng[npad:] <= lap_end]
fig, ax = plt.subplots(1, 2, figsize=(15, 7.5), gridspec_kw={"width_ratios": [1.45, 1]})
a = ax[0]
a.plot(lap1[:, 0], lap1[:, 1], color="#1f6fb2", lw=2, label="pilot path, lap 1")
seen = set()
for x, y, z, yw, name, virt in G:
    if name in seen:
        continue
    seen.add(name)
    if virt:
        a.plot(x, y, "x", color="gray")
        a.annotate(name, (x, y), fontsize=8, color="gray", xytext=(4, 4), textcoords="offset points")
        continue
    t = np.array([-math.sin(yw), math.cos(yw)])
    e = np.stack([np.array([x, y]) - 1.35 * t, np.array([x, y]) + 1.35 * t])
    a.plot(e[:, 0], e[:, 1], color="#d9480f", lw=4)
    a.annotate("", xy=(x + 2.2 * math.cos(yw), y + 2.2 * math.sin(yw)), xytext=(x, y),
               arrowprops=dict(arrowstyle="-|>", color="#d9480f", lw=2))
    label, off = {"G9-upper": ("G9 upper (arrow down)", (10, -30)), "G9": ("G9 lower (arrow up)", (10, 14))}.get(name, (name, (8, 6)))
    a.annotate(label, (x, y), fontsize=10, weight="bold", xytext=off, textcoords="offset points")
a.set_aspect("equal"); a.grid(alpha=0.3); a.set_xlabel("x east (m)"); a.set_ylabel("y north (m)")
a.set_title("Top view: gates (bar = frame, arrow = pass direction) and the pilot's path"); a.legend(loc="lower left")
b = ax[1]
if "G9-upper" in names and "G9" in names:
    i_up, i_lo = names.index("G9-upper"), names.index("G9")
    seg = P[npad:][(ng[npad:] >= i_up - 1) & (ng[npad:] <= i_lo + 1)]
    b.plot(seg[:, 1], seg[:, 2], color="#1f6fb2", lw=2)
    gy = G[i_lo][1]
    for zc, lab in ((G[i_up][2] + 1.35, "G9 upper opening"), (G[i_lo][2] + 1.35, "G9 lower opening")):
        b.add_patch(plt.Rectangle((gy - 0.05, zc - 0.75), 0.1, 1.5, color="#d9480f"))
        b.annotate(lab, (gy + 0.15, zc), fontsize=9)
    for k in range(0, len(seg) - 1, 12):
        b.annotate("", xy=(seg[k + 1, 1], seg[k + 1, 2]), xytext=(seg[k, 1], seg[k, 2]),
                   arrowprops=dict(arrowstyle="->", color="#1f6fb2"))
    b.set_xlabel("y north (m)"); b.set_ylabel("height (m)"); b.grid(alpha=0.3); b.invert_xaxis(); b.set_ylim(0, 6)
    b.set_title("Side view of the double gate")
plt.tight_layout(); plt.savefig(out, dpi=110)
print(f"path {len(P) - npad} samples -> {out}")
