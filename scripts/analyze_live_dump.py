"""Where does the live gate-fix error come from? Reads eval_pilot.py --live_fix_dump captures.

Run: vendor/env_isaaclab5/bin/python analyze_live_dump.py run.dump.npz [...]
det_err_lag[:, L] is one detection's drone-position error when the frame is solved against the pose L simulation steps
before the fix tick; det_tvec / det_tvec_true are the PnP and true gate centre in the optical frame (true camera, mount
offset included), so |tvec - tvec_true| should equal |err_lag0| if the frame math is right.
"""
import sys

import numpy as np


def q(x, p):
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if len(x) else float("nan")


def line(name, m, e):
    n = int(m.sum())
    if n == 0:
        return f"  {name:30s} n     0"
    return f"  {name:30s} n {n:6d} med {q(e[m], 50):.3f} p75 {q(e[m], 75):.3f} p90 {q(e[m], 90):.3f}"


for path in sys.argv[1:]:
    d = np.load(path)
    n = len(d["det_env"])
    print(f"\n== {path}: {n} associated detections, {len(d['frame_env'])} fixes")
    if n == 0:
        continue
    lag = d["det_err_lag"]                                      # (n, 4, 3)
    el = np.linalg.norm(lag, axis=-1)                           # (n, 4)
    eopt = d["det_tvec"] - d["det_tvec_true"]
    eo = np.linalg.norm(eopt, axis=-1)
    rng, om, sp = d["det_range"], d["det_omega"], d["det_speed"]
    fe = np.linalg.norm(d["frame_err"], axis=-1) if len(d["frame_err"]) else np.zeros(0)
    print(f"  fix error (frame mean) med {q(fe, 50):.3f} p90 {q(fe, 90):.3f}")
    print(f"  frame-math check: median | |tvec-tvec_true| - |err_lag0| | = {q(np.abs(eo - el[:, 0]), 50):.4f} m (0 if consistent)")
    for L in range(4):
        mv = np.nanmean(lag[:, L], axis=0)
        print(f"  pose lag {L} steps: err med {q(el[:, L], 50):.3f} p90 {q(el[:, L], 90):.3f}  mean world err ({mv[0]:+.3f} {mv[1]:+.3f} {mv[2]:+.3f})")
    mo = eopt.mean(0)
    print(f"  optical-frame err (x right, y down, z fwd) mean ({mo[0]:+.3f} {mo[1]:+.3f} {mo[2]:+.3f})  med |.| {q(eo, 50):.3f}")
    print("  by range (lag 0 | lag 1 | lag 2 medians, optical mean err):")
    for lo, hi in ((0, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 4.5), (4.5, 6), (6, 9)):
        m = (rng >= lo) & (rng < hi)
        if m.sum():
            mo = eopt[m].mean(0)
            print(f"   {lo:3.1f}-{hi:<3.1f} n {int(m.sum()):5d}  {q(el[m, 0], 50):.3f} | {q(el[m, 1], 50):.3f} | {q(el[m, 2], 50):.3f}"
                  f"  opt mean ({mo[0]:+.3f} {mo[1]:+.3f} {mo[2]:+.3f})  margin<10 {float((d['det_margin'][m] < 10).mean()):.2f}"
                  f" reproj med {q(d['det_reproj'][m], 50):.2f}")
    print("  by body rate |omega| rad/s (lag 0 | 1 | 2 | 3 medians):")
    for lo, hi in ((0, 0.3), (0.3, 1), (1, 2), (2, 4), (4, 99)):
        m = (om >= lo) & (om < hi)
        if m.sum():
            print(f"   {lo:3.1f}-{hi:<4.1f} n {int(m.sum()):5d}  " + " | ".join(f"{q(el[m, L], 50):.3f}" for L in range(4)))
    print("  by speed m/s (lag 0 | 1 | 2 medians):")
    for lo, hi in ((0, 0.3), (0.3, 0.8), (0.8, 1.5), (1.5, 9)):
        m = (sp >= lo) & (sp < hi)
        if m.sum():
            print(f"   {lo:3.1f}-{hi:<3.1f} n {int(m.sum()):5d}  " + " | ".join(f"{q(el[m, L], 50):.3f}" for L in range(3)))
    e0 = el[:, 0]
    allm = np.ones(n, bool)
    print("  filters (lag 0):")
    for name, m in (("all", allm), ("k == 0 (target gate)", d["det_k"] == 0), ("k >= 1", d["det_k"] >= 1),
                    ("margin >= 10 px", d["det_margin"] >= 10), ("margin >= 25 px", d["det_margin"] >= 25),
                    ("reproj <= 3 px", d["det_reproj"] <= 3), ("reproj <= 1.5 px", d["det_reproj"] <= 1.5),
                    ("range >= 1.5", rng >= 1.5), ("range 2.5-6", (rng >= 2.5) & (rng <= 6)),
                    ("score <= 0.15", d["det_score"] <= 0.15), ("|omega| < 1", om < 1),
                    ("margin>=10 & reproj<=3", (d["det_margin"] >= 10) & (d["det_reproj"] <= 3)),
                    ("  + range 2.5-6", (d["det_margin"] >= 10) & (d["det_reproj"] <= 3) & (rng >= 2.5) & (rng <= 6))):
        print(line(name, m, e0))
    bad = e0 > 0.5
    good = ~bad
    print(f"  bad (>0.5 m) {int(bad.sum())} of {n}: median bad/good range {q(rng[bad], 50):.2f}/{q(rng[good], 50):.2f}"
          f" margin {q(d['det_margin'][bad], 50):.0f}/{q(d['det_margin'][good], 50):.0f} reproj {q(d['det_reproj'][bad], 50):.2f}/{q(d['det_reproj'][good], 50):.2f}"
          f" omega {q(om[bad], 50):.2f}/{q(om[good], 50):.2f} score {q(d['det_score'][bad], 50):.2f}/{q(d['det_score'][good], 50):.2f}"
          f" k0 {float((d['det_k'][bad] == 0).mean()):.2f}/{float((d['det_k'][good] == 0).mean()):.2f}")
