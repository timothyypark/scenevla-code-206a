"""Estimate error at each gate passage, from an eval_pilot --est_log capture (10 Hz, every drone).

For every drone and target gate: where the TRUE path crossed the gate's plane (lateral / vertical offset from the
opening centre), the estimate error there, and the time since the last fix. Gates whose passage errors are large are
where the estimator, not the controller, loses drones. Failed drones get a timeline around the gate they missed."""
import sys

import numpy as np

d = np.load(sys.argv[1])
t, live, pos, e_p, tgt, fix = d["t"], d["live"], d["pos"], d["e_p"], d["tgt"].astype(int), d["fix"]
gpos, gn = d["gpos"], d["gn"]
T, N = live.shape
ng = len(gpos)
rows = {k: [] for k in range(ng)}
missed = {}
for e in range(N):
    last_fix = -1e9
    for i in range(1, T):
        if fix[i, e]:
            last_fix = t[i, e]
        if not live[i, e] or not live[i - 1, e]:
            continue
        k = tgt[i - 1, e]
        if k >= ng:
            continue
        c, n = gpos[k], gn[k]
        s0, s1 = float((pos[i - 1, e] - c) @ n), float((pos[i, e] - c) @ n)
        if s0 < 0 <= s1:
            a = -s0 / max(s1 - s0, 1e-9)
            p = pos[i - 1, e] + a * (pos[i, e] - pos[i - 1, e])
            lat = float((p - c) @ np.array([-n[1], n[0], 0.0]))
            vert = float(p[2] - c[2])
            credited = tgt[i, e] != k or (i + 1 < T and tgt[min(i + 1, T - 1), e] != k)
            rows[k].append((e, lat, vert, np.linalg.norm(e_p[i, e]), t[i, e] - last_fix, credited))
            if not credited and abs(lat) < 3 and abs(vert) < 3:
                missed.setdefault(e, []).append((k, t[i, e], lat, vert))
print(f"{N} drones, {T} rows")
print("gate  n  |lat| p50/p90/max  |vert| p90   |e_p| p50/p90/max   since-fix p50/p90 s   uncredited")
for k in range(ng):
    r = rows[k]
    if not r:
        continue
    lat = np.abs([x[1] for x in r]); vert = np.abs([x[2] for x in r]); ep = np.array([x[3] for x in r])
    sf = np.array([x[4] for x in r]); unc = sum(1 for x in r if not x[5])
    print(f"{k:4d} {len(r):3d}  {np.median(lat):.2f}/{np.percentile(lat, 90):.2f}/{lat.max():.2f}   {np.percentile(vert, 90):.2f}"
          f"      {np.median(ep):.2f}/{np.percentile(ep, 90):.2f}/{ep.max():.2f}      {np.median(sf):5.1f}/{np.percentile(sf, 90):5.1f}     {unc}")
for e, ev in missed.items():
    for k, tm, lat, vert in ev[:2]:
        print(f"-- drone {e} crossed gate {k} plane uncredited at t {tm:.1f} s, lateral {lat:+.2f} vertical {vert:+.2f}")
        m = (t[:, e] > tm - 8) & (t[:, e] < tm + 1) & live[:, e]
        for i in np.where(m)[0][::5]:
            c = gpos[k]
            print(f"   t {t[i, e]:6.1f} tgt {tgt[i, e]:2d} dist {np.linalg.norm(pos[i, e] - c):5.2f} e_p ({e_p[i, e, 0]:+.2f},{e_p[i, e, 1]:+.2f},"
                  f"{e_p[i, e, 2]:+.2f}) fix {int(fix[max(0, i - 4):i + 1, e].any())}")
