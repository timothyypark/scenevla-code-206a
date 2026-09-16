"""Fix error of live detections by gate and PnP reprojection bin, from an eval_pilot --live_fix_dump capture: is a soft
reprojection gate safe, and where do the worst single-frame errors come from?"""
import sys

import numpy as np

d = np.load(sys.argv[1])
g, rp, rg, sc = d["det_gate"].astype(int), d["det_reproj"], d["det_range"], d["det_score"]
err = np.linalg.norm(d["det_err_lag"][:, 0], axis=1)
bins = ((0, 3), (3, 6), (6, 10), (10, 20), (20, 999))
print(f"{len(g)} associated detections; err p50 {np.nanmedian(err):.3f} p99 {np.nanpercentile(err, 99):.2f} max {np.nanmax(err):.2f}")
print("gate   n   " + " | ".join(f"rp {a}-{b}: n p50/p90/max" for a, b in bins))
for G in sorted(set(g)):
    m = g == G
    cells = []
    for a, b in bins:
        mm = m & (rp >= a) & (rp < b)
        cells.append(f"{mm.sum():4d} {np.median(err[mm]):.2f}/{np.percentile(err[mm], 90):.2f}/{err[mm].max():.2f}" if mm.sum() else f"{0:4d}   -   ")
    print(f"{G:4d} {m.sum():4d}  " + " | ".join(cells))
worst = np.argsort(-np.nan_to_num(err))[:12]
print("worst single detections: gate reproj score range err")
for i in worst:
    print(f"  {g[i]:3d} {rp[i]:6.1f} {sc[i]:5.2f} {rg[i]:5.1f} {err[i]:5.2f}")
