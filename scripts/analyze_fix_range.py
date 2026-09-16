"""Live-fix error by estimated range bin (all / hard-reprojection only / without G8), from a --live_fix_dump capture."""
import sys

import numpy as np

d = np.load(sys.argv[1])
g, rp, rg = d["det_gate"].astype(int), d["det_reproj"], d["det_range"]
err = np.linalg.norm(d["det_err_lag"][:, 0], axis=1)
excl = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else []
hard = rp <= 3
for name, m0 in (("all", np.ones_like(hard)), ("hard<=3px", hard), (f"hard, gates {excl} excluded", hard & ~np.isin(g, excl))):
    print(name)
    for lo, hi in ((0, 3), (3, 4), (4, 5), (5, 5.5), (5.5, 6.1)):
        m = m0 & (rg >= lo) & (rg < hi)
        if m.sum():
            print(f"  range {lo:.1f}-{hi:.1f} n {m.sum():5d} err p50 {np.median(err[m]):.3f} p90 {np.percentile(err[m], 90):.3f} "
                  f"p99 {np.percentile(err[m], 99):.3f} max {err[m].max():.2f}  >0.4 m: {(err[m] > 0.4).sum()}")
