"""Fix error of the stacked G0 gates and the other gates by range, from --live_fix_dump captures."""
import sys

import numpy as np

bins = [(1.5, 2.5), (2.5, 3.5), (3.5, 4.5), (4.5, 5.5), (5.5, 6.0), (6.0, 7.0), (7.0, 8.5)]
groups = {"G0 lower (1,12,23)": [1, 12, 23], "G0 upper (2,13)": [2, 13], "other gates": None}
for path in sys.argv[1:]:
    d = np.load(path)
    e = np.linalg.norm(d["det_err_lag"][:, 0], axis=1)
    r = d["det_range"]
    g = d["det_gate"].astype(int)
    print(f"== {path.split('/')[-1]}")
    for name, ids in groups.items():
        gm = np.isin(g, ids) if ids is not None else ~np.isin(g, [1, 2, 12, 13, 23])
        cells = []
        for lo, hi in bins:
            m = gm & (r >= lo) & (r < hi)
            med = float(np.median(e[m])) if m.any() else float("nan")
            p90 = float(np.percentile(e[m], 90)) if m.any() else float("nan")
            cells.append(f"{lo:.1f}-{hi:.1f} n{int(m.sum()):4d} {med:.2f}/{p90:.2f}")
        print(f"  {name:19s} " + " | ".join(cells))
