"""Estimate-error timeline of every failed drone (from --failure_map + --est_log): the 10 s before it ended."""
import json
import sys

import numpy as np

d = np.load(sys.argv[1])
fm = json.load(open(sys.argv[2]))
t, live, pos, e_p, tgt, fix, wait = d["t"], d["live"], d["pos"], d["e_p"], d["tgt"].astype(int), d["fix"], d["wait"]
gpos = d["gpos"]
for r in fm["records"]:
    if r["gates"] >= fm["num_gates"]:
        continue
    e, k, tend = r["env"], r["target"], r["t_s"]
    print(f"-- drone {e} {r['cause']} at t {tend} target {k} pos {r['pos']}")
    m = (t[:, e] > tend - 10) & (t[:, e] <= tend + 0.05) & live[:, e]
    for i in np.where(m)[0][::4]:
        c = gpos[min(tgt[i, e], len(gpos) - 1)]
        print(f"   t {t[i, e]:6.1f} tgt {tgt[i, e]:2d} pos ({pos[i, e, 0]:+6.2f},{pos[i, e, 1]:+6.2f},{pos[i, e, 2]:5.2f}) dist {np.linalg.norm(pos[i, e] - c):5.2f} "
              f"e_p ({e_p[i, e, 0]:+.2f},{e_p[i, e, 1]:+.2f},{e_p[i, e, 2]:+.2f}) fixes {int(fix[max(0, i - 4):i + 1, e].sum())} wait {wait[i, e]:.2f}")
