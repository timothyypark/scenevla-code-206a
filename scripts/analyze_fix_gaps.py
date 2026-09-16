"""How long does the live pilot go without a gate fix, and where? Reads --live_fix_dump captures."""
import sys

import numpy as np

for path in sys.argv[1:]:
    d = np.load(path)
    t, env = d["frame_t"].astype(np.float64), d["frame_env"].astype(int)
    gate_at = {}
    for e, tt, g in zip(d["det_env"].astype(int), d["det_t"].astype(np.float64), d["det_gate"].astype(int)):
        gate_at[(e, round(tt, 3))] = g
    trans, within, all_gaps, span, covered = {}, {}, [], 0.0, 0.0
    for j in np.unique(env):
        tj = np.sort(t[env == j])
        if len(tj) < 2:
            continue
        gj = [gate_at.get((j, round(x, 3)), -1) for x in tj]
        dt = np.diff(tj)
        all_gaps += list(dt)
        span += tj[-1] - tj[0]
        covered += float(np.minimum(dt, 0.1).sum())
        for a in range(len(dt)):
            (trans if gj[a + 1] != gj[a] else within).setdefault((gj[a], gj[a + 1]), []).append(dt[a])
    ga = np.array(all_gaps)
    print(f"== {path.split('/')[-1]}: {len(t)} fixes, {len(np.unique(env))} drones; gaps p50 {np.median(ga):.3f} s p90 {np.percentile(ga, 90):.2f} s "
          f"max {ga.max():.1f} s; time in gaps > 1 s {ga[ga > 1].sum() / max(span, 1e-6):.0%} of the fix span")
    print("  blind spell from the last fix of gate a to the first fix of gate b (median / max s, n):")
    print("   " + " | ".join(f"{a}->{b} {np.median(v):.1f}/{max(v):.1f} ({len(v)})" for (a, b), v in sorted(trans.items())))
    print("  longest dropout while fixing the same gate (max s):")
    print("   " + " | ".join(f"{a} {max(v):.1f}" for (a, _), v in sorted(within.items())))
