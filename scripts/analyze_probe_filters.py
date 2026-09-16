"""Which real detections give bad PnP position fixes? Reads PnP probe raw captures (<out>_raw.npz).

Run: vendor/env_isaaclab5/bin/python analyze_probe_filters.py file_raw.npz [...]
pos is the true gate centre relative to the drone root in the optical frame; err is PnP tvec minus pos.
"""
import sys

import numpy as np

W, H = 640.0, 360.0


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def row(name, m, e, esq):
    n = int(m.sum())
    if n == 0:
        print(f"  {name:34s} n 0")
        return
    print(f"  {name:34s} n {n:6d}  ippe med {pct(e[m], 50):.3f} p75 {pct(e[m], 75):.3f} p90 {pct(e[m], 90):.3f}"
          f"  | sqpnp med {pct(esq[m], 50):.3f} p90 {pct(esq[m], 90):.3f}")


for path in sys.argv[1:]:
    d = np.load(path)
    pos, err, esq_v = d["pos"], d["err_ippe"], d["err_sqpnp"]
    cd, ct, rep = d["corners_det"], d["corners_true"], d["reproj"]
    rng = np.linalg.norm(pos, axis=-1)
    e = np.linalg.norm(err, axis=-1)
    esq = np.linalg.norm(np.nan_to_num(esq_v, nan=9.9), axis=-1)
    margin = np.minimum.reduce([cd[..., 0].min(-1), cd[..., 1].min(-1), W - cd[..., 0].max(-1), H - cd[..., 1].max(-1)])
    edge = np.linalg.norm(np.roll(cd, -1, axis=1) - cd, axis=-1).mean(-1)
    ratio = np.sqrt(np.mean(np.sum((ct - cd) ** 2, axis=-1), axis=-1)) / np.maximum(edge, 1e-6)
    cpx = np.linalg.norm(ct - cd, axis=-1).mean(-1)
    bearing = np.degrees(np.arctan2(np.hypot(pos[:, 0], pos[:, 1]), np.abs(pos[:, 2])))
    # the same (env, time) with a lower gate index detected -> this detection is not the nearest gate in view
    key = d["env"].astype(np.int64) * 1_000_000 + np.round(d["t"] * 1000).astype(np.int64)
    first = {}
    for kk, g in zip(key, d["gate"]):
        first[kk] = min(first.get(kk, 1e9), g)
    is_first = np.array([g == first[kk] for kk, g in zip(key, d["gate"])])
    print(f"\n== {path}: {len(e)} matched detections")
    print("  by true range (all):")
    for lo, hi in ((0, 1.5), (1.5, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 8), (8, 60)):
        m = (rng >= lo) & (rng < hi)
        if m.sum():
            mb = err[m].mean(0)
            print(f"   {lo:4.1f}-{hi:<4.1f} n {int(m.sum()):6d} med {pct(e[m], 50):.3f} p90 {pct(e[m], 90):.3f} sq med {pct(esq[m], 50):.3f}"
                  f" | mean err xyz ({mb[0]:+.3f} {mb[1]:+.3f} {mb[2]:+.3f}) | corner px med {pct(cpx[m], 50):.1f}"
                  f" reproj med {pct(rep[m], 50):.2f} margin<10px {float((margin[m] < 10).mean()):.2f} ratio>0.35 {float((ratio[m] > 0.35).mean()):.2f}")
    base = rng <= 6.0
    print("  filters within 6 m:")
    row("all", base, e, esq)
    row("ratio <= 0.35 (truth projection)", base & (ratio <= 0.35), e, esq)
    row("range >= 1.5", base & (rng >= 1.5), e, esq)
    row("range >= 2.5", base & (rng >= 2.5), e, esq)
    row("margin >= 10 px", base & (margin >= 10), e, esq)
    row("margin >= 25 px", base & (margin >= 25), e, esq)
    row("reproj <= 3 px", base & (rep <= 3), e, esq)
    row("reproj <= 1.5 px", base & (rep <= 1.5), e, esq)
    row("bearing <= 25 deg", base & (bearing <= 25), e, esq)
    row("nearest detected gate only", base & is_first, e, esq)
    row("edge >= 40 px", base & (edge >= 40), e, esq)
    q = base & (rng >= 1.5) & (margin >= 10) & (rep <= 3)
    row("r>=1.5 & margin>=10 & reproj<=3", q, e, esq)
    row("  + ratio <= 0.35", q & (ratio <= 0.35), e, esq)
    q2 = base & (rng >= 2.5) & (margin >= 25) & (rep <= 1.5)
    row("r>=2.5 & margin>=25 & reproj<=1.5", q2, e, esq)
    row("r in 2.5-8 & margin>=25 & reproj<=1.5", (rng >= 2.5) & (rng <= 8) & (margin >= 25) & (rep <= 1.5), e, esq)
    # which single feature separates the bad (> 0.5 m) fixes within 6 m?
    bad = base & (e > 0.5)
    print(f"  bad (>0.5 m) within 6 m: {int(bad.sum())} of {int(base.sum())}; median of bad vs good:"
          f" range {pct(rng[bad], 50):.2f}/{pct(rng[base & ~bad], 50):.2f} margin {pct(margin[bad], 50):.0f}/{pct(margin[base & ~bad], 50):.0f}"
          f" reproj {pct(rep[bad], 50):.2f}/{pct(rep[base & ~bad], 50):.2f} bearing {pct(bearing[bad], 50):.0f}/{pct(bearing[base & ~bad], 50):.0f}"
          f" edge {pct(edge[bad], 50):.0f}/{pct(edge[base & ~bad], 50):.0f} corner px {pct(cpx[bad], 50):.1f}/{pct(cpx[base & ~bad], 50):.1f}")
