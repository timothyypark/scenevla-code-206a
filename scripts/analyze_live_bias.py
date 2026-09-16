"""Is the live gate-fix error a systematic bias? Reads eval_pilot.py --live_fix_dump captures.

Run: vendor/env_isaaclab5/bin/python analyze_live_bias.py track.yaml fit.dump.npz [test.dump.npz ...]
Optical frame: x right, y down, z forward. The PnP result tvec against the true gate centre tvec_true is split into an
image-plane offset of the gate centre (px), a range scale (|tvec| / |tvec_true|) and the rest. A correction (median
pixel offset + median scale) is fitted on the first capture and applied to every capture listed.
"""
import sys

import numpy as np
import yaml

FX = FY = 320.0 / np.tan(np.radians(75.0) / 2.0)


def q(x, p):
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if len(x) else float("nan")


def split(d):
    tv, tt = d["det_tvec"].astype(np.float64), d["det_tvec_true"].astype(np.float64)
    du = FX * (tv[:, 0] / tv[:, 2] - tt[:, 0] / tt[:, 2])
    dv = FY * (tv[:, 1] / tv[:, 2] - tt[:, 1] / tt[:, 2])
    scale = np.linalg.norm(tv, axis=1) / np.linalg.norm(tt, axis=1)
    return tv, tt, du, dv, scale


def correct(tv, du0, dv0, s0):
    """Shift the gate centre's image position by (-du0, -dv0) px and divide the range by s0."""
    u = tv[:, 0] / tv[:, 2] - du0 / FX
    v = tv[:, 1] / tv[:, 2] - dv0 / FY
    ray = np.stack([u, v, np.ones_like(u)], 1)
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    return ray * (np.linalg.norm(tv, axis=1) / s0)[:, None]


track = yaml.safe_load(open(sys.argv[1]))
gates = [track["gates"][k] for k in sorted(track["gates"], key=lambda s: int(s))]
names = [g.get("id", "?") for g in gates]
fit = np.load(sys.argv[2])
_, _, du_f, dv_f, s_f = split(fit)
k0 = fit["det_k"] == 0
cal = {"all": (np.median(du_f), np.median(dv_f), np.median(s_f)),
       "target": (np.median(du_f[k0]), np.median(dv_f[k0]), np.median(s_f[k0]))}
print(f"fit on {sys.argv[2]}: all detections du {cal['all'][0]:+.2f} px dv {cal['all'][1]:+.2f} px scale {cal['all'][2]:.4f};"
      f" target gate du {cal['target'][0]:+.2f} dv {cal['target'][1]:+.2f} scale {cal['target'][2]:.4f}")

for path in sys.argv[2:]:
    d = np.load(path)
    tv, tt, du, dv, sc = split(d)
    k = d["det_k"]
    e = np.linalg.norm(tv - tt, axis=1)
    rng = np.linalg.norm(tt, axis=1)
    print(f"\n== {path}: n {len(e)}")
    for name, m in (("all", np.ones(len(e), bool)), ("target k=0", k == 0), ("k=1", k == 1), ("k=2", k == 2)):
        if m.sum() == 0:
            continue
        # least squares err = a * tvec_true + b per axis: a is a scale error, b a constant offset in metres
        A = np.column_stack([rng[m], np.ones(m.sum())])
        cx = np.linalg.lstsq(A, (tv - tt)[m, 0], rcond=None)[0]
        cz = np.linalg.lstsq(A, (tv - tt)[m, 2], rcond=None)[0]
        print(f"  {name:10s} n {int(m.sum()):5d} |err| med {q(e[m], 50):.3f} p90 {q(e[m], 90):.3f} | du med {q(du[m], 50):+6.2f} px"
              f" (p10 {q(du[m], 10):+6.2f} p90 {q(du[m], 90):+6.2f}) dv med {q(dv[m], 50):+6.2f} | scale med {q(sc[m], 50):.4f}"
              f" (p10 {q(sc[m], 10):.4f} p90 {q(sc[m], 90):.4f}) | x err = {cx[0]:+.4f}*range {cx[1]:+.3f}  z err = {cz[0]:+.4f}*range {cz[1]:+.3f}")
    for cname, (du0, dv0, s0) in cal.items():
        tc = correct(tv, du0, dv0, s0)
        ec = np.linalg.norm(tc - tt, axis=1)
        print(f"  corrected with '{cname}' fit: |err| med {q(ec, 50):.3f} p75 {q(ec, 75):.3f} p90 {q(ec, 90):.3f}"
              f" | target {q(ec[k == 0], 50):.3f}/{q(ec[k == 0], 90):.3f} | k>=1 {q(ec[k >= 1], 50):.3f}/{q(ec[k >= 1], 90):.3f}")
    print("  per gate (index id: n, |err| med, du med px, dv med px, scale med, share seen as target):")
    g = d["det_gate"].astype(int)
    for gi in np.unique(g):
        m = g == gi
        print(f"   {gi:2d} {names[gi] if gi < len(names) else '?':10s} n {int(m.sum()):4d} err {q(e[m], 50):.3f} du {q(du[m], 50):+6.2f}"
              f" dv {q(dv[m], 50):+6.2f} scale {q(sc[m], 50):.4f} k0 {float((k[m] == 0).mean()):.2f} range {q(rng[m], 50):.1f}")
