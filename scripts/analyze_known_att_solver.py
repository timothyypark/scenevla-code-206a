"""Offline: position fixes from real detections with the attitude known (IMU) and corner subsets, vs IPPE PnP.

Reads eval_pilot.py --live_fix_dump captures that carry det_corners / det_kp_world / det_R_wb / det_cam_true.
The body->optical rotation is recovered from the capture itself (Procrustes on the true gate-centre vectors), so the
camera tilt of the run does not need to be known. Corner pairing uses the true projection (analysis only).
"""
import itertools
import sys

import numpy as np

FX = FY = 320.0 / np.tan(np.radians(37.5))
CX, CY = 320.0, 180.0
rng = np.random.default_rng(0)


def proj(M, X, c):
    p = (M @ (X - c).T).T
    return np.stack([FX * p[:, 0] / p[:, 2] + CX, FY * p[:, 1] / p[:, 2] + CY], 1)


def solve(M, X, uv):
    A, b = [], []
    for Xi, (u, v) in zip(X, uv):
        au = (u - CX) * M[2] - FX * M[0]
        av = (v - CY) * M[2] - FY * M[1]
        A += [au, av]
        b += [au @ Xi, av @ Xi]
    return np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]


def small_rot(sig_deg):
    w = np.radians(sig_deg) * rng.standard_normal(3)
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


for path in sys.argv[1:]:
    d = np.load(path)
    if "det_corners" not in d.files or len(d["det_env"]) == 0:
        print(f"== {path.split('/')[-1]}: no corner fields, skipped")
        continue
    C = d["det_corners"].astype(np.float64)
    KP = d["det_kp_world"].astype(np.float64)
    R = d["det_R_wb"].astype(np.float64).reshape(-1, 3, 3)
    cam = d["det_cam_true"].astype(np.float64)
    tt = d["det_tvec_true"].astype(np.float64)
    gate = d["det_gate"].astype(int)
    n = len(C)
    centre = KP.mean(1)
    body = np.einsum("nji,nj->ni", R, centre - cam)          # R_wb^T (centre - cam)
    H = body.T @ tt
    U, _, Vt = np.linalg.svd(H)
    Q = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    resid_q = np.median(np.linalg.norm((Q @ body.T).T - tt, axis=1))
    names = ["ippe", "att4", "bottom2", "top2", "best3", "robust", "att4_noise", "bottom2_noise", "robust_noise"]
    err = {k: np.full(n, np.nan) for k in names}
    err["ippe"] = np.linalg.norm(d["det_err_lag"][:, 0], axis=1)
    top_res = np.full(n, np.nan)
    bot_res = np.full(n, np.nan)
    for i in range(n):
        M = Q @ R[i].T
        uv_t = proj(M, KP[i], cam[i])
        best = min(itertools.permutations(range(4)), key=lambda P: np.abs(C[i] - uv_t[list(P)]).sum())
        X = KP[i][list(best)]
        uv = C[i]
        order = np.argsort(uv[:, 1])
        top, bot = order[:2], order[2:]

        def fit(Mx, sub):
            c = solve(Mx, X[sub], uv[sub])
            r = np.linalg.norm(proj(Mx, X[sub], c) - uv[sub], axis=1)
            return c, r

        c4, r4 = fit(M, np.arange(4))
        err["att4"][i] = np.linalg.norm(c4 - cam[i])
        rall = np.linalg.norm(proj(M, X, c4) - uv, axis=1)
        top_res[i], bot_res[i] = rall[top].mean(), rall[bot].mean()
        err["bottom2"][i] = np.linalg.norm(fit(M, bot)[0] - cam[i])
        err["top2"][i] = np.linalg.norm(fit(M, top)[0] - cam[i])
        fits3 = [fit(M, np.array(s)) for s in itertools.combinations(range(4), 3)]
        c3, r3 = min(fits3, key=lambda f: f[1].max())
        err["best3"][i] = np.linalg.norm(c3 - cam[i])
        tau = 3.0
        cr = c4 if r4.max() < tau else (c3 if r3.max() < tau else fit(M, bot)[0])
        err["robust"][i] = np.linalg.norm(cr - cam[i])
        Mn = Q @ (R[i] @ small_rot(0.6)).T
        c4n, r4n = fit(Mn, np.arange(4))
        err["att4_noise"][i] = np.linalg.norm(c4n - cam[i])
        err["bottom2_noise"][i] = np.linalg.norm(fit(Mn, bot)[0] - cam[i])
        fits3n = [fit(Mn, np.array(s)) for s in itertools.combinations(range(4), 3)]
        c3n, r3n = min(fits3n, key=lambda f: f[1].max())
        crn = c4n if r4n.max() < tau else (c3n if r3n.max() < tau else fit(Mn, bot)[0])
        err["robust_noise"][i] = np.linalg.norm(crn - cam[i])
    print(f"== {path.split('/')[-1]}: n {n}, optical-rotation fit residual {resid_q:.4f} m")
    for gname, m in (("G0 lower", np.isin(gate, [1, 12, 23])), ("G0 upper", np.isin(gate, [2, 13])),
                     ("other", ~np.isin(gate, [1, 2, 12, 13, 23]))):
        if m.sum() == 0:
            continue
        cells = " | ".join(f"{k} {np.nanmedian(err[k][m]):.2f}/{np.nanpercentile(err[k][m], 90):.2f}" for k in names)
        print(f"  {gname:8s} n {int(m.sum()):4d} (median/p90 m) {cells}")
        print(f"           corner residual after att4 fit: top pair {np.nanmedian(top_res[m]):.1f} px, bottom pair {np.nanmedian(bot_res[m]):.1f} px")
