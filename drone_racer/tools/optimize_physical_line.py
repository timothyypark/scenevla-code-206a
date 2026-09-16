#!/usr/bin/env python3
"""Minimum-time racing line for the AI-GP physical-qualifier course, then the shadow gates.

The line is optimised FIRST, from the real gates only, and the training waypoints are
read off it afterwards (Richik, 2026-09-11: "draw the optimal trajectory first and then
add fake gates or waypoints to help the reward").

Model -- a point mass on a G1-continuous chain of cubic Bezier segments, one per leg,
through every real gate opening in race order (steady-state lap: G0 lower -> G0 upper ->
G1 .. G8 -> G9 -> G0 lower, closed), with two FREE knots the optimiser places itself:
the turnaround between G0's two openings and the exit of the G3 hairpin. Speed along the
line is the fastest profile the plant allows:

    v <= v_top                       drag-limited top speed
    v <= sqrt(a_max / kappa)         thrust budget in the turn
    v <= w_max / kappa               turn-RATE limit: the CTBR plant caps body rates at
                                     1.65 / 1.65 / 1.30 rad/s, so a tight turn is a SLOW turn
    a_long <= sqrt(a_max^2 - a_lat^2) friction-circle accel / brake (forward-backward pass)

Decision variables: at each real gate the crossing point within the opening (+-0.40 m),
the crossing direction (up to 35 deg yaw / 25 deg pitch off the gate normal) and the two
Bezier handle lengths; at each free knot its position, heading, pitch and handles.
Penalties keep the line out of every gate frame (including G0's 1.2 m solid band between
its openings), above the floor, and clear of the cones. Objective: lap time.

Outputs: a JSON with the sampled line (x, y, z, speed, time) and the two shadow-gate
poses, and the repo track YAML (v6) with just those two shadow gates as virtual entries.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
from scipy.optimize import minimize

OPEN_Z = 1.35          # opening centre above the frame bottom (official gate)
HALF_IN = 0.75         # opening half-size
HALF_OUT = 1.35        # frame half-size
MARGIN = 0.35          # keep the line this far inside the opening edge
V_TOP = 20.0           # m/s
A_MAX = 2.5 * 9.81     # m/s^2 net, leaving margin for gravity, drag and rate limits
W_MAX = 1.5            # rad/s path-heading rate (between the 1.65 roll/pitch and 1.30 yaw caps)
N_SEG = 90             # samples per Bezier segment
G0_RADIUS = float(__import__("os").environ.get("G0_RADIUS", "0"))  # >0: cap the G0 turnaround this close to the gate (m)


def load_gates(track_json: str):
    d = json.load(open(track_json))
    lap = [g for g in d["lap"] if not g["v"]]
    start = d["start"]
    cones = [(c["x"], c["y"], c["r"]) for c in d["cones"]]
    # real gates of one lap in race order: G9, G0 lower, G0 upper, G1..G8 (then back to G9)
    order = lap[:11]
    gates = []
    for g in order:
        c = np.array([g["x"], g["y"], g["z"] + OPEN_Z])
        n = np.array([math.cos(g["yaw"]), math.sin(g["yaw"]), 0.0])
        lat = np.array([-math.sin(g["yaw"]), math.cos(g["yaw"]), 0.0])
        gates.append({"id": g["id"], "c": c, "n": n, "lat": lat, "yaw": g["yaw"], "prim_z": g["z"]})
    return gates, start, cones


def unit(yaw, pitch):
    return np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])


class Line:
    """Closed lap: knots = [G0L, S0, G0H, G1, G2, G3, S3, G4, G5, G6, G7, G8, G9]."""

    def __init__(self, gates, cones):
        by = {g["id"]: g for g in gates}
        self.real = [by["G0"], None, by["G0-upper"], by["G1"], by["G2"], by["G3"], None,
                     by["G4"], by["G5"], by["G6"], by["G7"], by["G8"], by["G9"]]
        self.names = ["G0 lower", "S0 shadow", "G0 upper", "G1", "G2", "G3", "S3 shadow",
                      "G4", "G5", "G6", "G7", "G8", "G9"]
        self.K = len(self.real)
        self.cones = np.array(cones)
        self.frames = [g for g in gates if g["id"] != "G0-upper"]   # G0 handled as a 5.4 m tower
        g0 = by["G0"]
        # initial free knots: a small loop just south-east of G0, and a hook west-north of G3
        self.x0_free = {
            1: (g0["c"] + np.array([2.2, -2.8, 1.3]), 0.0, 0.25),
            6: (by["G3"]["c"] + np.array([-2.2, 2.0, 0.0]), math.pi / 2, 0.0),
        }
        self.layout()

    def layout(self):
        self.idx, self.lo, self.hi, x0 = [], [], [], []
        def add(name, v, lo, hi):
            self.idx.append(name); x0.append(v); self.lo.append(lo); self.hi.append(hi)
        for k, g in enumerate(self.real):
            if g is None:
                p, yaw, pitch = self.x0_free[k]
                add((k, "x"), p[0], p[0] - 6, p[0] + 6); add((k, "y"), p[1], p[1] - 6, p[1] + 6)
                add((k, "z"), p[2], 0.8, 6.0)
                add((k, "yaw"), yaw, yaw - math.pi, yaw + math.pi); add((k, "pitch"), pitch, -0.6, 0.6)
            else:
                add((k, "a"), 0.0, -HALF_IN + MARGIN, HALF_IN - MARGIN)
                add((k, "b"), 0.0, -HALF_IN + MARGIN, HALF_IN - MARGIN)
                add((k, "dyaw"), 0.0, -math.radians(35), math.radians(35))
                add((k, "dpitch"), 0.0, -math.radians(25), math.radians(25))
            add((k, "hin"), 2.0, 0.3, 14.0); add((k, "hout"), 2.0, 0.3, 14.0)
        self.x0 = np.array(x0); self.bounds = list(zip(self.lo, self.hi))

    def knots(self, x):
        v = dict(zip(self.idx, x))
        P, T, Hin, Hout = [], [], [], []
        for k, g in enumerate(self.real):
            if g is None:
                P.append(np.array([v[(k, "x")], v[(k, "y")], v[(k, "z")]]))
                T.append(unit(v[(k, "yaw")], v[(k, "pitch")]))
            else:
                P.append(g["c"] + v[(k, "a")] * g["lat"] + np.array([0, 0, v[(k, "b")]]))
                T.append(unit(g["yaw"] + v[(k, "dyaw")], v[(k, "dpitch")]))
            Hin.append(v[(k, "hin")]); Hout.append(v[(k, "hout")])
        return np.array(P), np.array(T), np.array(Hin), np.array(Hout)

    def sample(self, x):
        P, T, Hin, Hout = self.knots(x)
        s = np.linspace(0, 1, N_SEG, endpoint=False)[:, None]
        pos, d1, d2, seg = [], [], [], []
        for i in range(self.K):
            j = (i + 1) % self.K
            B0, B1, B2, B3 = P[i], P[i] + Hout[i] * T[i], P[j] - Hin[j] * T[j], P[j]
            pos.append((1 - s) ** 3 * B0 + 3 * (1 - s) ** 2 * s * B1 + 3 * (1 - s) * s ** 2 * B2 + s ** 3 * B3)
            d1.append(3 * (1 - s) ** 2 * (B1 - B0) + 6 * (1 - s) * s * (B2 - B1) + 3 * s ** 2 * (B3 - B2))
            d2.append(6 * (1 - s) * (B2 - 2 * B1 + B0) + 6 * s * (B3 - 2 * B2 + B1))
            seg.append(np.full(N_SEG, i))
        return np.concatenate(pos), np.concatenate(d1), np.concatenate(d2), np.concatenate(seg)

    def profile(self, x):
        r, d1, d2, seg = self.sample(x)
        sp = np.linalg.norm(d1, axis=1).clip(1e-6)
        kappa = np.linalg.norm(np.cross(d1, d2), axis=1) / sp ** 3
        ds = sp / N_SEG
        vlim = np.minimum.reduce([np.full_like(kappa, V_TOP), np.sqrt(A_MAX / (kappa + 1e-9)), W_MAX / (kappa + 1e-9)])
        v = vlim.copy()
        n = len(v)
        for _ in range(2):                      # periodic forward / backward passes
            for i in range(n):
                j = (i + 1) % n
                along = math.sqrt(max(A_MAX ** 2 - (v[i] ** 2 * kappa[i]) ** 2, 0.0))
                v[j] = min(v[j], math.sqrt(v[i] ** 2 + 2 * along * ds[i]))
            for i in range(n - 1, -1, -1):
                j = (i - 1) % n
                along = math.sqrt(max(A_MAX ** 2 - (v[i] ** 2 * kappa[i]) ** 2, 0.0))
                v[j] = min(v[j], math.sqrt(v[i] ** 2 + 2 * along * ds[j]))
        dt = ds / np.maximum(0.5 * (v + np.roll(v, -1)), 0.5)
        return r, v, kappa, ds, dt, seg

    def penalty(self, r, seg):
        pen = 0.0
        # floor / ceiling
        pen += np.sum(np.clip(0.6 - r[:, 2], 0, None) ** 2) * 50 + np.sum(np.clip(r[:, 2] - 7.0, 0, None) ** 2) * 50
        # cones: keep 1.3 m horizontal clearance
        for cx, cy, cr in self.cones:
            d = np.hypot(r[:, 0] - cx, r[:, 1] - cy)
            pen += np.sum(np.clip(cr + 0.4 - d, 0, None) ** 2) * 50
        # gate frames: solid ring between the opening and the outer square, 0.5 m slab either side
        for g in self.frames:
            rel = r - np.array([g["c"][0], g["c"][1], g["prim_z"]])
            lx = rel @ g["n"]; ly = rel @ g["lat"]; lz = rel[:, 2]
            near = np.abs(lx) < 0.5
            tower = g["id"] == "G0"
            top = 2 * HALF_OUT * (2 if tower else 1)
            inside_outer = (np.abs(ly) < HALF_OUT + 0.25) & (lz > -0.1) & (lz < top + 0.25)
            in_lower = (np.abs(ly) < HALF_IN - 0.1) & (np.abs(lz - OPEN_Z) < HALF_IN - 0.1)
            in_upper = tower & (np.abs(ly) < HALF_IN - 0.1) & (np.abs(lz - OPEN_Z - 2 * HALF_OUT) < HALF_IN - 0.1)
            solid = near & inside_outer & ~in_lower & ~in_upper
            depth = np.minimum(0.5 - np.abs(lx), HALF_OUT + 0.25 - np.abs(ly))
            pen += np.sum(np.where(solid, depth, 0.0) ** 2) * 400
        return pen

    def turn_excess(self, r, seg):
        """How far the G0 turnaround (G0 lower -> S0 -> G0 upper) strays beyond G0_RADIUS of the gate centre."""
        if G0_RADIUS <= 0:
            return np.zeros(1)
        c = self.real[0]["c"]
        m = seg <= 1
        d = np.hypot(r[m, 0] - c[0], r[m, 1] - c[1])
        return np.clip(d - G0_RADIUS, 0, None)

    def objective(self, x):
        r, v, kappa, ds, dt, seg = self.profile(x)
        cusp = float(np.sum(np.clip(kappa - 1.25, 0, None) ** 2 * ds)) * 20.0
        turn = float(np.sum(self.turn_excess(r, seg) ** 2)) * 200.0
        return float(np.sum(dt)) + self.penalty(r, seg) + cusp + turn


def _solve(arg):
    track_json, x = arg
    gates, start, cones = load_gates(track_json)
    line = Line(gates, cones)
    line.x0 = np.array(x)
    # bounds depend on the free-knot starting point: rebuild them around this start
    v = dict(zip(line.idx, x))
    line.x0_free = {k: (np.array([v[(k, "x")], v[(k, "y")], v[(k, "z")]]), v[(k, "yaw")], v[(k, "pitch")]) for k in (1, 6)}
    line.layout(); x = np.array(x)
    f0 = line.objective(x)
    res = minimize(line.objective, x, method="Powell", bounds=line.bounds, options={"maxfev": 12000, "xtol": 1e-3, "ftol": 1e-5})
    res2 = minimize(line.objective, res.x, method="L-BFGS-B", bounds=line.bounds, options={"maxiter": 200})
    return (f0, res2.fun, res2.x) if res2.fun < res.fun else (f0, res.fun, res.x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("track_json"); ap.add_argument("--out", default="physical_line.json"); ap.add_argument("--init", default=None)
    a = ap.parse_args()
    gates, start, cones = load_gates(a.track_json)
    line = Line(gates, cones)
    starts = []
    g0 = line.real[0]["c"]; g3 = line.real[5]["c"]
    s0_starts = (((2.2, -2.8, 1.3), 0.0), ((1.5, -2.0, 1.3), 0.3), ((3.0, -3.5, 1.3), -0.3), ((-2.2, -2.8, 1.3), math.pi))
    if G0_RADIUS > 0:
        q = 0.7 * G0_RADIUS
        s0_starts = (((0.5 * q, -q, 1.4), 0.0), ((-0.5 * q, -q, 1.4), math.pi), ((0.0, -q, 1.6), -math.pi / 2), ((0.3 * q, -0.8 * q, 1.2), 0.4))
    for s0_off, s0_yaw in s0_starts:
        for s3_off, s3_yaw in (((-2.2, 2.0, 0.0), math.pi / 2), ((-1.2, 1.5, 0.0), 1.2)):
            line.x0_free = {1: (g0 + np.array(s0_off), s0_yaw, 0.25), 6: (g3 + np.array(s3_off), s3_yaw, 0.0)}
            line.layout(); starts.append(line.x0.copy())
    if a.init:
        starts.append(np.array(json.load(open(a.init))["x"]))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=min(9, len(starts))) as ex:
        results = list(ex.map(_solve, [(a.track_json, xs) for xs in starts]))
    best = None
    for n, (f0, fb, xb) in enumerate(results):
        print(f"  start {n}: {f0:.2f} -> {fb:.3f} s", flush=True)
        if best is None or fb < best[0]:
            best = (fb, xb)
    x = best[1]
    r, v, kappa, ds, dt, seg = line.profile(x)
    pen = line.penalty(r, seg)
    t = np.concatenate([[0], np.cumsum(dt)[:-1]])
    P, T, Hin, Hout = line.knots(x)
    print(f"lap time {np.sum(dt):.2f} s over {np.sum(ds):.1f} m, penalty {pen:.4f}, v {v.min():.1f}..{v.max():.1f} m/s, "
          f"G0 turn max excess {float(line.turn_excess(r, seg).max()):.3f} m (cap {G0_RADIUS} m)")
    seg_t = [float(np.sum(dt[seg == i])) for i in range(line.K)]
    for i in range(line.K):
        j = (i + 1) % line.K
        m = seg == i
        print(f"  {line.names[i]:>10} -> {line.names[j]:<10} {np.sum(ds[m]):5.1f} m  {seg_t[i]:5.2f} s  v_min {v[m].min():4.1f}  v_max {v[m].max():4.1f}")
    shadows = []
    for k in (1, 6):
        yaw = math.atan2(T[k][1], T[k][0])
        g0 = line.real[0]["c"] if k == 1 else line.real[5]["c"]
        d = np.linalg.norm(P[k][:2] - g0[:2])
        shadows.append({"id": "S0" if k == 1 else "S3", "x": round(float(P[k][0]), 3), "y": round(float(P[k][1]), 3),
                        "z_centre": round(float(P[k][2]), 3), "yaw": round(yaw, 4), "dist_from_gate_m": round(float(d), 2)})
        print(f"  shadow {shadows[-1]['id']}: ({P[k][0]:.2f}, {P[k][1]:.2f}, {P[k][2]:.2f}) heading {math.degrees(yaw):.0f} deg, {d:.2f} m from its gate")
    out = {"lap_time_s": round(float(np.sum(dt)), 3), "lap_length_m": round(float(np.sum(ds)), 2),
           "model": {"v_top": V_TOP, "a_max": A_MAX, "w_max": W_MAX, "opening_margin": MARGIN, "g0_turn_radius": G0_RADIUS},
           "knots": [{"name": line.names[k], "p": [round(float(c), 3) for c in P[k]],
                      "dir": [round(float(c), 4) for c in T[k]]} for k in range(line.K)],
           "shadows": shadows,
           "line": [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3), round(float(s), 2), round(float(tt), 3)]
                    for p, s, tt in zip(r[::3], v[::3], t[::3])],
           "x": [float(c) for c in x]}
    json.dump(out, open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
