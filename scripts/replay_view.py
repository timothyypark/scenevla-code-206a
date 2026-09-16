"""Offline replay of the pilot's planned path on a track: perfect tracking of the path and speed profile, the heading
loop (gaze logic, k_yaw, yaw-rate cap) and the attitude the path's acceleration demands. Counts, per target gate, the
30 Hz frames inside the live-fix window and how many of those have the gate's inner corners fully in the image - the
same account the pilot's report_gates prints, without Isaac. Used to test heading/path changes before GPU time.

    python replay_view.py track.yaml [--max_yaw_rate 0.8] [--level 3] [--gaze 15] ...
"""
import argparse
import math
import os
import re

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("track")
ap.add_argument("--approach", type=float, default=1.6)
ap.add_argument("--level", type=float, default=3.0)
ap.add_argument("--cruise", type=float, default=2.8)
ap.add_argument("--gate_speed", type=float, default=2.5)
ap.add_argument("--turn_speed", type=float, default=0.5)
ap.add_argument("--acc", type=float, default=1.5)
ap.add_argument("--acc_lat", type=float, default=2.0)
ap.add_argument("--gaze", type=float, default=15.0)
ap.add_argument("--gaze_normal", type=float, default=2.0)
ap.add_argument("--k_yaw", type=float, default=1.5)
ap.add_argument("--max_yaw_rate", type=float, default=0.8)
ap.add_argument("--hfov", type=float, default=75.0)
ap.add_argument("--range", type=float, default=6.0)
ap.add_argument("--ahead", type=float, default=1.0)
ap.add_argument("--min_range", type=float, default=1.5)
ap.add_argument("--edge", type=float, default=10.0)
ap.add_argument("--no_tilt", action="store_true")
ap.add_argument("--lead_s", type=float, default=0.0, help="look this far ahead in time on the path for the gaze target switch")
ap.add_argument("--verbose_gate", type=int, default=-1)
ap.add_argument("--level_turn_m", type=float, default=0.0, help="extra level-approach metres per 90 deg of turn onto the gate normal (beyond 30 deg)")
ap.add_argument("--level_climb_k", type=float, default=0.0, help="extra level-approach metres per metre of height change from the previous waypoint")
ap.add_argument("--level_max", type=float, default=6.0)
ap.add_argument("--turn_out_m", type=float, default=0.0, help="stacked turnaround this far past the upper gate (0 = approach + 0.9)")
ap.add_argument("--yaw_wait", type=str, default="", help="a0,a1,smin: near a gate, scale path progress down from 1 at a0 deg of heading error to smin at a1")
ap.add_argument("--turn_z_frac", type=float, default=0.5, help="stacked turnaround height between the upper (0) and lower (1) gate")
ap.add_argument("--turn_ref", default="level", choices=["level", "gate"])
ap.add_argument("--yaw_rate_slow", type=float, default=0.0, help="yaw-rate cap below 1 m/s (0 = same as max_yaw_rate)")
ap.add_argument("--shadow_out", default="",
                help="write a copy of the track YAML with virtual 'shadow' gates at the path's detour points and at the level\n                     point that follows them, so a progress reward leads round the loops the pilot flies")
ap.add_argument("--shadow_turn_deg", type=float, default=0.0,
                help="with --shadow_out, also put a shadow gate on the level point in front of every gate whose approach turns\n"
                     "                     more than this many degrees onto the gate normal (0 = off), so the progress reward lines the drone up")
ap.add_argument("--shadow_detour_step", type=float, default=0.0,
                help="with --shadow_out, lay extra shadow gates every this many metres of path through a detour (the\n"
                     "                     stacked-gate turnaround), so the progress reward has a breadcrumb trail round the loop")
ap.add_argument("--shadow_behind_step", type=float, default=0.0,
                help="with --shadow_out, when a gate's previous target lies behind the gate plane (the path has to come round\n"
                     "to its front), lay shadow gates every this many metres of path from the previous target to the approach")
ap.add_argument("--rail_out", default="", help="also write an RSI reset rail (GateTargetingCommand rail_json) along this path")
ap.add_argument("--rail_cruise", type=float, default=5.0)
ap.add_argument("--rail_gate_speed", type=float, default=4.0)
ap.add_argument("--rail_acc", type=float, default=4.0)
ap.add_argument("--rail_acc_lat", type=float, default=6.0)
ap.add_argument("--rail_dt", type=float, default=0.05)
ap.add_argument("--rail_pad_samples", type=int, default=20)
ap.add_argument("--rail_tilt_max_deg", type=float, default=40.0)
a = ap.parse_args()


def load_track(p):
    """Tiny reader for our generated track YAML (no PyYAML on the Mac)."""
    txt = open(p).read()
    gates = []
    block = txt.split("\ngates:")[1].split("\nobstacles:")[0]
    for m in re.finditer(r"  '(\d+)':\n    pos:\n    - (\S+)\n    - (\S+)\n    - (\S+)\n    yaw: (\S+)\n    id: (\S+)[^\n]*((?:\n    [^\n]*)*)", block):
        gates.append((float(m[2]), float(m[3]), float(m[4]), float(m[5]), m[6], "virtual: true" in m[7]))
    s = re.search(r"robot_init_pos:\n- (\S+)\n- (\S+)\n- (\S+)", txt)
    y = re.search(r"robot_init_yaw_deg: (\S+)", txt)
    return gates, np.array([float(s[1]), float(s[2]), float(s[3])]), float(y[1]) if y else 0.0


def catmull_rom(pts, spacing=0.05):
    P = np.vstack([pts[0] - (pts[1] - pts[0]), pts, pts[-1] + (pts[-1] - pts[-2])])
    out, at = [], []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        def tj(ti, x, y):
            return ti + max(np.linalg.norm(y - x), 1e-6) ** 0.5
        t0 = 0.0; t1 = tj(t0, p0, p1); t2 = tj(t1, p1, p2); t3 = tj(t2, p2, p3)
        n = max(2, int(np.linalg.norm(p2 - p1) / spacing))
        at.append(len(out))
        for t in np.linspace(t1, t2, n, endpoint=False):
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    at.append(len(out))
    out.append(pts[-1])
    return np.asarray(out), np.asarray(at)


gates, start, start_yaw_deg = load_track(a.track)
ng = len(gates)
gpos = np.array([[x, y, z + 1.35] for x, y, z, _, _, _ in gates])
gn = np.array([[math.cos(yw), math.sin(yw), 0.0] for _, _, _, yw, _, _ in gates])
names = [g[4] for g in gates]
virtual = {k for k, g in enumerate(gates) if g[5]}
real_idx = [k for k in range(ng) if k not in virtual]
d = a.approach
wps, kind = [start.copy()], ["start"]
for k in range(ng):
    c, n = gpos[k], gn[k]
    if k in virtual:
        wps += [c]; kind += ["virtual"]
        continue
    stacked_turn = False
    prev_real = [j for j in real_idx if j < k]
    if prev_real:
        j = prev_real[-1]
        if np.linalg.norm(gpos[j, :2] - c[:2]) < 0.6 and float(gn[j] @ n) < -0.5 and not any(j < v < k for v in virtual):
            turn = gpos[j] + (a.turn_out_m if a.turn_out_m > 0 else d + 0.9) * gn[j]
            turn[2] = gpos[j, 2] + a.turn_z_frac * (c[2] - gpos[j, 2])
            wps += [turn]; kind += ["turn"]
            stacked_turn = True
    if a.level > d and not stacked_turn:
        L = a.level
        prev = wps[-1]
        u = (c - a.level * n) - prev if a.turn_ref == 'level' else c - prev
        from_start = kind[-1] == "start"
        if np.linalg.norm(u[:2]) > 1e-6 and a.level_turn_m > 0 and not from_start:
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(u[:2] @ n[:2]) / np.linalg.norm(u[:2])))))
            L += a.level_turn_m * max(0.0, ang - 30.0) / 90.0
        L += 0.0 if from_start else a.level_climb_k * abs(float(c[2] - prev[2]))
        L = min(max(L, a.level), max(a.level_max, a.level))
        wps += [c - L * n]; kind += ["level"]
    wps += [c - d * n, c, c + d * n]; kind += ["approach", "gate", "exit"]
# path repair, as the pilot
zone = 1.35 + 0.9
phys = []
for k in real_idx:
    if not any(np.linalg.norm(gpos[k] - c) < 0.05 and float(gn[k] @ nn) > 0.99 for c, nn, _, _ in phys):
        phys.append((gpos[k], gn[k], np.array([-gn[k][1], gn[k][0], 0.0]), k))
repairs = []
for _ in range(30):
    W = np.asarray(wps, dtype=float)
    W[:, 2] = np.maximum(W[:, 2], 0.9)
    path, wp_at = catmull_rom(W, 0.05)
    path[:, 2] = np.maximum(path[:, 2], 0.8)
    planned = [int(wp_at[j]) for j, kd_ in enumerate(kind) if kd_ in ("gate", "virtual")]
    bad = None
    for c, nn, t, k in phys:
        sd = (path - c) @ nn
        for i in np.where(np.sign(sd[:-1]) * np.sign(sd[1:]) < 0)[0]:
            lat, vert = float((path[i] - c) @ t), float(path[i, 2] - c[2])
            if abs(lat) >= zone or abs(vert) >= zone:
                continue
            if any(abs(int(i) - pi) <= 40 and np.linalg.norm(path[pi] - c) < 0.3 for pi in planned):
                continue
            if bad is None or i < bad[0]:
                bad = (int(i), c, t, lat, k, nn)
    if bad is None:
        break
    i, c, t, lat, k, nn = bad
    j = int(np.searchsorted(wp_at, i, side="right")) - 1
    side = np.sign(lat) if abs(lat) > 0.05 else (np.sign(float((W[min(j + 1, len(W) - 1)] - c) @ t)) or 1.0)
    prior = sum(1 for r in repairs if np.linalg.norm(r[1] - c) < 0.05)
    r_side = max(1.35 + 2.0, zone + 0.4) + 0.5 * prior
    a_from = float((W[j] - c) @ nn)
    a_from = math.copysign(min(max(abs(a_from), 1.0), d), a_from if abs(a_from) > 1e-6 else -1.0)
    wps[j + 1:j + 1] = [c + side * r_side * t + a_from * nn, c + side * r_side * t]; kind[j + 1:j + 1] = ["detour", "detour"]
    repairs.append((j + 1, c))
    print(f"path repair: leg {j} re-crossed gate {k} at lateral {lat:+.2f}")
seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
s = np.concatenate([[0.0], np.cumsum(seg)])
tang = np.gradient(path, s, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True).clip(1e-6)
dtan = np.gradient(tang, s, axis=0); kappa = np.linalg.norm(dtan, axis=1)
v = np.minimum(a.cruise, np.sqrt(a.acc_lat / np.maximum(kappa, 1e-3)))
for w, kd_ in zip(W, kind):
    i = int(np.argmin(np.linalg.norm(path - w, axis=1)))
    if kd_ in ("gate", "virtual"):
        v[np.abs(s - s[i]) < 1.0] = np.minimum(v[np.abs(s - s[i]) < 1.0], a.gate_speed)
    elif kd_ == "turn":
        v[np.abs(s - s[i]) < 1.5] = np.minimum(v[np.abs(s - s[i]) < 1.5], a.turn_speed)
v[0] = 0.3
for i in range(1, len(v)):
    v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * a.acc * seg[i - 1]))
v[-1] = min(v[-1], a.gate_speed)
for i in range(len(v) - 2, -1, -1):
    v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * a.acc * seg[i]))
t_path = np.concatenate([[0.0], np.cumsum(seg / np.maximum(0.5 * (v[:-1] + v[1:]), 0.1))])
gate_at = np.array(planned)
print(f"path {s[-1]:.1f} m, planned {t_path[-1]:.1f} s, {len(repairs)} repairs")


def rail_export(out):
    """Reset rail along the planned path at a racing speed profile (same geometry, faster)."""
    import json
    vr = np.minimum(a.rail_cruise, np.sqrt(a.rail_acc_lat / np.maximum(kappa, 1e-3)))
    for w, kd_ in zip(W, kind):
        i = int(np.argmin(np.linalg.norm(path - w, axis=1)))
        if kd_ in ("gate", "virtual"):
            m = np.abs(s - s[i]) < 1.0
            vr[m] = np.minimum(vr[m], a.rail_gate_speed)
        elif kd_ == "turn":
            m = np.abs(s - s[i]) < 1.5
            vr[m] = np.minimum(vr[m], max(a.turn_speed, 1.0))
    vr[0] = 0.0
    for i in range(1, len(vr)):
        vr[i] = min(vr[i], math.sqrt(vr[i - 1] ** 2 + 2 * a.rail_acc * seg[i - 1]))
    for i in range(len(vr) - 2, -1, -1):
        vr[i] = min(vr[i], math.sqrt(vr[i + 1] ** 2 + 2 * a.rail_acc * seg[i]))
    vr = np.maximum(vr, 0.05)
    # time-march the arc length at the profile speed
    ts, ss = [0.0], [0.0]
    while ss[-1] < s[-1] - 1e-6:
        i = min(int(np.searchsorted(s, ss[-1])), len(s) - 1)
        ss.append(min(s[-1], ss[-1] + max(vr[i], 0.3) * a.rail_dt)); ts.append(ts[-1] + a.rail_dt)
    ss = np.array(ss); ts = np.array(ts)
    idx = np.clip(np.searchsorted(s, ss), 0, len(path) - 1)
    P = path[idx]; Tg = tang[idx]; V = Tg * vr[idx, None]
    V[0] = 0.0
    A = np.gradient(V, a.rail_dt, axis=0)
    tilt_max = math.radians(a.rail_tilt_max_deg)
    yaw0 = math.radians(start_yaw_deg)
    yaws, quats, Rs = [], [], []
    yaw = yaw0
    for k in range(len(P)):
        if np.linalg.norm(V[k, :2]) > 0.3:
            yaw = math.atan2(V[k, 1], V[k, 0])
        f = A[k] + np.array([0.0, 0.0, 9.81])
        fh = np.linalg.norm(f[:2]); fz = max(f[2], 0.3 * 9.81)
        if fh > fz * math.tan(tilt_max):
            f[:2] *= fz * math.tan(tilt_max) / fh
        f[2] = fz
        zb = f / np.linalg.norm(f)
        xc = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        yb = np.cross(zb, xc); yb /= np.linalg.norm(yb)
        xb = np.cross(yb, zb)
        R = np.stack([xb, yb, zb], 1)
        Rs.append(R); yaws.append(yaw)
        tr = R[0, 0] + R[1, 1] + R[2, 2]
        w = math.sqrt(max(1e-9, 1 + tr)) / 2
        q = [w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)]
        quats.append([round(x, 5) for x in q])
    om = []
    for k in range(len(Rs)):
        k2 = min(k + 1, len(Rs) - 1); k1 = k2 - 1 if k2 > 0 else 0
        dR = Rs[k1].T @ (Rs[k2] - Rs[k1]) / a.rail_dt
        om.append([round(float(x), 4) for x in (0.5 * (dR[2, 1] - dR[1, 2]), 0.5 * (dR[0, 2] - dR[2, 0]), 0.5 * (dR[1, 0] - dR[0, 1]))])
    nxt = [int(min(np.searchsorted(gate_at, i, side="right"), ng - 1)) for i in idx]
    npad = a.rail_pad_samples
    level = [round(math.cos(yaw0 / 2), 5), 0.0, 0.0, round(math.sin(yaw0 / 2), 5)]
    rail = {
        "tau": [0.0] * npad + [round(float(t), 4) for t in ts],
        "p_enu": [[round(float(x), 3) for x in start]] * npad + [[round(float(x), 3) for x in p_] for p_ in P],
        "v_enu": [[0.0, 0.0, 0.0]] * npad + [[round(float(x), 3) for x in v_] for v_ in V],
        "yaw": [round(yaw0, 4)] * npad + [round(float(y), 4) for y in yaws],
        "quat_wxyz": [level] * npad + quats,
        "omega_flu": [[0.0, 0.0, 0.0]] * npad + om,
        "next_gate": [0] * npad + nxt,
        "pad_idx": list(range(npad)),
        "meta": {"source": "eval_pilot view-first path (scripts/replay_view.py --rail_out)", "track": os.path.basename(a.track),
                 "cruise": a.rail_cruise, "gate_speed": a.rail_gate_speed, "acc": a.rail_acc, "acc_lat": a.rail_acc_lat,
                 "tilt_max_deg": a.rail_tilt_max_deg, "dt": a.rail_dt, "duration_s": round(float(ts[-1]), 2),
                 "sequence": names, "note": "RSI rail along the pilot path (level approaches, stacked-gate detour)"},
    }
    json.dump(rail, open(out, "w"))
    print(f"rail: {len(rail['tau'])} samples ({npad} pad), {ts[-1]:.1f} s at cruise {a.rail_cruise} -> {out}; "
          f"max speed {np.linalg.norm(V, axis=1).max():.2f} m/s, targets {nxt[0]}..{nxt[-1]}")


if a.rail_out:
    rail_export(a.rail_out)


def shadow_export(out):
    """Virtual gates on the loops: each detour waypoint and the level point right after a detour."""
    src = open(a.track).read()
    head, rest = src.split("\ngates:", 1)
    tail = "\nobstacles:" + rest.split("\nobstacles:", 1)[1] if "\nobstacles:" in rest else ""
    shadows = []
    def sharp_level(j):
        if a.shadow_turn_deg <= 0 or kind[j] != "level" or j == 0 or kind[j - 1] == "start":
            return False
        u = W[j, :2] - W[j - 1, :2]
        t_ = W[j + 1, :2] - W[j, :2]          # level -> approach point: along the gate normal
        if np.linalg.norm(u) < 1e-6 or np.linalg.norm(t_) < 1e-6:
            return False
        cosang = float(u @ t_) / (np.linalg.norm(u) * np.linalg.norm(t_))
        return math.degrees(math.acos(max(-1.0, min(1.0, cosang)))) > a.shadow_turn_deg
    for j, kd_ in enumerate(kind):
        after_detour = kd_ == "level" and j > 0 and kind[j - 1] == "detour"
        if kd_ == "detour" or after_detour or sharp_level(j):
            i = int(wp_at[j])
            t = tang[i]
            shadows.append((i, W[j], math.atan2(t[1], t[0])))
    if a.shadow_detour_step > 0 and shadows:
        step = a.shadow_detour_step
        groups, cur = [], [shadows[0]]                 # one group per loop: shadows less than 25 m of path apart
        for sh in shadows[1:]:
            if s[sh[0]] - s[cur[-1][0]] < 25.0:
                cur.append(sh)
            else:
                groups.append(cur)
                cur = [sh]
        groups.append(cur)
        dense = []
        for g in groups:
            dense.extend(g)
            at = s[g[0][0]] + step
            while at < s[g[-1][0]] - 0.5 * step:       # breadcrumbs between the first and last shadow of the loop
                i = int(np.searchsorted(s, at))
                if all(abs(s[i] - s[j[0]]) > 0.5 * step for j in dense):
                    t = tang[i]
                    dense.append((i, path[i].copy(), math.atan2(t[1], t[0])))
                at += step
        shadows = sorted(dense, key=lambda x: x[0])
    if a.shadow_behind_step > 0:
        step = a.shadow_behind_step
        for k in range(1, ng):
            if k in virtual or float((gpos[k - 1] - gpos[k]) @ gn[k]) < 0.5:
                continue
            i0, i1 = int(gate_at[k - 1]), int(gate_at[k])
            at, stop = s[i0] + step, s[i1] - (d + 0.5 * step)
            while at < stop:
                i = int(np.searchsorted(s, at))
                if all(abs(s[i] - s[j[0]]) > 0.5 * step for j in shadows):
                    t = tang[i]
                    shadows.append((i, path[i].copy(), math.atan2(t[1], t[0])))
                at += step
        shadows.sort(key=lambda x: x[0])
    entries = [(int(gate_at[k]), "gate", k) for k in range(ng)] + [(i, "shadow", n) for n, (i, _, _) in enumerate(shadows)]
    entries.sort(key=lambda e: (e[0], 0 if e[1] == "shadow" else 1))
    blocks = re.findall(r"(  '\d+':\n(?:    [^\n]*\n?)+)", rest.split("\nobstacles:")[0] + "\n")
    assert len(blocks) == ng, (len(blocks), ng)
    lines, k_out, sc = [], 0, {}
    for _, typ, ref in entries:
        k_out += 1
        if typ == "gate":
            body = re.sub(r"^  '\d+':", f"  '{k_out}':", blocks[ref].rstrip("\n"))
        else:
            _, P_, yw = shadows[ref]
            nxt = next(names[e[2]] for e in entries if e[1] == "gate" and e[0] > shadows[ref][0])
            sc[nxt] = sc.get(nxt, 0) + 1
            body = (f"  '{k_out}':\n    pos:\n    - {P_[0]:.3f}\n    - {P_[1]:.3f}\n    - {P_[2] - 1.35:.3f}\n    yaw: {yw:.6f}\n"
                    f"    id: S{nxt}-{sc[nxt]}\n    virtual: true")
        lines.append(body)
    head = head.replace("name: ", "name: (shadow gates on the loops%s) " % (
        f" and before >{a.shadow_turn_deg:g} deg turns" if a.shadow_turn_deg > 0 else ""), 1)
    open(out, "w").write(head + "\ngates:\n" + "\n".join(lines) + "\n" + tail.lstrip("\n").join(["", ""]) if not tail else
                         head + "\ngates:\n" + "\n".join(lines) + tail + ("" if tail.endswith("\n") else "\n"))
    print(f"shadow track: {k_out} targets ({len(shadows)} shadow gates) -> {out}")
    for n, (i, P_, yw) in enumerate(shadows):
        print(f"  shadow at path s {s[i]:.1f} m: ({P_[0]:.2f}, {P_[1]:.2f}, {P_[2]:.2f}) heading {math.degrees(yw):.0f} deg")


if a.shadow_out:
    shadow_export(a.shadow_out)

# time-march at 100 Hz, perfect translation, simulated heading, attitude from the path acceleration
fx = 320.0 / math.tan(math.radians(a.hfov / 2)); fy, cx, cy, Wd, Ht = fx, 320.0, 180.0, 640.0, 360.0
dt = 0.01
yaw = math.atan2(tang[1, 1], tang[1, 0])
wait = [float(x) for x in a.yaw_wait.split(",")] if a.yaw_wait else None
s_now, vel_prev, e_prev, t_end = 0.0, np.zeros(3), 0.0, 3 * t_path[-1]
T = np.arange(0.0, t_end, dt)
cols = ("frames", "window", "in_img")
acct = np.zeros((ng, 3), int)
first_img, win_t = {}, {}
off = np.array([0.1, 0.0, 0.03])
h = 0.75
for i, t in enumerate(T):
    ii = min(int(np.searchsorted(s, s_now)), len(path) - 1)
    if ii >= len(path) - 1:
        break
    target = int(np.searchsorted(gate_at, ii, side="right"))      # first gate whose centre is still ahead
    if target >= ng:
        break
    p = path[ii]
    fac = 1.0
    if wait is not None and i > 0:
        e_deg = abs(math.degrees(e_prev))
        fac = float(np.clip(1.0 - (e_deg - wait[0]) / (wait[1] - wait[0]), wait[2], 1.0)) if near_prev else 1.0
    vel_now = tang[ii] * v[ii] * fac
    acc_now = (vel_now - vel_prev) / dt
    vel_prev = vel_now
    s_now += v[ii] * fac * dt
    yaw_path = math.atan2(tang[ii, 1], tang[ii, 0]) if np.linalg.norm(tang[ii, :2]) > 0.3 else yaw
    yaw_cmd = yaw_path
    c, n = gpos[target], gn[target]
    near_prev = False
    if a.gaze > 0:
        dxy = c[:2] - p[:2]
        yg = math.atan2(n[1], n[0]) if np.linalg.norm(dxy) < a.gaze_normal else math.atan2(dxy[1], dxy[0])
        if np.linalg.norm(c - p) < a.gaze and float((c - p) @ n) > 0.0:
            yaw_cmd = yg
            near_prev = np.linalg.norm(c - p) < a.range + 1.0
    e = math.atan2(math.sin(yaw_cmd - yaw), math.cos(yaw_cmd - yaw))
    e_prev = e
    cap = a.yaw_rate_slow if (a.yaw_rate_slow > 0 and np.linalg.norm(vel_now) < 1.0) else a.max_yaw_rate
    yaw += dt * max(-cap, min(cap, a.k_yaw * e))
    f = np.array([0.0, 0.0, 9.81]) + (np.zeros(3) if a.no_tilt else np.clip(acc_now, -6, 6))
    zb = f / np.linalg.norm(f)
    xc = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    yb = np.cross(zb, xc); yb /= np.linalg.norm(yb)
    xb = np.cross(yb, zb)
    R = np.stack([xb, yb, zb], 1)
    if int(round(t / dt)) % int(round(1 / 30 / dt)):
        continue
    acct[target, 0] += 1
    cam = p + R @ off
    rng = np.linalg.norm(c - cam)
    ahead = float((c - cam) @ n)
    lat = np.array([-n[1], n[0], 0.0])
    corners = np.array([c + sx * h * lat + sz * h * np.array([0, 0, 1.0]) for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1))])
    pb = (corners - cam) @ R          # body coords
    front = bool((pb[:, 0] > 0.3).all())
    if not (front and a.min_range <= rng <= a.range and ahead >= a.ahead):
        if target == a.verbose_gate and rng < 8:
            print(f"  t {t:6.2f} g{target} rng {rng:4.1f} ahead {ahead:+5.1f} front {front} yaw {math.degrees(yaw):6.1f} cmd {math.degrees(yaw_cmd):6.1f}")
        continue
    acct[target, 1] += 1
    u = cx + fx * (-pb[:, 1]) / pb[:, 0]
    vv = cy - fy * pb[:, 2] / pb[:, 0]
    ok = u.min() >= a.edge and u.max() <= Wd - a.edge and vv.min() >= a.edge and vv.max() <= Ht - a.edge
    acct[target, 2] += ok
    if target == a.verbose_gate:
        print(f"  t {t:6.2f} f {fac:.2f} g{target} rng {rng:4.1f} ahead {ahead:+5.1f} yaw {math.degrees(yaw):6.1f} cmd {math.degrees(yaw_cmd):6.1f} "
              f"u {u.min():5.0f}..{u.max():5.0f} v {vv.min():5.0f}..{vv.max():5.0f} {'IN' if ok else ''}")
print(f"{'gate':>4s} {'name':>9s} " + " ".join(f"{c:>7s}" for c in cols) + "  (x16 drones ~ Isaac counts)")
for k in range(ng):
    print(f"{k:4d} {names[k]:>9s} " + " ".join(f"{x:7d}" for x in acct[k]))
print(f"flight time {t:.1f} s (planned {t_path[-1]:.1f} s)")
print(f"total window {acct[:, 1].sum()} in_img {acct[:, 2].sum()} ({acct[:, 2].sum() / max(acct[:, 1].sum(), 1):.0%});"
      f" gates with no in-image frame: {[names[k] + '/' + str(k) for k in range(ng) if acct[k, 2] == 0]}")
