"""Where did the FPV camera point? Reads an eval_pilot --trajectory_out capture (env 0, true pose every step) and, at
30 Hz, repeats the live-fix window / in-image test for the target gate with the TRUE attitude. Per target gate: frames,
window frames, in-image frames, which image bound the corners broke, heading error to the command, tilt."""
import math
import sys

import numpy as np

HFOV = float(sys.argv[2]) if len(sys.argv) > 2 else 75.0
d = np.load(sys.argv[1])
pos, quat, tgt, t = d["pos"], d["quat"], d["tgt"].astype(int), d["t"]
yaw_cmd, gpos, gn = d["yaw_cmd"], d["gpos"], d["gn"]
ng = len(gpos)
fx = 320.0 / math.tan(math.radians(HFOV / 2)); cx, cy, W, H, edge = 320.0, 180.0, 640.0, 360.0, 10.0
off, h = np.array([0.1, 0.0, 0.03]), 0.75


def rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


rows = {}
last = -1.0
for i in range(len(t)):
    if t[i] - last < 1 / 30 - 1e-6:
        continue
    last = t[i]
    k = int(tgt[i])
    if k >= ng:
        continue
    r = rows.setdefault(k, {"frames": 0, "window": 0, "in_img": 0, "L": 0, "R": 0, "T": 0, "B": 0, "yaw_err": [], "tilt": [], "t0": t[i], "t1": t[i]})
    r["frames"] += 1; r["t1"] = t[i]
    Rm = rot(quat[i])
    c, n = gpos[k], gn[k]
    cam = pos[i] + Rm @ off
    rng, ahead = np.linalg.norm(c - cam), float((c - cam) @ n)
    lat = np.array([-n[1], n[0], 0.0])
    corners = np.array([c + sx * h * lat + sz * h * np.array([0, 0, 1.0]) for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1))])
    pb = (corners - cam) @ Rm
    if not ((pb[:, 0] > 0.3).all() and 1.5 <= rng <= 6.0 and ahead >= 1.0):
        continue
    r["window"] += 1
    u = cx + fx * (-pb[:, 1]) / pb[:, 0]
    v = cy - fx * pb[:, 2] / pb[:, 0]
    bad = {"L": u.min() < edge, "R": u.max() > W - edge, "T": v.min() < edge, "B": v.max() > H - edge}
    for key, val in bad.items():
        r[key] += int(val)
    r["in_img"] += int(not any(bad.values()))
    yaw = math.atan2(Rm[1, 0], Rm[0, 0])
    r["yaw_err"].append(abs(math.degrees(math.atan2(math.sin(yaw_cmd[i] - yaw), math.cos(yaw_cmd[i] - yaw)))))
    # heading error to the gate centre (what the image needs)
    r["tilt"].append(math.degrees(math.acos(max(-1.0, min(1.0, Rm[2, 2])))))
print(f"{'gate':>4s} {'t':>13s} {'frames':>6s} {'window':>6s} {'in_img':>6s}  out-of-image by bound L/R/T/B   |yaw-cmd| p50/max  tilt p50/max")
for k in sorted(rows):
    r = rows[k]
    ye = np.asarray(r["yaw_err"] or [0.0]); ti = np.asarray(r["tilt"] or [0.0])
    print(f"{k:4d} {r['t0']:6.1f}-{r['t1']:6.1f} {r['frames']:6d} {r['window']:6d} {r['in_img']:6d}  "
          f"{r['L']:4d} {r['R']:4d} {r['T']:4d} {r['B']:4d}   {np.median(ye):6.1f}/{ye.max():5.1f}   {np.median(ti):5.1f}/{ti.max():5.1f}")
