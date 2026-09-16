#!/usr/bin/env python3
"""RSI rail for the physical course from the minimum-time line.

Turns tracks/aigp_physical_line.json (tools/optimize_physical_line.py: one closed lap through
G0 lower, S0, G0 upper, G1..G3, S3, G4..G9) into the reset-rail format GateTargetingCommand reads
(`rail_json`: tau, p_enu, v_enu, yaw, quat_wxyz, omega_flu, next_gate, pad_idx), laid out over the
whole 2-lap race sequence of the track YAML so every target index has states:

  pad (start box, at rest, target 0 = G9) -> start leg (Bezier start -> G9) -> G9 -> G0 lower
  -> lap 1 -> lap 2 (the line's segments repeated, target index = race-sequence index).

Speeds are the point-mass profile times --speed-scale (a policy is slower than the bound).
Attitude is differential flatness (thrust along a + g, yaw along the horizontal velocity), body
rates from consecutive attitudes. The rail reset jitters position, attitude and velocity.

    python tools/build_physical_rail.py tracks/aigp_physical_line.json tracks/aigp_physical_2lap.yaml \
        tracks/aigp_physical_rail.json --speed-scale 0.85
"""
import argparse, json, math
import numpy as np
import yaml

G = 9.81
ap = argparse.ArgumentParser()
ap.add_argument("line"); ap.add_argument("track"); ap.add_argument("out")
ap.add_argument("--speed-scale", type=float, default=0.85)
ap.add_argument("--pad-samples", type=int, default=20)
ap.add_argument("--tilt-max-deg", type=float, default=40.0)
ap.add_argument("--speed-cap", type=float, default=0.0, help="clip rail speed to this (m/s); 0 = no cap")
a = ap.parse_args()

L = json.load(open(a.line))
T = yaml.safe_load(open(a.track))
pts = np.array(L["line"])[:, :4]                       # x, y, z, v  (30 samples per segment)
K = len(L["knots"]); SEG = len(pts) // K
knot_names = [k["name"] for k in L["knots"]]           # G0 lower, S0 shadow, G0 upper, G1.., G9
name_to_id = {"G0 lower": "G0", "S0 shadow": "S0", "G0 upper": "G0-upper", "S3 shadow": "S3"}
knot_ids = [name_to_id.get(n, n) for n in knot_names]
seq = [T["gates"][k]["id"] for k in sorted(T["gates"], key=lambda s: int(s))]
start = np.array(T["robot_init_pos"], float); start_yaw = math.radians(T.get("robot_init_yaw_deg", 0.0))

# ---- race path: list of (xyz, v, target_seq_index) ---------------------------------------------
P, V, NG = [], [], []

# start leg: cubic Bezier from the start box (heading start_yaw) into the line's G9 knot
g9k = knot_ids.index("G9")
p9 = np.array(L["knots"][g9k]["p"]); d9 = np.array(L["knots"][g9k]["dir"])
dist = np.linalg.norm(p9 - start)
h0 = np.array([math.cos(start_yaw), math.sin(start_yaw), 0.0])
B = [start, start + dist / 3 * h0, p9 - dist / 3 * d9, p9]
v9 = pts[g9k * SEG, 3] * a.speed_scale
for s in np.linspace(0, 1, 30, endpoint=False):
    q = (1 - s) ** 3 * B[0] + 3 * (1 - s) ** 2 * s * B[1] + 3 * (1 - s) * s ** 2 * B[2] + s ** 3 * B[3]
    along = s * dist
    P.append(q); V.append(min(v9, math.sqrt(2 * 0.5 * 2.5 * G * max(along, 0.0)) + 0.3)); NG.append(0)

# Gate events along the closed line: real gates sit at their knot (segment start), shadow gates
# at the line sample they were read off (L["shadows"][*]["line_index"]), NOT at the optimizer's
# free knot -- a sample past S0 on the way to the free knot must already be flying at G0 upper.
events = {}
for k, kid in enumerate(knot_ids):
    if kid not in ("S0", "S3"):
        events[kid] = k * SEG
for sh in L["shadows"]:
    events[sh["id"]] = int(sh["line_index"])
n_line = len(pts)
k = 1                                                   # seq[0] = G9 is crossed at the end of the start leg
while k < len(seq):
    j0, j1 = events[seq[k - 1]], events[seq[k]]
    idx = [(j0 + t) % n_line for t in range((j1 - j0) % n_line)]
    s = pts[idx]
    P.extend(s[:, :3]); V.extend(s[:, 3] * a.speed_scale); NG.extend([k] * len(s))
    k += 1
P = np.array(P); V = np.array(V); NG = np.array(NG, dtype=int)
if a.speed_cap > 0:
    V = np.minimum(V, a.speed_cap)

# ---- time, velocity vectors, acceleration --------------------------------------------------------
seg_len = np.linalg.norm(np.diff(P, axis=0), axis=1)
vmid = np.maximum(0.5 * (V[:-1] + V[1:]), 0.3)
tau = np.concatenate([[0.0], np.cumsum(seg_len / vmid)])
tang = np.gradient(P, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True).clip(1e-6)
vel = tang * V[:, None]
acc = np.gradient(vel, tau, axis=0)
ker = np.ones(7) / 7.0                                   # finite differences are noisy at segment joins
acc = np.stack([np.convolve(np.pad(acc[:, j], 3, mode="edge"), ker, mode="valid") for j in range(3)], axis=1)
TILT_MAX = math.radians(a.tilt_max_deg)

# ---- attitude by differential flatness, body rates from consecutive attitudes -----------------
def quat_from_R(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z]); return q / np.linalg.norm(q)

yaws, Rs = [], []
last_yaw = start_yaw
for i in range(len(P)):
    vh = vel[i, :2]
    yaw = math.atan2(vh[1], vh[0]) if np.linalg.norm(vh) > 0.4 else last_yaw
    last_yaw = yaw
    f = acc[i] + np.array([0, 0, G])
    f[2] = max(f[2], 0.3 * G)                            # never spawn in free fall or inverted
    fh = np.linalg.norm(f[:2])
    if fh > f[2] * math.tan(TILT_MAX):                   # a racing policy's envelope, not the point mass's 2.5 g
        f[:2] *= f[2] * math.tan(TILT_MAX) / fh
    zb = f / np.linalg.norm(f)
    xc = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    yb = np.cross(zb, xc); yb /= np.linalg.norm(yb); xb = np.cross(yb, zb)
    Rs.append(np.stack([xb, yb, zb], axis=1)); yaws.append(yaw)
pad = list(range(a.pad_samples))
# pad samples: at rest, level, facing the start heading, target G9
Rpad = np.array([[math.cos(start_yaw), -math.sin(start_yaw), 0], [math.sin(start_yaw), math.cos(start_yaw), 0], [0, 0, 1]])
P = np.concatenate([np.repeat(start[None], a.pad_samples, 0), P]); vel = np.concatenate([np.zeros((a.pad_samples, 3)), vel])
Rs = [Rpad] * a.pad_samples + Rs; yaws = [start_yaw] * a.pad_samples + yaws
NG = np.concatenate([np.zeros(a.pad_samples, int), NG]); tau = np.concatenate([np.zeros(a.pad_samples), tau + 0.5])
omega = np.zeros((len(P), 3))
for i in range(a.pad_samples, len(P) - 1):
    dt = max(tau[i + 1] - tau[i], 1e-3)
    dR = Rs[i].T @ Rs[i + 1]
    ang = math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2)))
    if ang > 1e-6:
        w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) * ang / (2 * math.sin(ang))
        omega[i] = w / dt
omega = np.clip(omega, [-1.65, -1.65, -1.30], [1.65, 1.65, 1.30])
quat = np.array([quat_from_R(R) for R in Rs])

out = {"tau": tau.round(4).tolist(), "p_enu": P.round(4).tolist(), "v_enu": vel.round(4).tolist(),
       "yaw": np.round(yaws, 4).tolist(), "quat_wxyz": quat.round(5).tolist(), "omega_flu": omega.round(4).tolist(),
       "next_gate": NG.tolist(), "pad_idx": pad,
       "meta": {"source": a.line, "track": a.track, "speed_scale": a.speed_scale, "tilt_max_deg": a.tilt_max_deg, "speed_cap": a.speed_cap, "sequence": seq,
                "note": "RSI rail from the minimum-time line; build_physical_rail.py"}}
json.dump(out, open(a.out, "w"))
cnt = np.bincount(NG, minlength=len(seq))
tilt = np.degrees(np.arccos(np.clip([R[2, 2] for R in Rs], -1, 1)))
print(f"wrote {a.out}: {len(P)} samples, {len(seq)} targets, samples/target min {cnt.min()} max {cnt.max()}, "
      f"speed max {np.linalg.norm(vel, axis=1).max():.1f} m/s, tilt max {tilt.max():.0f} deg, |omega| max {np.abs(omega).max(0).round(2)}")
