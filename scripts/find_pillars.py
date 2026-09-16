"""Measure the orange pillars on the contestant map. Calibrate pixels -> feet with the ten known gate centres."""
import sys

import cv2
import numpy as np

GATES_FT = [(12.0, 71.0), (16.0, 39.0), (40.0, 17.0), (72.0, 40.0), (66.0, 70.0),
            (41.0, 86.0), (70.5, 106.6), (60.0, 129.0), (39.7, 147.7), (13.0, 110.0)]
img = cv2.imread(sys.argv[1])
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)


def blobs(mask, min_area):
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, ce = cv2.connectedComponentsWithStats(mask, 8)
    return [(st[i, cv2.CC_STAT_AREA], st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT], ce[i])
            for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_area]


bars = blobs(cv2.inRange(hsv, (88, 90, 170), (105, 255, 255)), 300)      # light blue gate bars
bars = [b for b in bars if max(b[1], b[2]) / max(min(b[1], b[2]), 1) > 2.0]   # elongated -> a bar, not the racing line
print(f"gate-bar candidates: {len(bars)}")
P = np.array([b[3] for b in bars])
G = np.array(GATES_FT)
# rough affine from the two bounding boxes, then refine by nearest-neighbour matching
for it in range(6):
    if it == 0:
        sx = (P[:, 0].max() - P[:, 0].min()) / (G[:, 0].max() - G[:, 0].min())
        sy = (P[:, 1].max() - P[:, 1].min()) / (G[:, 1].max() - G[:, 1].min())
        A = np.array([[sx, 0], [0, sy]])
        t = np.array([P[:, 0].min() - sx * G[:, 0].min(), P[:, 1].min() - sy * G[:, 1].min()])
    pred = G @ A.T + t
    pairs = []
    for gi, p in enumerate(pred):
        j = int(np.argmin(np.linalg.norm(P - p, axis=1)))
        if np.linalg.norm(P[j] - p) < 60:
            pairs.append((gi, j))
    if len(pairs) < 4:
        print("calibration failed: only", len(pairs), "matches")
        sys.exit(1)
    M = np.array([[G[gi, 0], G[gi, 1], 1] for gi, _ in pairs])
    sol_x, *_ = np.linalg.lstsq(M, np.array([P[j, 0] for _, j in pairs]), rcond=None)
    sol_y, *_ = np.linalg.lstsq(M, np.array([P[j, 1] for _, j in pairs]), rcond=None)
    A = np.array([[sol_x[0], sol_x[1]], [sol_y[0], sol_y[1]]])
    t = np.array([sol_x[2], sol_y[2]])
res = [np.linalg.norm(P[j] - (G[gi] @ A.T + t)) for gi, j in pairs]
print(f"calibrated on {len(pairs)} gates, residual median {np.median(res):.1f} px, max {max(res):.1f} px")
Ainv = np.linalg.inv(A)
print(f"scale: {1 / np.linalg.norm(A[0]):.3f} ft/px x, {1 / np.linalg.norm(A[1]):.3f} ft/px y")
print(f"{'area':>7} {'w':>4} {'h':>4} {'X_ft':>7} {'Y_ft':>7} {'x_m':>7} {'y_m':>8}  kind")
out = []
for a, w, h, c in sorted(blobs(cv2.inRange(hsv, (5, 120, 150), (25, 255, 255)), 200), key=lambda b: -b[0]):
    X, Y = (np.array(c) - t) @ Ainv.T
    kind = "PILLAR" if 0.75 < w / max(h, 1) < 1.35 and a > 1500 else "marker"
    out.append((a, w, h, X, Y, kind))
    print(f"{a:>7} {w:>4} {h:>4} {X:7.1f} {Y:7.1f} {X * 0.3048:7.3f} {-Y * 0.3048:8.3f}  {kind}")
pil = [o for o in out if o[5] == "PILLAR"]
if pil:
    dia_ft = np.mean([o[1] for o in pil]) / np.linalg.norm(A[0])
    print(f"# {len(pil)} pillars; drawn symbol diameter ~{dia_ft:.1f} ft ({dia_ft * 0.3048:.2f} m) - symbol size, not a measurement")
