"""GateNet smoke test on recorded GatePoseNet shards (320x192 frames with the inner corners of 8 gates labelled).

    python drone_racer/perception/smoke_gatenet_shards.py <record dir> <gatenet.onnx> [thresh] [montage.jpg]
Corner errors are reported in 640-px-wide equivalents (x2). Stacked = gate indices 1,2,12,13,23 (the double gate).
"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from eval_gatenet import GateNetOnnx, canon, gatenet_corners  # noqa: E402

rec, onnx = sys.argv[1], sys.argv[2]
thresh = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
montage = sys.argv[4] if len(sys.argv) > 4 else ""
STACKED = {1, 2, 12, 13, 23}
net = GateNetOnnx(onnx)
stats, tiles, cover = [], [], []
for sh in sorted(glob.glob(f"{rec}/shard_*.npz"))[:3]:
    d = np.load(sh)
    rgb, inner, front, gidx, pos = d["rgb"], d["inner"], d["front"], d["gate_idx"], d["pos"]
    for i in range(0, len(rgb), 5):
        img = rgb[i][..., :3]
        Hh, Ww = img.shape[:2]
        bgr = np.ascontiguousarray(img[..., ::-1])
        prob = net(bgr)
        if not cover:
            print(f"[gatenet] first frame prob min {prob.min():.3f} max {prob.max():.3f} mean {prob.mean():.3f}", flush=True)
        m = prob > thresh
        cover.append(float(m.mean()))
        quads = gatenet_corners(m, min_area=12)
        labs = []
        for k in range(8):
            c = inner[i, k] * np.array([Ww, Hh])
            if front[i, k] and (c[:, 0] >= 0).all() and (c[:, 0] < Ww).all() and (c[:, 1] >= 0).all() and (c[:, 1] < Hh).all():
                labs.append((int(gidx[i, k]), canon(c), float(np.linalg.norm(pos[i, k]))))
        used = set()
        for q in quads:
            best, bi = 1e9, -1
            for li, (k, c, r) in enumerate(labs):
                dd = float(np.linalg.norm(c.mean(0) - q.mean(0)))
                if dd < best:
                    best, bi = dd, li
            if bi >= 0 and bi not in used:
                k, c, r = labs[bi]
                edge = float(np.linalg.norm(np.roll(c, -1, 0) - c, axis=1).mean())
                if best < max(5.0, edge / 3.0):
                    used.add(bi)
                    stats.append((k in STACKED, r, 1, 2.0 * float(np.linalg.norm(c - q, axis=1).mean())))
                    continue
            stats.append((False, np.nan, -1, np.nan))            # unmatched candidate
        for li, (k, c, r) in enumerate(labs):
            if li not in used:
                stats.append((k in STACKED, r, 0, np.nan))
        if montage and len(tiles) < 12 and labs and (any(k in STACKED for k, _, _ in labs) or len(tiles) < 4):
            vis = cv2.resize(bgr, (Ww * 2, Hh * 2), interpolation=cv2.INTER_LINEAR)
            mm = cv2.resize(m.astype(np.uint8), (Ww * 2, Hh * 2), interpolation=cv2.INTER_NEAREST) > 0
            vis[mm] = (0.45 * vis[mm] + np.array([0, 0, 140])).astype(np.uint8)
            for k, c, r in labs:
                cv2.polylines(vis, [(c * 2).astype(np.int32)], True, (0, 255, 0), 1)
            for q in quads:
                cv2.polylines(vis, [(q * 2).astype(np.int32)], True, (255, 0, 255), 2)
            cv2.putText(vis, f"{os.path.basename(sh)}:{i} gates {[k for k, _, _ in labs]}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
            tiles.append(vis)
print(f"mask coverage: mean {np.mean(cover):.3f} of pixels above {thresh}")
st = np.array([(s, r, det, cp) for s, r, det, cp in stats], dtype=float)
fp = int((st[:, 2] == -1).sum())
print(f"labelled gates {int((st[:, 2] >= 0).sum())}, unmatched candidates {fp}")
for name, sm in (("stacked pair", st[:, 0] == 1), ("other gates", st[:, 0] == 0)):
    print(f"== {name}")
    for lo, hi in ((0, 2.5), (2.5, 4), (4, 6), (6, 9), (9, 15), (15, 60)):
        m = sm & (st[:, 2] >= 0) & (st[:, 1] >= lo) & (st[:, 1] < hi)
        if not m.any():
            continue
        det = st[m, 2] == 1
        cp = st[m & (st[:, 2] == 1), 3]
        print(f"  {lo:4.1f}-{hi:<4.1f} m  n {int(m.sum()):5d}  detected {100 * det.mean():5.1f}%  corner px (640-equiv) med {np.nanmedian(cp) if len(cp) else float('nan'):5.1f}"
              f" p90 {np.nanpercentile(cp, 90) if len(cp) else float('nan'):5.1f}")
if montage and tiles:
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles), 3)]
    cv2.imwrite(montage, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("montage", montage)
