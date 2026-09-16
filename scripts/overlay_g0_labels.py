"""Draw the true (map) inner/outer corners of the target gate on recorded FPV frames: stacked G0 vs G9."""
import glob
import sys

import cv2
import numpy as np

rec = sys.argv[1]
out = sys.argv[2]
shards = sorted(glob.glob(f"{rec}/shard_*.npz"))
first = np.load(shards[0])
print("keys", {k: first[k].shape for k in first.files})


def key(d, *names):
    for n in names:
        for k in d.files:
            if k == n:
                return k
    for n in names:
        for k in d.files:
            if n in k:
                return k
    raise KeyError(names)


want = {1: 8, 0: 4}   # gate index -> frames wanted (1 = lower G0, 0 = G9)
picked = {g: [] for g in want}
for sh in shards:
    d = np.load(sh)
    gi = d[key(d, "gate_idx")][:, 0].astype(int)
    pos = d[key(d, "pos")][:, 0]
    rng = np.linalg.norm(pos, axis=-1)
    inner = d[key(d, "inner")][:, 0]
    ok_in = np.all((inner >= 0.02) & (inner <= 0.98), axis=(-1, -2))
    need = [g for g in want if len(picked[g]) < want[g]]
    if not need:
        break
    rgb = None
    for g in need:
        idx = np.nonzero((gi == g) & (rng > 3.5) & (rng < 6.0) & ok_in)[0]
        if len(idx) == 0:
            continue
        if rgb is None:
            rgb = d[key(d, "rgb", "image")]
            outer = d[key(d, "outer")][:, 0]
        for i in idx[:: max(1, len(idx) // (want[g] - len(picked[g]) + 1))][: want[g] - len(picked[g])]:
            picked[g].append((rgb[i].copy(), inner[i].copy(), outer[i].copy(), float(rng[i]), sh.split("/")[-1], int(i)))
tiles = []
for g, items in picked.items():
    for img, inn, outr, r, sh, i in items:
        im = np.ascontiguousarray(img[..., :3]).astype(np.uint8)
        im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
        im = cv2.resize(im, (640, 384), interpolation=cv2.INTER_LINEAR)
        H, W = im.shape[:2]
        for poly, col in ((inn, (0, 255, 0)), (outr, (0, 0, 255))):
            p = np.round(poly * np.array([W, H])).astype(np.int32)
            cv2.polylines(im, [p], True, col, 2)
            for k, pt in enumerate(p):
                cv2.circle(im, tuple(int(x) for x in pt), 4, col, -1)
        cv2.putText(im, f"{'G0 lower' if g == 1 else 'G9'} r={r:.1f} m {sh}:{i}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        tiles.append(im)
    print(f"gate {g}: {len(items)} frames")
while len(tiles) % 3:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles), 3)]
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
print("wrote", out)
