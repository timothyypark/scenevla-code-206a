"""What does the deployed YOLO pose gate checkpoint contain, and how do its boxes relate to its keypoints?"""
import glob
import sys

import numpy as np
import torch
from ultralytics import YOLO

path, rec = sys.argv[1], sys.argv[2]
m = YOLO(path)
ck = m.ckpt or {}
ta = ck.get("train_args", {})
print("names", m.names, "task", m.task)
print("kpt_shape", getattr(m.model, "kpt_shape", None), "yaml", str(m.model.yaml)[:300] if hasattr(m.model, "yaml") else None)
print("train_args:", {k: ta.get(k) for k in ("data", "imgsz", "epochs", "batch", "lr0", "lrf", "model", "pretrained", "fliplr", "mosaic", "degrees", "scale", "kobj", "pose", "box", "freeze", "optimizer") if k in ta})
print("date", ck.get("date"), "version", ck.get("version"), "epoch", ck.get("epoch"))
shards = sorted(glob.glob(f"{rec}/shard_*.npz"))[:1]
d = np.load(shards[0])
rgb = d["rgb"][::10][:200]
frames = [np.ascontiguousarray(f[..., ::-1]) for f in rgb]          # BGR for ultralytics
res = m.predict(frames, imgsz=640, conf=0.25, verbose=False, device=0)
rw, rh, rx, ry, n = [], [], [], [], 0
for r in res:
    if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
        continue
    k = r.keypoints.xy.cpu().numpy()
    b = r.boxes.xyxy.cpu().numpy()
    for kk, bb in zip(k, b):
        if (kk == 0).all():
            continue
        kw, kh = kk[:, 0].max() - kk[:, 0].min(), kk[:, 1].max() - kk[:, 1].min()
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        if kw > 5 and kh > 5:
            rw.append(bw / kw); rh.append(bh / kh)
            rx.append(((bb[0] + bb[2]) / 2 - kk[:, 0].mean()) / kw); ry.append(((bb[1] + bb[3]) / 2 - kk[:, 1].mean()) / kh)
            n += 1
print(f"{n} detections on {len(frames)} frames: box/keypoint-extent width ratio med {np.median(rw):.2f} (p10 {np.percentile(rw, 10):.2f} p90 {np.percentile(rw, 90):.2f}),"
      f" height ratio med {np.median(rh):.2f}; box centre offset / extent x {np.median(rx):+.2f} y {np.median(ry):+.2f}")
print("outer/inner frame ratio of the physical gate: 2.7/1.5 =", 2.7 / 1.5)
