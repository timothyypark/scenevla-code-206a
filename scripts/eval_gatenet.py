"""GateNet (frame segmentation, ONNX) as a gate-corner source, against the YOLO-pose detector, on labelled Isaac frames.

Frames + labels come from eval_pilot.py --dump_yolo_dataset (640x360 JPEG, one label row per gate: outer-frame box and
the four inner corners TL,TR,BR,BL). GateNet's mask is the gate FRAME; each hole in a frame blob is an opening, its
contour's 4-corner polygon gives the inner corners. For the stacked double gate the two openings are two holes of one
blob, so they separate naturally. Each candidate is matched to the nearest labelled gate (centroid within a third of
the labelled edge); corner pixel error and the position error of SQPNP on the candidate vs SQPNP on the label corners
(the 1.5 m inner square) are reported per group: stacked-pair gates vs the others, by range.

    python scripts/eval_gatenet.py --onnx gatenet.onnx --data DIR [DIR ...] --yolo old.pt [--max 1500] [--thresh 0.5]
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

H0 = 0.75
OBJ = np.array([[-H0, H0, 0.0], [H0, H0, 0.0], [H0, -H0, 0.0], [-H0, -H0, 0.0]], dtype=np.float64)


def canon(c):
    c = np.asarray(c, dtype=np.float64)
    ctr = c.mean(0)
    ang = np.arctan2(c[:, 1] - ctr[1], c[:, 0] - ctr[0])
    return c[np.argsort(ang)]                       # TL(-135), TR(-45), BR(45), BL(135)


def pnp(c, K):
    ok, r, t = cv2.solvePnP(OBJ, np.ascontiguousarray(c, dtype=np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
    return np.asarray(t, dtype=np.float64).reshape(3) if ok else None


def load_labels(path, W, H):
    out = []
    for ln in open(path):
        v = ln.split()
        if len(v) < 17:
            continue
        kp = np.array([[float(v[5 + 3 * k]) * W, float(v[6 + 3 * k]) * H] for k in range(4)])
        out.append(canon(kp))
    return out


def _refine_quad(contour, approx):
    """Sub-pixel corners: fit a line to the contour points between consecutive polygon vertices, intersect neighbours."""
    pts = contour.reshape(-1, 2).astype(np.float64)
    n = len(pts)
    vidx = [int(np.argmin(np.linalg.norm(pts - v, axis=1))) for v in approx]
    order = np.argsort(vidx)
    vidx = [vidx[o] for o in order]
    lines = []
    for a in range(4):
        i0, i1 = vidx[a], vidx[(a + 1) % 4]
        seg = pts[i0:i1 + 1] if i1 >= i0 else np.concatenate([pts[i0:], pts[:i1 + 1]])
        if len(seg) > 4:
            seg = seg[1:-1]                        # drop the vertex pixels themselves (rounded corners)
        if len(seg) < 2:
            return None
        vx, vy, x0, y0 = cv2.fitLine(seg.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        lines.append((float(vx), float(vy), float(x0), float(y0)))
    out = []
    for a in range(4):
        vx1, vy1, x1, y1 = lines[(a - 1) % 4]
        vx2, vy2, x2, y2 = lines[a]
        den = vx1 * vy2 - vy1 * vx2
        if abs(den) < 1e-9:
            return None
        t = ((x2 - x1) * vy2 - (y2 - y1) * vx2) / den
        out.append([x1 + t * vx1, y1 + t * vy1])
    out = np.array(out)
    if np.linalg.norm(out - canon(approx.reshape(4, 2)), axis=1).max() > 6.0:
        return None                                # the fit wandered off the polygon: keep the polygon
    return out


def gatenet_corners(mask, min_area=40.0, refine=True):
    """Inner-corner quads from the holes of frame blobs (RETR_CCOMP: holes are children of outer contours).

    A hole must be convex-ish (its 4-corner polygon covers >= 75% of the contour area), not too elongated
    (aspect <= 4) and at least ``min_area`` px^2. Corners come from line fits to the hole's sides when ``refine``.
    """
    cnts, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    quads = []
    if hier is None:
        return quads
    for i, c in enumerate(cnts):
        if hier[0][i][3] < 0:                      # outer contour of a blob, not a hole
            continue
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        peri = cv2.arcLength(c, True)
        ap = None
        for eps in (0.02, 0.04, 0.06, 0.08, 0.1):
            cand = cv2.approxPolyDP(c, eps * peri, True)
            if len(cand) == 4:
                ap = cand
                break
        if ap is None:
            continue
        q = ap.reshape(4, 2).astype(np.float64)
        if cv2.contourArea(ap) < 0.75 * area or not cv2.isContourConvex(ap):
            continue
        e = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1)
        if e.max() > 4.0 * max(e.min(), 1e-6):
            continue
        r = _refine_quad(c, ap.reshape(4, 2).astype(np.float64)) if refine else None
        quads.append(canon(r if r is not None else q))
    return quads


class GateNetOnnx:
    def __init__(self, path):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(path, so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.in_name, self.shape = inp.name, inp.shape
        self.out_names = [o.name for o in self.sess.get_outputs()]
        print(f"[gatenet] input {inp.name} {inp.shape} {inp.type}; outputs {[(o.name, o.shape) for o in self.sess.get_outputs()]}", flush=True)
        self.h = int(self.shape[2]) if isinstance(self.shape[2], int) else None
        self.w = int(self.shape[3]) if isinstance(self.shape[3], int) else None
        self.nchw = True

    def __call__(self, bgr):
        H, W = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.h and self.w and (self.h, self.w) != (H, W):
            rgb = cv2.resize(rgb, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        x = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        outs = self.sess.run(None, {self.in_name: x})
        y = outs[0]                                  # highest-resolution map first (deep supervision y0)
        y = np.asarray(y)
        while y.ndim > 2:
            y = y[0]
        if y.min() < 0.0 or y.max() > 1.0:
            y = 1.0 / (1.0 + np.exp(-y))             # logits -> probability
        if y.shape != (H, W):
            y = cv2.resize(y, (W, H), interpolation=cv2.INTER_LINEAR)
        return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--data", nargs="+", required=True, help="dataset dirs with images/ and labels/")
    ap.add_argument("--yolo", default="")
    ap.add_argument("--max", type=int, default=1500)
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--stacked_tags", default="", help="unused; stacked gates are recognised by the label's meta")
    ap.add_argument("--save_examples", default="", help="directory for a few overlay images")
    ap.add_argument("--hfov", type=float, default=75.0)
    args = ap.parse_args()
    W, H = 640, 360
    f = 320.0 / np.tan(np.radians(args.hfov) / 2.0)
    K = np.array([[f, 0.0, 320.0], [0.0, f, 180.0], [0.0, 0.0, 1.0]])
    items = []
    for d in args.data:
        for im in sorted(glob.glob(os.path.join(d, "images", "*.jpg"))):
            lb = os.path.join(d, "labels", os.path.basename(im)[:-4] + ".txt")
            if os.path.exists(lb):
                items.append((im, lb))
    rng = np.random.default_rng(0)
    if len(items) > args.max:
        items = [items[i] for i in sorted(rng.choice(len(items), args.max, replace=False))]
    print(f"{len(items)} labelled frames", flush=True)
    net = GateNetOnnx(args.onnx)
    yolo = None
    if args.yolo:
        from ultralytics import YOLO
        yolo = YOLO(args.yolo)
    stats = {"gatenet": [], "yolo": []}
    n_lab = 0
    n_ex = 0
    if args.save_examples:
        os.makedirs(args.save_examples, exist_ok=True)
    for im, lb in items:
        bgr = cv2.imread(im)
        labs = load_labels(lb, W, H)
        n_lab += len(labs)
        if not labs:
            continue
        lab_t = [pnp(c, K) for c in labs]
        lab_edge = [float(np.linalg.norm(np.roll(c, -1, 0) - c, axis=1).mean()) for c in labs]
        cands = {"gatenet": gatenet_corners(net(bgr) > args.thresh)}
        if yolo is not None:
            r = yolo.predict(bgr, imgsz=640, conf=0.25, verbose=False, device=0)[0]
            ys = []
            if r.keypoints is not None and r.boxes is not None and len(r.boxes):
                kc = r.keypoints.conf
                for kk, cc in zip(r.keypoints.xy.cpu().numpy(), (kc.cpu().numpy() if kc is not None else np.ones((len(r.boxes), 4)))):
                    if (cc >= 0.15).all():
                        ys.append(canon(kk))
            cands["yolo"] = ys
        for name, qs in cands.items():
            used = set()
            for q in qs:
                qc = q.mean(0)
                best, bi = 1e9, -1
                for i, c in enumerate(labs):
                    dd = float(np.linalg.norm(c.mean(0) - qc))
                    if dd < best:
                        best, bi = dd, i
                if bi < 0 or best > lab_edge[bi] / 3.0 or bi in used:
                    stats[name].append({"fp": 1})
                    continue
                used.add(bi)
                cpx = float(np.linalg.norm(labs[bi] - q, axis=1).mean())
                t = pnp(q, K)
                t0 = lab_t[bi]
                err = float(np.linalg.norm(t - t0)) if (t is not None and t0 is not None) else float("nan")
                stats[name].append({"i": bi, "cpx": cpx, "err": err, "rng": float(np.linalg.norm(t0)) if t0 is not None else float("nan"),
                                    "edge": lab_edge[bi], "stacked": int(os.path.basename(im).split("_")[0] == "x")})
            for i in range(len(labs)):
                if i not in used:
                    stats[name].append({"miss": 1, "rng": float(np.linalg.norm(lab_t[i])) if lab_t[i] is not None else float("nan"), "edge": lab_edge[i]})
        if args.save_examples and n_ex < 24 and len(labs) >= 2:
            vis = bgr.copy()
            m = (net(bgr) > args.thresh).astype(np.uint8) * 255
            vis[m > 0] = (0.5 * vis[m > 0] + np.array([0, 0, 127])).astype(np.uint8)
            for c in labs:
                cv2.polylines(vis, [c.astype(np.int32)], True, (0, 255, 0), 1)
            for q in cands["gatenet"]:
                cv2.polylines(vis, [q.astype(np.int32)], True, (255, 0, 255), 2)
            for q in cands.get("yolo", []):
                cv2.polylines(vis, [q.astype(np.int32)], True, (0, 255, 255), 1)
            cv2.imwrite(os.path.join(args.save_examples, f"ex_{n_ex:02d}.jpg"), vis)
            n_ex += 1
    for name, st in stats.items():
        if not st:
            continue
        m = [s for s in st if "cpx" in s]
        miss = sum(1 for s in st if "miss" in s)
        fp = sum(1 for s in st if "fp" in s)
        print(f"\n== {name}: labelled gates {n_lab}, matched {len(m)}, missed {miss}, unmatched candidates {fp}")
        for lo, hi in ((0, 2.5), (2.5, 4), (4, 6), (6, 9), (9, 15), (15, 60)):
            mm = [s for s in m if lo <= s["rng"] < hi]
            nn = sum(1 for s in st if ("miss" in s or "cpx" in s) and lo <= s.get("rng", -1) < hi)
            if not nn:
                continue
            cp = np.array([s["cpx"] for s in mm]) if mm else np.array([np.nan])
            er = np.array([s["err"] for s in mm]) if mm else np.array([np.nan])
            print(f"  {lo:4.1f}-{hi:<4.1f} m  detected {len(mm):5d}/{nn:5d} ({100 * len(mm) / nn:5.1f}%)  corner px med {np.nanmedian(cp):5.1f} p90 {np.nanpercentile(cp, 90):5.1f}"
                  f"  pos err med {np.nanmedian(er):.3f} p90 {np.nanpercentile(er, 90):.3f} m")
    json.dump(stats, open(os.path.join(args.save_examples or ".", "eval_gatenet_stats.json"), "w"))


if __name__ == "__main__":
    main()
