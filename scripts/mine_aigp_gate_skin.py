#!/usr/bin/env python3
"""Mine a new AI-GP gate skin from the eleven recorded laps.

Every recorded frame that shows a gate is a photograph of the real article from
some viewpoint. Detect its four inner corners, solve the homography that maps
them onto a canonical head-on gate face, warp the frame into that canvas, and
median-composite over every view. The result is a de-perspectived,
exposure-averaged photograph of the actual gate — the wordmark, the checker
columns and the sponsor strip are the real graphics, not a hand-painted guess.

Why a new one. The existing ``textures/aigp_gate_face.png`` was mined from the
r003 session — 334 views, one flight, an older payload. This draws on
``data/q2data3``: eleven complete laps, ~17,900 frames, of which the current
YOLO26n detector fires on 96%. More views means the median rejects more
transient junk (motion blur, lens flare, a drone crossing the frame), and more
exposures means the composite is less biased toward one flight's lighting.

Alpha is not painted either — it is the gate's own geometry. The face is a
square annulus, 2.72 m outer with a 1.5 m opening, so the opening is punched
transparent and the frame band is opaque. That is the mask Isaac needs, and it
is exact rather than traced.

    python scripts/mine_aigp_gate_skin.py --out drone_racer/assets/gate/textures/aigp_gate_face_v2.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

DATA = "/home/sim-runner/Q2-Ai-GRAND-PRIX/data/q2data3"
OUTER_M, INNER_M = 2.72, 1.5
CANVAS = 1024


def canonical_inner_corners() -> np.ndarray:
    """The inner opening's four corners on the canonical face, in pixels.

    Order matches the detector's: top-left, top-right, bottom-right,
    bottom-left, seen head-on.
    """
    f = INNER_M / OUTER_M
    lo = CANVAS * (1.0 - f) / 2.0
    hi = CANVAS - lo
    return np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]], np.float32)


def annulus_alpha() -> np.ndarray:
    """Opaque frame band, transparent opening — the gate's real silhouette."""
    a = np.full((CANVAS, CANVAS), 255, np.uint8)
    f = INNER_M / OUTER_M
    lo = int(round(CANVAS * (1.0 - f) / 2.0))
    hi = CANVAS - lo
    a[lo:hi, lo:hi] = 0
    return a


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="*", default=None, help="Default: all good_*.")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--min-area-frac", type=float, default=0.010,
                    help="Reject small, distant gates: they carry few pixels and "
                         "their homography is ill-conditioned, so they blur the "
                         "composite rather than adding to it.")
    ap.add_argument("--max-views", type=int, default=900,
                    help="Median over this many views. Memory, not quality, is "
                         "the limit — 900 x 1024^2 x 3 bytes is ~2.8 GB.")
    args = ap.parse_args()

    import cv2
    sys.path.insert(0, "/home/sim-runner/Q2-Ai-GRAND-PRIX/q2-bc-live")
    sys.path.insert(0, "/home/sim-runner/Q2-Ai-GRAND-PRIX/ai-grand-prix-simulation-qualifier-2")
    from q2perception import ObservationBuilder

    detector = ObservationBuilder().detector
    dst = canonical_inner_corners()
    runs = args.runs or sorted(d for d in os.listdir(DATA) if d.startswith("good_"))

    views: list[np.ndarray] = []
    seen = fired = 0

    for run in runs:
        root = os.path.join(DATA, run)
        fj = os.path.join(root, "frames.jsonl")
        if not os.path.exists(fj):
            continue
        for i, line in enumerate(open(fj)):
            if i % args.stride or len(views) >= args.max_views:
                continue
            fr = json.loads(line)
            img = fr.get("image")
            if not img:
                continue
            path = os.path.join(root, "images", img)
            if not os.path.exists(path):
                continue
            bgr = cv2.imread(path)
            if bgr is None:
                continue
            seen += 1
            H, W = bgr.shape[:2]

            dets = detector.detect(bgr)
            if not dets:
                continue
            # The biggest detection is the nearest gate and carries the most
            # pixels, which is what a skin wants.
            d = max(dets, key=lambda x: getattr(x, "area_px", 0.0))
            if getattr(d, "area_px", 0.0) / float(W * H) < args.min_area_frac:
                continue
            src = np.asarray(d.corners_px, np.float32)
            if src.shape != (4, 2) or not np.isfinite(src).all():
                continue
            fired += 1

            M, _ = cv2.findHomography(src, dst)
            if M is None:
                continue
            warped = cv2.warpPerspective(bgr, M, (CANVAS, CANVAS),
                                         flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT)
            # Exposure-normalise on the frame band only, so a bright sky
            # through the opening does not drag the whole view.
            band = warped[annulus_alpha() > 0]
            m = float(band.mean()) if band.size else 0.0
            if m < 5.0:
                continue
            views.append((warped.astype(np.float32) * (110.0 / m)).clip(0, 255).astype(np.uint8))

        print(f"  {run}: {len(views)} views so far", flush=True)
        if len(views) >= args.max_views:
            break

    if len(views) < 20:
        print(f"only {len(views)} usable views — not enough to composite")
        return 1

    stack = np.stack(views, axis=0)
    face = np.median(stack, axis=0).astype(np.uint8)
    rgba = cv2.cvtColor(face, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = annulus_alpha()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cv2.imwrite(args.out, rgba)
    print(f"\nwrote {args.out}")
    print(f"  {len(views)} median-composited views from {fired} detections "
          f"over {seen} frames ({100*fired/max(seen,1):.0f}% usable)")
    print(f"  alpha is the exact 2.72 m / 1.5 m annulus, not a traced mask")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
