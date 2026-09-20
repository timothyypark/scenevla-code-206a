"""Fine-tune the deployed YOLO-pose gate detector (or evaluate checkpoints) on Isaac FPV frames.

The deployed checkpoint (yolo26n-pose-gate.pt: yolo26n-pose fine-tuned 100 epochs at 640 on synthetic garage frames)
merges the stacked double gate into one tall frame. This continues it, at a tenth of the original learning rate, on
frames recorded by the learning-free pilot (scripts/eval_pilot.py --dump_yolo_dataset) where both gates of the pair
carry their own label.

    python drone_racer/training/train_yolo_gate.py --data data.yaml --weights old.pt --out runs --name stacked_v1 --epochs 30
    python drone_racer/training/train_yolo_gate.py --data data.yaml --val old.pt new.pt
"""
import argparse
import json
import os

import torch
from ultralytics import YOLO


def evaluate(weights, data, imgsz, batch, device):
    m = YOLO(weights)
    r = m.val(data=data, imgsz=imgsz, batch=batch, device=device, plots=False, verbose=False, split="val")
    out = {"weights": weights, "box_map50": float(r.box.map50), "box_map": float(r.box.map),
           "pose_map50": float(r.pose.map50), "pose_map": float(r.pose.map)}
    print("[yolo-val] " + json.dumps(out), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default="")
    ap.add_argument("--out", default="runs/yolo_ft")
    ap.add_argument("--name", default="stacked_v1")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--device", default="0")
    ap.add_argument("--val", nargs="*", default=None, help="only evaluate these checkpoints on the data's val split")
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    if args.val is not None:
        for w in args.val:
            evaluate(w, args.data, args.imgsz, args.batch, args.device)
        return
    model = YOLO(args.weights)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device, workers=args.workers,
                project=args.out, name=args.name, exist_ok=True, pretrained=True, optimizer="AdamW", lr0=args.lr0, lrf=0.1,
                cos_lr=True, warmup_epochs=1.0, weight_decay=0.0005, patience=args.patience, close_mosaic=5, mosaic=1.0,
                fliplr=0.5, degrees=0.0, scale=0.5, translate=0.1, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, plots=False, val=True,
                seed=0, deterministic=False, verbose=False)
    best = os.path.join(args.out, args.name, "weights", "best.pt")
    print(f"[yolo-train] best -> {best}", flush=True)
    evaluate(args.weights, args.data, args.imgsz, args.batch, args.device)
    evaluate(best, args.data, args.imgsz, args.batch, args.device)


if __name__ == "__main__":
    main()
