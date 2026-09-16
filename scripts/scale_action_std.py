#!/usr/bin/env python
"""Shrink a checkpoint's exploration std for a warm-started PPO fine-tune.

model_3645's converged std (~0.11 per action) is fine for the deterministic
mean the race is flown with, but PPO ROLLOUTS sample from it, and at 13 m/s
that much per-step noise crashes the rollouts (diag, Sep 8): every fine-tune
that started from this checkpoint began from ~0-gate data. This writes a copy
whose log_std is shifted so the sampled rollouts complete laps, leaving every
other tensor (weights, normalizers) untouched.

    python scripts/scale_action_std.py IN.pt OUT.pt --scale 0.25
    python scripts/scale_action_std.py IN.pt OUT.pt --std 0.03
"""
import argparse, math, torch

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--scale", type=float, help="multiply the current std by this")
g.add_argument("--std", type=float, help="set every action's std to this value")
a = ap.parse_args()

ck = torch.load(a.src, map_location="cpu", weights_only=False)
sd = ck["model_state_dict"]
if "log_std" in sd:
    before = sd["log_std"].exp()
    sd["log_std"] = (before * a.scale).log() if a.scale else torch.full_like(sd["log_std"], math.log(a.std))
    after = sd["log_std"].exp()
elif "std" in sd:
    before = sd["std"].clone()
    sd["std"] = before * a.scale if a.scale else torch.full_like(before, a.std)
    after = sd["std"]
else:
    raise SystemExit("no log_std/std in checkpoint")
torch.save(ck, a.dst)
print(f"std {before.numpy().round(4)} -> {after.numpy().round(4)}  saved {a.dst}")
