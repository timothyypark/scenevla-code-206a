#!/usr/bin/env python3
"""Make a converged checkpoint trainable again on a changed task.

Warm-starting the v12 course run from the v11 run's ``model_2550.pt`` is worth
doing — the weights are 5.4 billion steps of "how to fly a quadrotor toward a
gate", and that part of the problem did not change when the map did. What did
change is everything the policy had converged ONTO, and three pieces of the
checkpoint encode that convergence in a way that would quietly prevent it from
adapting:

* **The action noise.** PPO's exploration is a learned per-axis log-std, and
  the v11 run ended at std 0.09 — a policy that has stopped searching. Loaded
  as-is onto a different track it would sample almost deterministically around
  a behaviour tuned for a course that no longer exists, and the run would look
  like an immediate plateau because it would be one. Reset to ``--std``.
* **The Adam moments.** Second-moment estimates accumulated over 2550
  iterations set an effective per-parameter step size for the old objective.
  Dropping them costs a few hundred iterations of re-accumulation and buys a
  gradient that is free to move.
* **The observation normalizer's count.** Running mean/var with a count in the
  billions is frozen: the new track's velocity and image-corner statistics
  would take another billion samples to show up in it. The statistics
  themselves are kept — they are a good starting guess — but the count is
  lowered so they can move.

The iteration counter is reset to 0 so the new run's logs are its own.

Usage::

    python scripts/rewarm_checkpoint.py IN.pt OUT.pt --std 0.003 0.005 0.001 0.003
"""

from __future__ import annotations

import argparse

import torch


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("source", help="Checkpoint to warm-start from.")
    p.add_argument("out", help="Where to write the re-warmed checkpoint.")
    p.add_argument(
        "--std",
        type=float,
        nargs=4,
        metavar=("ROLL", "PITCH", "YAW", "THRUST"),
        required=True,
        help="Action noise standard deviations for CTBR roll, pitch, yaw, and thrust.",
    )
    p.add_argument(
        "--normalizer-count",
        type=float,
        default=1.0e4,
        help="Count to rewind the observation normalizers to. Keeps their mean and "
        "variance as a starting guess while letting the new task's statistics "
        "move them within a few hundred iterations.",
    )
    args = p.parse_args()

    ck = torch.load(args.source, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]

    before = sd["log_std"].exp().tolist()
    std = torch.tensor(args.std, dtype=sd["log_std"].dtype)
    assert std.shape == sd["log_std"].shape
    sd["log_std"] = std.log()
    print(f"action noise std : {[round(v, 4) for v in before]} -> {args.std}")

    for key in ("actor_obs_normalizer.count", "critic_obs_normalizer.count"):
        if key in sd:
            print(f"{key:28s}: {float(sd[key]):.3e} -> {args.normalizer_count:.3e}")
            sd[key] = torch.full_like(sd[key], args.normalizer_count)

    # rsl_rl's OnPolicyRunner.load requires the key, so empty the per-parameter
    # moment buffers rather than removing it. param_groups (the learning rate
    # and its schedule state) stay, so the run starts at the configured lr with
    # Adam's moments re-accumulating from scratch.
    opt = ck.get("optimizer_state_dict")
    if opt is not None:
        moments = len(opt.get("state", {}))
        opt["state"] = {}
        print(f"optimizer state  : cleared {moments} parameter moment buffers")
    print(f"iteration        : {ck.get('iter')} -> 0")
    ck["iter"] = 0

    torch.save(ck, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
