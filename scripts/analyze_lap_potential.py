#!/usr/bin/env python3
"""What lap time do the eleven real laps say is actually achievable?

The speed campaign is chasing sub-13 s, and that target has so far been argued
from geometry alone: 255 m of racing line in 13 s is 19.6 m/s. This asks a
different and more useful question — not what the course demands, but what the
airframe and the human pilots have already demonstrated.

Three things are measured, per leg and per lap, over all eleven complete runs:

* **leg speed** — gate-to-gate distance from the official track config divided
  by the time between credited crossings. This is a real speed, unaffected by
  the ``est.v`` estimator that saturates at 8.00 m/s and therefore cannot be
  used to measure a fast drone.
* **commanded thrust** — through the identified curve
  ``T/W = 7.435u^2 + 1.537u - 0.024``, which says what acceleration the pilots
  actually asked for and what headroom they left unused.
* **the best-of composite lap** — the fastest time anyone achieved on EACH leg,
  summed. No single pilot flew that lap, but every leg of it was flown, so it
  is a demonstrated-feasible bound rather than an extrapolation.

Run: python scripts/analyze_lap_potential.py
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import yaml

DATA = "/home/sim-runner/Q2-Ai-GRAND-PRIX/data/q2data3"
TRACK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "drone_racer/tracks/q2_17gate.source.yaml")
CURVE = (7.435, 1.537, -0.024)
G = 9.81


def leg_lengths() -> np.ndarray:
    cfg = yaml.safe_load(open(TRACK))["track_config"]
    pts = [np.zeros(3)] + [np.array(cfg[str(k)]["pos"], float) for k in range(1, 18)]
    return np.array([np.linalg.norm(pts[i + 1] - pts[i]) for i in range(17)])


def main() -> int:
    legs = leg_lengths()
    runs = sorted(d for d in os.listdir(DATA) if d.startswith("good_"))
    per_leg: list[list[float]] = [[] for _ in range(17)]
    lap_times, thrusts = [], []

    print(f"{'run':10s} {'lap s':>7s} {'mean m/s':>9s} {'fastest leg':>12s} {'max T/W':>8s}")
    for run in runs:
        cross = {}          # gate index -> race time of its crossing
        th = []
        for line in open(os.path.join(DATA, run, "frames.jsonl")):
            fr = json.loads(line)
            race = fr.get("race") or {}
            gi, lt = race.get("active_gate_index"), race.get("last_gate_race_time", -1)
            if gi is not None and lt and lt > 0 and gi not in cross:
                cross[gi] = lt / 1e9
            cmd = (fr.get("cmd") or {}).get("thr")
            if cmd is not None:
                th.append(float(cmd))
        if len(cross) < 17:
            continue
        order = sorted(cross)
        t_prev, run_legs = 0.0, []
        for k in order:
            dt = cross[k] - t_prev
            if 0 < k <= 17 and dt > 0:
                run_legs.append((k - 1, dt))
                per_leg[k - 1].append(dt)
            t_prev = cross[k]
        lap = max(cross.values())
        lap_times.append(lap)
        th = np.array(th)
        tw = CURVE[0] * th * th + CURVE[1] * th + CURVE[2]
        thrusts.append(tw)
        fastest = min((legs[i] / d, i) for i, d in run_legs)
        print(f"{run:10s} {lap:7.1f} {legs.sum()/lap:9.1f} "
              f"{fastest[0]:7.1f} m/s g{fastest[1]+1:<3d} {tw.max():8.2f}")

    print(f"\n--- what the airframe was asked for ---")
    all_tw = np.concatenate(thrusts)
    print(f"commanded T/W   : median {np.median(all_tw):.2f}, p95 {np.percentile(all_tw, 95):.2f}, "
          f"max {all_tw.max():.2f}")
    print(f"available T/W   : 8.00 (this campaign's airframe)")
    print(f"headroom unused : {8.0 / all_tw.max():.1f}x the peak the pilots ever commanded")
    a_used = (all_tw.max() - 1.0) * G
    a_avail = (8.0 - 1.0) * G
    print(f"peak net accel  : pilots {a_used:.1f} m/s^2, available {a_avail:.1f} m/s^2")

    print(f"\n--- lap times ---")
    lt = np.array(lap_times)
    print(f"human laps      : best {lt.min():.1f}s, mean {lt.mean():.1f}s  "
          f"({legs.sum()/lt.min():.1f} m/s best mean speed)")

    best_per_leg = np.array([min(v) if v else np.nan for v in per_leg])
    composite = np.nansum(best_per_leg)
    print(f"best-of-all-legs: {composite:.1f}s  <- every leg flown this fast by SOMEONE")
    print(f"                  ({legs.sum()/composite:.1f} m/s mean)")

    print(f"\n--- the target ---")
    for goal in (13.0, 12.0):
        print(f"{goal:.0f}s lap needs {legs.sum()/goal:.1f} m/s mean; "
              f"that is {goal/composite:.2f}x the best-of-legs composite and "
              f"{goal/lt.min():.2f}x the best human lap")

    print(f"\n--- per-leg detail (best human time vs its length) ---")
    print(f"{'leg':>5} {'len m':>7} {'best s':>7} {'m/s':>6}   {'13s-pace s':>10}")
    pace = legs / (legs.sum() / 13.0)
    for i in range(17):
        if np.isnan(best_per_leg[i]):
            continue
        flag = "  <-- slower than 13s pace" if best_per_leg[i] > pace[i] else ""
        print(f"{i+1:5d} {legs[i]:7.1f} {best_per_leg[i]:7.2f} "
              f"{legs[i]/best_per_leg[i]:6.1f}   {pace[i]:10.2f}{flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
