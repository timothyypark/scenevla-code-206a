#!/usr/bin/env python3
"""What the eleven recorded laps actually contain — and what the race will not.

The training environment can read anything the simulator knows. The deployed
policy reads a MAVLink stream, and the difference between those two is the
whole sim-to-real problem, so it is worth measuring rather than assuming. This
walks ``data/q2data3/good_01..11`` (eleven complete 17-gate laps flown by a
human) and reports, per field, how often it is actually there.

The headline is in the ``gt_*`` rows: ground truth is recorded as ``null`` in
every frame of every lap. There is no position, no attitude reference, no
odometry — the race gives a policy its own AHRS, its own gyro, a gate detector,
and a gate index, and nothing that says where it is. That is why the v12
observation is egocentric and why the critic's privileged terms are confined to
a group that never leaves the simulator.

Run: python scripts/audit_recorded_telemetry.py [--data DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter


FIELDS = ["gt_pos", "gt_att", "gt_odom", "att", "est", "det", "corners", "pnp", "line", "cmd"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", default=os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "..", "data", "q2data3"))
    args = p.parse_args()

    runs = sorted(d for d in os.listdir(args.data) if d.startswith("good_"))
    present = Counter()
    total = 0
    # Availability has to be measured IN RACE. Each recording brackets the lap
    # with a pre-race hold on the pad (the drone is pointed at gate 1 but the
    # clock has not started) and a post-finish coast, and in both the detector
    # is looking at nothing in particular. Pooled over whole files the corner
    # rate reads 65%; over the frames a racing policy would actually be flying,
    # it is much higher, and the gap is entirely the bracket.
    present_race = Counter()
    total_race = 0
    est_v_max = 0.0
    est_v_clamped = 0
    est_v_n = 0
    speed_max = 0.0
    lap_times: list[tuple[str, float]] = []
    gates_reached: list[int] = []
    racing_frames = 0

    print(f"{'run':10s} {'race f':>7s} {'lap s':>7s} {'gates':>6s} {'coll':>6s}  "
          + " ".join(f"{f:>8s}" for f in FIELDS))
    for run in runs:
        path = os.path.join(args.data, run, "frames.jsonl")
        n = 0
        n_race = 0
        run_present = Counter()
        run_present_race = Counter()
        finish = float("nan")
        last_gate = 0
        collisions = 0
        for line in open(path):
            frame = json.loads(line)
            n += 1
            race = frame.get("race") or {}
            racing = (race.get("race_finish_time_ns", -1) == -1
                      and (race.get("sim_boot_time_ms") or 0) >= (race.get("race_start_boot_time_ms") or 0))
            if racing:
                n_race += 1
            for f in FIELDS:
                if frame.get(f) is not None:
                    run_present[f] += 1
                    if racing:
                        run_present_race[f] += 1
            est = frame.get("est")
            if est and est.get("v") is not None:
                v = math.dist((0.0, 0.0, 0.0), est["v"])
                est_v_max = max(est_v_max, v)
                est_v_n += 1
                if v >= 7.99:
                    est_v_clamped += 1
                speed_max = max(speed_max, v)
            if race.get("race_finish_time_ns", -1) > 0:
                finish = race["race_finish_time_ns"] / 1e9
            last_gate = max(last_gate, int(frame.get("gate_idx") or 0))
            collisions = max(collisions, int(frame.get("collisions") or 0))
        total += n
        total_race += n_race
        racing_frames += n_race
        present.update(run_present)
        present_race.update(run_present_race)
        gates_reached.append(last_gate)
        if finish == finish:
            lap_times.append((run, finish))
        print(f"{run:10s} {n_race:7d} {finish:7.1f} {last_gate:6d} {collisions:6d}  "
              + " ".join(f"{100.0 * run_present_race[f] / max(n_race, 1):7.1f}%" for f in FIELDS))

    print(f"\n{'ALL in-race':11s}{total_race:6d} {'':7s} {'':6s} {'':6s}  "
          + " ".join(f"{100.0 * present_race[f] / total_race:7.1f}%" for f in FIELDS))
    print(f"{'ALL frames':11s}{total:6d} {'':7s} {'':6s} {'':6s}  "
          + " ".join(f"{100.0 * present[f] / total:7.1f}%" for f in FIELDS))

    print("\nWhat the deployed policy can see, over in-race frames only")
    for f in FIELDS:
        pct = 100.0 * present_race[f] / total_race
        verdict = ("ABSENT — no ground truth at deploy" if pct == 0.0 else
                   "always" if pct > 99.0 else
                   "intermittent")
        print(f"  {f:9s} {pct:6.1f}%  {verdict}")

    if lap_times:
        fastest = min(lap_times, key=lambda kv: kv[1])
        slowest = max(lap_times, key=lambda kv: kv[1])
        mean = sum(v for _, v in lap_times) / len(lap_times)
        print(f"\nlaps completed   : {len(lap_times)}/{len(runs)}"
              f"  (gate index reached: {min(gates_reached)}..{max(gates_reached)})")
        print(f"lap time         : {fastest[1]:.1f} s ({fastest[0]}) .. "
              f"{slowest[1]:.1f} s ({slowest[0]}), mean {mean:.1f} s")
        print(f"target 12 s is   : {mean / 12.0:.1f}x faster than the mean human lap, "
              f"{fastest[1] / 12.0:.1f}x faster than the best")
    if est_v_n:
        print(f"\nest.v speed      : max {est_v_max:.2f} m/s, "
              f"{100.0 * est_v_clamped / est_v_n:.1f}% of samples at the 8.00 m/s clamp")
        print("                   (the clamp is an artifact of the estimator, not the drone —"
              " a policy trained to believe it would be capped at 8 m/s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
