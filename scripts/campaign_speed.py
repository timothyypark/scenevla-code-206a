#!/usr/bin/env python3
"""Drive the completed lap as fast as it will go, without losing the lap.

The campaign that produced the 93.8%-completion policy stopped improving lap
time at ~22.9 s. Three speed mechanisms were tried and none worked:

* a **fixed deadline ladder** — binary, and it ran ahead of the policy: 98.4%
  completion at a 30 s clock became 0.0% at 22 s with nothing in between;
* a **lap-tracking clock** — same cliff, reached more gently;
* **`fast_finish`**, a terminal bonus paying the unspent episode fraction — a
  controlled test measured it *harmful*: 93.8% -> 42.2% completion at DR 1.0
  and 0% at DR 1.5, slower AND less reliable.

The common fault is that all three are **sparse**. A terminal payment has to be
credited backwards across ~2300 steps, and an episode clock says nothing at all
until the episode ends. PPO is bad at both.

A living penalty is **dense** — paid every step, so credit assignment is
trivial — and the only reason it was previously rejected is an arithmetic
argument that no longer holds. That argument assumed a -200 crash penalty; at
team1's -40, with a completed lap worth ~85 in gate reward:

    living/s    lap 23 s    lap 15 s    gain    crash at gate 2
      -0.5        +73.5       +77.5      4.0        -31.5
      -2.0        +39.0       +55.0     16.0        -36.0
      -5.0        -30.0       +10.0     40.0        -45.0

Completing beats crashing at every rung, because the gates are worth more than
the clock ever costs — while the reward for shaving 8 s off a lap grows from 4
points to 40. So the time cost is laddered upward and completion is watched at
every rung.

**Selection is lap time subject to completion.** A policy that finishes 60% of
the time in 14 s is not better than one that finishes 93% of the time in 20 s,
because the race is scored on completed laps. ``MIN_COMPLETE`` is the floor and
lap time is the objective underneath it.

DR is held at the identified spread (1.0) for the duration. Speed and
robustness pull against each other, and mixing them is what made the last four
stages unattributable; the perception ramp resumes after the lap time lands.

    nohup python scripts/campaign_speed.py > logs/runlogs/campaign_speed.log 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import campaign_fast8 as base

REPO = base.REPO
BEST = os.path.join(REPO, "checkpoints/q2_speed_best.pt")
STATE = os.path.join(REPO, "outputs/campaign_speed.json")

# Per-step living weights, before the /step_dt convention. -0.005 is where the
# 22.9 s policy was trained; the top rung is 10x that and still leaves
# completing far ahead of crashing.
LIVING_LADDER = [-0.005, -0.01, -0.02, -0.035, -0.05]
# Completion floor. Below this the rung is judged too aggressive and the ladder
# steps back down rather than pressing on — the race is scored on completed
# laps, so a fast policy that stops finishing has gone backwards.
MIN_COMPLETE = 0.80
# DR held at the identified plant spread: no perception noise, no airframe
# family. Speed and robustness pull against each other and mixing them is what
# made four earlier stages unattributable.
DR_SCALE = 1.0
# Generous clock. It is a bound, not a signal — the living penalty is the
# signal now, and a clock that bites would re-introduce the cliff.
DEADLINE_S = 30.0


def load() -> dict:
    if os.path.exists(STATE):
        with open(STATE) as f:
            return json.load(f)
    return {"rung": 0, "best": None, "history": []}


def save(st: dict) -> None:
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    with open(STATE, "w") as f:
        json.dump(st, f, indent=2)


def train_speed(seed: str, iters: int, envs: int, living: float, tag: str) -> str | None:
    exp_root = os.path.join(REPO, "logs/rsl_rl/drone_racer_q2_fast8")
    before = set(os.listdir(exp_root)) if os.path.isdir(exp_root) else set()
    logfile = os.path.join(base.LOGDIR, f"speed_{tag}.log")
    cmd = [
        base.PY, "-u", "drone_racer/rl/rsl_rl/train.py",
        "--task", base.TASK, "--headless",
        "--num_envs", str(envs), "--max_iterations", str(iters),
        "--checkpoint", seed,
        # W&B: every stage is its own run, tagged by the ladder rung it was
        # trained at, so a regression can be read against the setting that
        # caused it rather than against wall-clock.
        "--logger", "wandb",
        "--log_project_name", os.environ.get("WANDB_PROJECT", "q2-fast8"),
        "--run_name", tag,
        f"env.episode_length_s={DEADLINE_S}",
        f"env.rewards.living.weight={living * 100.0}",
        *base.dr_overrides(DR_SCALE),
    ]
    base.log(f"train {tag}: {iters} iters, living {living}/step ({-living * 100:.1f}/s) "
             f"-> {os.path.basename(logfile)}")
    with open(logfile, "w") as f:
        subprocess.run(
            cmd,
            cwd=REPO,
            env=base.ENV,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=False,
        )
    after = set(os.listdir(exp_root)) if os.path.isdir(exp_root) else set()
    fresh = sorted(after - before)
    return base.newest_checkpoint(os.path.join(exp_root, fresh[-1])) if fresh else None


def faster(new: dict, old: dict | None) -> bool:
    """Lap time, but only among policies that still finish the race."""
    if not new.get("best_lap_s") or new["frac_complete"] < MIN_COMPLETE:
        return False
    if old is None or not old.get("best_lap_s"):
        return True
    return new["best_lap_s"] < old["best_lap_s"] - 0.15   # beyond timing noise


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", default=os.path.join(REPO, "checkpoints/q2_fast8_best.pt"))
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--num_envs", type=int, default=8192)
    ap.add_argument("--attempts", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=40)
    args = ap.parse_args()

    os.makedirs(base.LOGDIR, exist_ok=True)
    st = load()
    if st["best"] is None:
        shutil.copy(args.seed, BEST)
        r = base.race(BEST, DEADLINE_S, args.attempts)
        if r:
            r["living"] = LIVING_LADDER[0]
            st["best"] = r
            base.log(f"baseline: {100 * r['frac_complete']:.1f}% complete, "
                     f"lap {r['best_lap_s']:.2f}s, {r['mean_gates']:.2f} gates")
            save(st)

    stale = 0
    for rnd in range(args.rounds):
        if not base.disk_ok():
            return 2
        living = LIVING_LADDER[min(st["rung"], len(LIVING_LADDER) - 1)]
        tag = f"l{abs(living):g}_r{rnd}"

        seed, cur = BEST, base.action_std(BEST)
        if cur < 0.05 or stale > 0:
            std = (0.12, 0.12, 0.08, 0.10) if stale == 0 else (0.18, 0.18, 0.12, 0.14)
            seed = base.rewarm(BEST, os.path.join(REPO, f"checkpoints/q2_speed_seed_{tag}.pt"), std)

        ck = train_speed(seed, args.iters, args.num_envs, living, tag)
        if seed != BEST and os.path.exists(seed):
            os.remove(seed)
        if ck is None:
            stale += 1
            continue

        res = base.race(ck, DEADLINE_S, args.attempts)
        if res is None:
            stale += 1
            continue
        res["living"] = living
        st["history"].append(res)
        lap = f"{res['best_lap_s']:.2f}s" if res["best_lap_s"] else "none"
        base.log(f"{tag}: lap {lap}, {100 * res['frac_complete']:.1f}% complete, "
                 f"{res['mean_gates']:.2f} gates")

        if faster(res, st["best"]):
            shutil.copy(ck, BEST)
            st["best"] = res
            stale = 0
            base.log(f"FASTER -> incumbent {res['best_lap_s']:.2f}s "
                     f"at {100 * res['frac_complete']:.1f}% complete")
        else:
            stale += 1

        # Ladder control. Completion is the constraint, not the objective: press
        # on while the policy still finishes, step back when it stops.
        if res["frac_complete"] >= MIN_COMPLETE and st["rung"] < len(LIVING_LADDER) - 1:
            st["rung"] += 1
            stale = 0
            base.log(f"time cost raised -> {LIVING_LADDER[st['rung']]}/step")
        elif res["frac_complete"] < MIN_COMPLETE and st["rung"] > 0:
            st["rung"] -= 1
            base.log(f"completion {100 * res['frac_complete']:.1f}% below floor; "
                     f"time cost eased -> {LIVING_LADDER[st['rung']]}/step")
        save(st)

        b = st["best"]
        if b.get("best_lap_s") and b["best_lap_s"] <= 13.0:
            base.log(f"GOAL: {b['best_lap_s']:.2f}s lap at "
                     f"{100 * b['frac_complete']:.1f}% completion")
            return 0

    base.log("round budget exhausted")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
