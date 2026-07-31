#!/usr/bin/env python3
"""Drive the 8:1 policy to 17 gates under 13 seconds, unattended.

The goal has two halves that pull against each other — finish the course, and
finish it fast — and the history of this task says which failure each half
produces if you chase it alone. Chasing gates on a 60 s episode gave a policy
that ambles; chasing speed with a living penalty large enough to matter makes
dying cheaper than flying. So the deadline lives in the EPISODE LENGTH, and
this script is the loop that tightens it:

    train a stage  ->  race it from the pad  ->  keep it or roll back
                   ->  tighten the deadline when it has earned it

Every decision is made on the PAD-START result, never on the training curve.
That is not a stylistic preference. The run this replaces looked healthy in
``Episode_Reward/gate`` for 420 iterations while its pad-start score fell from
2.38 gates to 2.18 and its best attempt from 10 gates to 6; the training metric
scores episodes that begin at a random gate, so it cannot see a policy getting
worse at racing. Anything that gates a curriculum on it is measuring the wrong
thing.

Three rules the loop enforces:

* **Never train a deterministic policy.** PPO's objective is a likelihood
  ratio; at std ~ 0 every parameter step throws it outside the clip range and
  the gradient is noise. Each stage starts by re-warming its seed to a real
  per-axis std (:mod:`scripts.rewarm_checkpoint`).
* **Never lose the best policy.** Every stage's result is compared against the
  incumbent on (gates, then lap time) and the incumbent only moves when it is
  beaten. A stage that regresses is discarded and retried with more noise.
* **Only tighten on evidence.** The deadline drops one step when the policy
  completes the course often enough at the current one, and never otherwise.

Run it and leave it:

    nohup python scripts/campaign_fast8.py > logs/runlogs/campaign.log 2>&1 &

State lives in ``outputs/campaign_fast8.json`` so it can be killed and resumed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(REPO, "vendor/env_isaaclab5/bin/python")
TASK = "Isaac-Drone-Racer-Q2-Fast8-v14"
PLAY_TASK = "Isaac-Drone-Racer-Q2-Fast8-Play-v14"
BEST = os.path.join(REPO, "checkpoints/q2_fast8_best.pt")
STATE = os.path.join(REPO, "outputs/campaign_fast8.json")
LOGDIR = os.path.join(REPO, "logs/runlogs")

# The deadline ladder. 30 s is reachable for a policy that can already chain a
# couple of gates; 12 s is the goal. The rungs get closer together at the fast
# end because that is where each second costs the most.
DEADLINES = [30.0, 22.0, 18.0, 15.0, 13.5, 12.5, 12.0]
# Fraction of pad-start attempts that must complete all 17 gates before the
# deadline tightens. Deliberately modest: the next stage still has to hold it,
# and waiting for reliability at a loose deadline wastes the budget that
# reliability at a tight one needs.
ADVANCE_FRAC = 0.25
# DR is widened FIRST, at a loose deadline, and only then is the deadline
# tightened. Doing both at once was what made stage 0 unreadable: a regression
# could have been the plant spread or the clock and there was no way to tell.
DR_LADDER = [0.0, 0.3, 0.6, 1.0]
# A DR rung is earned by matching the incumbent's gate count, not beating it:
# tolerating a wider plant for the same performance IS the improvement.
DR_HOLD_FRAC = 0.9
# ...but a rung is only offered once the policy is actually competent at the
# current one. Widening the plant spread while the policy still sits at its
# starting gate count just makes an unsolved task harder; the first rung was
# granted on a statistical tie (1.99 vs 1.85) under the old rule, which is
# not evidence of anything.
DR_MIN_GATES = 2.5
ENV = {
    **os.environ,
    "OMNI_KIT_ACCEPT_EULA": "YES",
    "PYTHONPATH": f".:{os.path.join(REPO, 'scripts')}",
    "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
}


MIN_FREE_GB = 5.0


def log(msg: str) -> None:
    print(f"[campaign {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def free_gb() -> float:
    st = os.statvfs(REPO)
    return st.f_bavail * st.f_frsize / 1e9


def disk_ok() -> bool:
    """Stop cleanly rather than fail mid-write.

    This box runs at 99% full with ~265 GB of regenerable cache that is not
    this campaign's to reclaim. A run that fills the disk does not merely stop
    — it can truncate the checkpoint it is writing, which is the one artifact
    the whole campaign exists to produce.
    """
    if free_gb() >= MIN_FREE_GB:
        return True
    log(f"HALT: only {free_gb():.1f} GB free (floor {MIN_FREE_GB} GB). "
        f"The incumbent is safe at {BEST}.")
    return False


def load_state() -> dict:
    if os.path.exists(STATE):
        with open(STATE) as f:
            return json.load(f)
    return {"stage": 0, "dr": 0, "best": None, "history": []}


def save_state(state: dict) -> None:
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    with open(STATE, "w") as f:
        json.dump(state, f, indent=2)


def action_std(ckpt: str) -> float:
    """Smallest per-axis action noise in a checkpoint, or 0.0 if unreadable."""
    try:
        import torch
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
        return float(sd["log_std"].exp().min())
    except Exception:
        return 0.0


def rewarm(src: str, dst: str, std: tuple[float, ...]) -> str:
    subprocess.run(
        [PY, "scripts/rewarm_checkpoint.py", src, dst, "--std", *[str(v) for v in std]],
        cwd=REPO, env=ENV, check=True, capture_output=True, text=True,
    )
    return dst


def newest_checkpoint(run_dir: str) -> str | None:
    if not os.path.isdir(run_dir):
        return None
    cks = [f for f in os.listdir(run_dir) if re.fullmatch(r"model_\d+\.pt", f)]
    if not cks:
        return None
    return os.path.join(run_dir, max(cks, key=lambda f: int(re.findall(r"\d+", f)[0])))


def dr_overrides(scale: float) -> list[str]:
    """Hydra overrides that dial every DR channel from nominal to full.

    Domain randomization has to be RAMPED, not switched on, and this campaign
    learned that the expensive way. The seed was trained on a T/W 4.5 plant with
    no DR and clean sensors; stage 0 handed it T/W 8, the full plant DR spread,
    action latency and sensor noise at once, and 400 iterations took it from
    2.09 pad-start gates to 0.45. The pad-start fix alone (0.00 -> 0.45) did not
    rescue it, because that was only one of the several distributions that had
    moved under it simultaneously.

    ``scale`` is the fraction of each range's full width, about its nominal
    value: 0.0 is the deterministic plant the seed knows, 1.0 is the fleet the
    goal asks for. Every channel widens together so a stage is one step in one
    direction, which is the only way a regression identifies its own cause.

    Sensor noise is deliberately NOT on this ladder. It is not domain
    randomization — it is what the drone's IMU and detector report — and it is
    orthogonal to flying an 8:1 airframe. It stays off for the campaign, as in
    the recipe that produced the best measured policy, and is re-introduced
    when the deployment observation is (v13), not here.
    """
    s = max(0.0, min(1.0, scale))

    def about(center: float, half_width: float) -> str:
        return f"[{center - half_width * s},{center + half_width * s}]"

    return [
        f"env.actions.control_action.dr_t2w_scale={about(1.0, 0.2)}",
        f"env.actions.control_action.dr_drag_coef_scale={about(1.0, 0.3)}",
        f"env.actions.control_action.dr_inertia_scale={about(1.0, 0.2)}",
        f"env.actions.control_action.dr_tau_up={about(0.175, 0.125)}",
        f"env.actions.control_action.dr_tau_down={about(0.175, 0.125)}",
        f"env.actions.control_action.dr_airspeed_thrust_tw={about(1.05, 0.10)}",
        f"env.actions.control_action.dr_action_latency=[0,{int(round(4 * s))}]",
        f"env.events.randomize_mass.params.mass_distribution_params={about(1.0, 0.1)}",
        f"env.observations.policy.enable_corruption=false",
    ]


def focus_override(worst_gate: int | None, num_gates: int = 17) -> list[str]:
    """Aim the lineup spawns at the leg that is actually killing attempts.

    Measured survival from the pad: g1 100%, g2 82%, g3 27%, g4 1%. Between a
    half and three quarters of every attempt ends on the gate 2->3 leg, which
    is the shortest on the course (8.7 m, so almost no time to line up a 1.5 m
    opening) followed immediately by its sharpest early turn (60.5 deg into
    gate 4).

    A uniform lineup spends 1/17 of its spawns there — about 4% of training on
    the leg that ends 60% of races. This narrows the lineup to a window around
    the measured cliff, so the policy practises the thing it is failing at.
    Nothing is forgotten by narrowing: only 1% of attempts currently reach gate
    5 at all, so there is no competence downstream to lose.

    The window is re-derived from each stage's measurement, so it follows the
    frontier forward instead of being pinned to today's wall.
    """
    if not worst_gate:
        return []
    lo = max(0, worst_gate - 2)
    hi = min(num_gates, worst_gate + 3)
    return [f"env.commands.target.gate_lineup_range=[{lo},{hi}]"]


def train(seed_ckpt: str, iterations: int, deadline: float, num_envs: int, tag: str,
          dr_scale: float = 1.0, focus: list[str] | None = None) -> str | None:
    """Run one training stage; return the newest checkpoint it produced."""
    exp_root = os.path.join(REPO, "logs/rsl_rl/drone_racer_q2_fast8")
    before = set(os.listdir(exp_root)) if os.path.isdir(exp_root) else set()
    logfile = os.path.join(LOGDIR, f"fast8_{tag}.log")

    cmd = [
        PY, "-u", "drone_racer/rl/rsl_rl/train.py",
        "--task", TASK, "--headless",
        "--num_envs", str(num_envs),
        "--max_iterations", str(iterations),
        "--checkpoint", seed_ckpt,
        f"env.episode_length_s={deadline}",
        *dr_overrides(dr_scale),
        *(focus or []),
    ]
    log(f"train {tag}: {iterations} iters, deadline {deadline} s, DR {dr_scale:.2f}"
        f"{' focus ' + focus[0].split('=')[1] if focus else ''} -> {os.path.basename(logfile)}")
    with open(logfile, "w") as f:
        subprocess.run(cmd, cwd=REPO, env=ENV, stdout=f, stderr=subprocess.STDOUT)

    after = set(os.listdir(exp_root)) if os.path.isdir(exp_root) else set()
    fresh = sorted(after - before)
    if not fresh:
        log(f"train {tag}: produced no run directory — see {logfile}")
        return None
    return newest_checkpoint(os.path.join(exp_root, fresh[-1]))


def race(ckpt: str, deadline: float, attempts: int = 128) -> dict | None:
    """Race a checkpoint from the pad. The only number this loop believes."""
    cmd = [
        PY, "scripts/eval_pad_start.py",
        "--task", PLAY_TASK, "--checkpoint", ckpt,
        "--num_envs", str(attempts),
        f"env.episode_length_s={deadline}",
    ]
    out = subprocess.run(cmd, cwd=REPO, env=ENV, capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith("PADEVAL_JSON "):
            return json.loads(line[len("PADEVAL_JSON "):])
    return None


# Repeated evaluations of the SAME policy came back 2.09, 2.03, 2.04 and 1.85
# gates, so ~0.15 is this measurement's noise floor at 128 attempts and any
# comparison finer than that is a coin flip. An incumbent that moves on coin
# flips does a random walk and calls it progress.
GATE_MARGIN = 0.30


def better(new: dict, old: dict | None) -> bool:
    """Gates first, then lap time, and only outside the measurement noise.

    A faster policy that finishes less often is not an improvement: the goal is
    a completed lap under 13 s, and a lap that does not complete has no time.
    """
    if old is None:
        return True
    if new["frac_complete"] > old["frac_complete"] + 0.02:
        return True
    if new["frac_complete"] < old["frac_complete"] - 0.02:
        return False
    if new["mean_gates"] > old["mean_gates"] + GATE_MARGIN:
        return True
    if new["mean_gates"] < old["mean_gates"] - GATE_MARGIN:
        return False
    # Statistically tied on gates — let lap time break it, if both have one.
    if new["best_lap_s"] and old["best_lap_s"]:
        return new["best_lap_s"] < old["best_lap_s"]
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", default=os.path.join(REPO, "checkpoints/q2_fast8_seed.pt"))
    ap.add_argument("--iters", type=int, default=400, help="Training iterations per stage.")
    ap.add_argument("--num_envs", type=int, default=8192)
    ap.add_argument("--rounds", type=int, default=60, help="Maximum stages to run.")
    ap.add_argument("--attempts", type=int, default=128, help="Pad-start attempts per evaluation.")
    args = ap.parse_args()

    os.makedirs(LOGDIR, exist_ok=True)
    state = load_state()
    if state["best"] is None:
        shutil.copy(args.seed, BEST)
        log(f"seeded incumbent from {os.path.basename(args.seed)}")
        base = race(BEST, DEADLINES[state["stage"]], args.attempts)
        if base:
            state["best"] = base
            log(f"baseline: {base['mean_gates']:.2f} gates, best {base['best_gates']}, "
                f"{100 * base['frac_complete']:.1f}% complete")
            save_state(state)

    stale = 0
    for rnd in range(args.rounds):
        if not disk_ok():
            return 2
        deadline = DEADLINES[min(state["stage"], len(DEADLINES) - 1)]
        tag = f"s{state['stage']}_r{rnd}"

        # More exploration after a stage that failed to beat the incumbent:
        # the usual reason a stage stalls is that its seed had annealed too
        # far, and the fix is noise, not iterations.
        dr_scale = DR_LADDER[min(state.get("dr", 0), len(DR_LADDER) - 1)]
        # Re-warm only a policy that has actually stopped exploring. A stage
        # that ends at a healthy std has nothing to gain from having its noise
        # reset, and resetting it discards the exploration schedule PPO's
        # adaptive-KL controller just spent 400 iterations tuning.
        seed = BEST
        cur = action_std(BEST)
        if cur < 0.05 or stale > 0:
            std = (0.12, 0.12, 0.08, 0.10) if stale == 0 else (0.20, 0.20, 0.14, 0.15)
            seed = rewarm(BEST, os.path.join(REPO, f"checkpoints/q2_fast8_seed_{tag}.pt"), std)
            log(f"re-warmed (std was {cur:.3f}) -> {std}")
        else:
            log(f"seed keeps its own exploration (std {cur:.3f})")

        focus = focus_override((state.get("best") or {}).get("worst_gate"))
        ck = train(seed, args.iters, deadline, args.num_envs, tag, dr_scale, focus)
        if ck is None:
            log("stage produced no checkpoint; retrying")
            stale += 1
            continue

        if seed != BEST and os.path.exists(seed):
            os.remove(seed)  # consumed; the incumbent is the thing worth keeping
        res = race(ck, deadline, args.attempts)
        if res is None:
            log("evaluation produced no result; retrying")
            stale += 1
            continue

        res["deadline_s"] = deadline
        res["dr_scale"] = dr_scale
        res["stage"] = state["stage"]
        state["history"].append(res)
        log(f"{tag} @ {deadline}s DR{dr_scale:.2f}: mean {res['mean_gates']:.2f} gates, best {res['best_gates']}, "
            f"{100 * res['frac_complete']:.1f}% complete, "
            f"lap {res['best_lap_s'] if res['best_lap_s'] else '-'}")

        if better(res, state["best"]):
            shutil.copy(ck, BEST)
            state["best"] = res
            stale = 0
            log(f"new incumbent -> {os.path.basename(BEST)}")
        else:
            stale += 1
            log(f"no improvement (stale {stale}); incumbent kept")

        # Widen the plant spread first: a policy that cannot hold its gate
        # count at this rung has no business being given a tighter clock too.
        if state.get("dr", 0) < len(DR_LADDER) - 1:
            if (res["mean_gates"] >= DR_MIN_GATES
                    and res["mean_gates"] >= DR_HOLD_FRAC * state["best"]["mean_gates"]):
                state["dr"] = state.get("dr", 0) + 1
                stale = 0
                log(f"DR widened -> {DR_LADDER[state['dr']]:.2f} "
                    f"(held {res['mean_gates']:.2f} gates)")
        # Tighten only on a completed-lap rate, and only once the plant spread
        # is full — a fast lap on a nominal plant is not the goal.
        elif state["best"]["frac_complete"] >= ADVANCE_FRAC and state["stage"] < len(DEADLINES) - 1:
            state["stage"] += 1
            stale = 0
            log(f"deadline tightened -> {DEADLINES[state['stage']]} s")
        save_state(state)

        best = state["best"]
        if (best["frac_complete"] >= ADVANCE_FRAC and best["best_lap_s"]
                and best["best_lap_s"] <= 13.0 and deadline <= 13.5):
            log(f"GOAL MET: {100 * best['frac_complete']:.1f}% complete all 17 gates, "
                f"best lap {best['best_lap_s']:.2f} s")
            return 0

    log("round budget exhausted")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
