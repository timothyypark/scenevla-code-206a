# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Procedural, staged training pipeline for the drone racer ("freeze → randomize").

Orchestrates a sequence of ``drone_racer/training/skrl/train.py`` runs, each warm-started from
the previous stage's best checkpoint, progressively widening domain
randomization. Encodes the 106B-lineage recipe of *learn first on a frozen
plant/track, then randomize*:

  Stage 1  FLY        frozen 7" plant, fixed Q1 track, Layer-A CTBR DR only.
  Stage 2  PLANT-DR   widen the per-env drone-size ("warp override") range in
                      steps (7" → 5-9" → 3-11") so one policy spans the family.
  Stage 3  TRACK-DR   procedural gate layouts for track generalization.

Each stage runs to ``max_iterations`` OR is promoted early once its gate metric
clears ``promote_threshold`` after ``promote_min_iter`` (freeze-until-competent,
then move on). Physics randomization is applied through
``randomization.randomize_drone_body_physics`` whose ``scale_range`` is set per stage via
a Hydra override; the CTBR Layer-A DR stays on throughout.

Usage::

    ./vendor/env_isaaclab5/bin/python drone_racer/training/skrl/train_curriculum.py \
        --num_envs 4096 [--start_stage 0] [--checkpoint <warm_start.pt>]

This is a thin process orchestrator (no Isaac import here); each stage is a
fully isolated Isaac process, which also sidesteps Isaac's non-restartable app.
"""

from __future__ import annotations

from drone_racer.randomization import events as randomization
import argparse
import glob
import os
import subprocess
import time

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_LOGDIR = os.path.join(_REPO, "logs", "skrl", "drone_racer_106b")
_TRAIN = os.path.join(_REPO, "drone_racer", "rl", "skrl", "train.py")

# Promotion is measured on this TensorBoard scalar (per-episode gate-pass
# shaping return); rises as the policy clears more gates.
_GATE_METRIC = "Info / Episode_Reward/gate_passed"

# The curriculum. `overrides` are Hydra dotted-path env-cfg edits applied on top
# of the task's config for that stage.
STAGES: list[dict] = [
    {
        "name": "s1_fly",
        "task": "Isaac-Drone-Racer-Q1-106B-v7",
        "max_iterations": 1500,
        "overrides": ["env.events.randomize_body.params.scale_range=[1.45,1.45]"],
        "promote_metric": _GATE_METRIC,
        "promote_threshold": 0.30,  # ~ the level the 4/6-gate runs reached
        "promote_min_iter": 600,
    },
    {
        "name": "s2a_plant_dr_narrow",
        "task": "Isaac-Drone-Racer-Q1-106B-v7",
        "max_iterations": 800,
        "overrides": ["env.events.randomize_body.params.scale_range=[1.30,1.60]"],
        "promote_metric": _GATE_METRIC,
        "promote_threshold": 0.30,
        "promote_min_iter": 300,
    },
    {
        "name": "s2b_plant_dr_wide",
        "task": "Isaac-Drone-Racer-Q1-106B-v7",
        "max_iterations": 1000,
        "overrides": ["env.events.randomize_body.params.scale_range=[1.00,1.86]"],
        "promote_metric": _GATE_METRIC,
        "promote_threshold": 0.25,
        "promote_min_iter": 400,
    },
]


def _latest_run_dir(after_mtime: float) -> str | None:
    runs = [d for d in glob.glob(os.path.join(_LOGDIR, "*_ppo_torch")) if os.path.getmtime(d) >= after_mtime - 5]
    return max(runs, key=os.path.getmtime) if runs else None


def _read_metric(run_dir: str, tag: str) -> tuple[int, float] | None:
    from tensorboard.backend.event_processing import event_accumulator

    evs = glob.glob(os.path.join(run_dir, "events.*"))
    if not evs:
        return None
    ea = event_accumulator.EventAccumulator(evs[0], size_guidance={"scalars": 0})
    ea.Reload()
    if tag not in ea.Tags().get("scalars", []):
        return None
    v = ea.Scalars(tag)
    return (v[-1].step, v[-1].value) if v else None


def _best_checkpoint(run_dir: str) -> str | None:
    best = os.path.join(run_dir, "checkpoints", "best_agent.pt")
    if os.path.exists(best):
        return best
    ckpts = glob.glob(os.path.join(run_dir, "checkpoints", "agent_*.pt"))
    return max(ckpts, key=os.path.getmtime) if ckpts else None


def run_stage(stage: dict, warm_start: str | None, num_envs: int, device: str) -> str | None:
    """Launch one training stage; return its best checkpoint path (or None)."""
    launch_mtime = time.time()
    cmd = [
        os.path.join(_REPO, "vendor", "env_isaaclab5", "bin", "python"), _TRAIN,
        "--task", stage["task"], "--headless",
        "--num_envs", str(num_envs), "--device", device,
        "--max_iterations", str(stage["max_iterations"]),
    ]
    if warm_start:
        cmd += ["--checkpoint", warm_start]
    cmd += stage["overrides"]

    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", PYTHONPATH=_REPO)
    print(f"\n=== STAGE {stage['name']} === warm_start={warm_start}\n{' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, cwd=_REPO, env=env)

    run_dir = None
    promoted = False
    while proc.poll() is None:
        time.sleep(60)
        if run_dir is None:
            run_dir = _latest_run_dir(launch_mtime)
        if run_dir:
            m = _read_metric(run_dir, stage["promote_metric"])
            if m and m[0] >= stage["promote_min_iter"] and m[1] >= stage["promote_threshold"]:
                print(f"[{stage['name']}] PROMOTE: {stage['promote_metric']}={m[1]:.3f} @ step {m[0]}", flush=True)
                promoted = True
                proc.terminate()
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
    if not promoted:
        proc.wait()
    if run_dir is None:
        run_dir = _latest_run_dir(launch_mtime)
    ckpt = _best_checkpoint(run_dir) if run_dir else None
    print(f"[{stage['name']}] done. best checkpoint: {ckpt}", flush=True)
    return ckpt


def main() -> None:
    ap = argparse.ArgumentParser(description="Staged drone-racer training curriculum.")
    ap.add_argument("--num_envs", type=int, default=4096)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--start_stage", type=int, default=0)
    ap.add_argument("--checkpoint", type=str, default=None, help="Warm-start for the first run stage.")
    args = ap.parse_args()

    ckpt = args.checkpoint
    for stage in STAGES[args.start_stage:]:
        ckpt = run_stage(stage, ckpt, args.num_envs, args.device) or ckpt
    print(f"\nCurriculum complete. Final checkpoint: {ckpt}")


if __name__ == "__main__":
    main()
