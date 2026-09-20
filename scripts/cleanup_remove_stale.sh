#!/usr/bin/env bash
# One-shot removal of files that nothing in the repository references (audit of 2026-09-20).
# Every path is tracked, so all of it is recoverable with `git show <previous-commit>:<path>`.
# Run from the repository root, review `git status`, then commit. Delete this script afterwards.
set -euo pipefail
cd "$(dirname "$0")/.."

# Superseded lint/IDE tooling: AGENTS.md mandates ruff/ty; pre-commit still ran black/flake8 and
# a `make validate` target that no longer exists, the workflow watched a `master` branch, and
# .vscode was the IsaacLab template pointing at removed task ids.
git rm -q -r .flake8 .pre-commit-config.yaml .github .vscode

# Modules no code imports and no document, Makefile or test mentions.
git rm -q \
  train/train_yolo_gate.py \
  train/train_yolo_in_loop.py \
  train/skrl/train_curriculum.py \
  train/skrl/eval_gates.py \
  train/rsl_rl/export_gru_npz.py \
  train/export_constant_physical_actor.py \
  train/package_physical_actor.py \
  drone_racer/ros/scripts/play_minimal.py \
  drone_racer/ros/scripts/play_minimal_msgs.py \
  drone_racer/ros/scripts/play_policy_telemetry_flightstack.py \
  drone_racer/ros/scripts/play_rc_attitude_telemetry.py \
  drone_racer/ros/scripts/verify_telemetry.py \
  drone_racer/tools/finalize_line.py \
  drone_racer/tools/make_turn_rail.py \
  hardware/drone_family.py \
  drone_racer/perception/smoke_gatenet_shards.py \
  drone_racer/validation/diagnose_stochastic_collective.py

# Checkpoints nothing loads. The GRU exports came from the removed export_gru_npz.py; the
# mcqueen policy is an LFS pointer whose object is not present locally and is imported history.
git rm -q checkpoints/q1_teacher_v7.npz checkpoints/q2_gru_it850.npz checkpoints/q2_gru_it1100.npz \
  checkpoints/q2_gru_it1200.npz checkpoints/q2_gru_it1250.npz checkpoints/q2_gru_it2450.npz
git rm -q -r latest_policy_real_track_v3
rm -rf checkpoints/mcqueen_policy      # gitignored 132-byte LFS pointer copy
rmdir latest_policy_real_track_v2 2>/dev/null || true

# Generated rail JSONs (about 14 MB) that no env, script or document names. The active envs use
# aigp_physical_rail.json, q2_aigp_tape_rail.json and q2_competition_reset_rail.json; any other rail
# is only reachable through the Q3_RAIL_JSON override.
git rm -q \
  maps/aigp_costa_mesa_rail.json \
  maps/aigp_costa_mesa_rail_pilot.json \
  maps/aigp_costa_mesa_splits2_rail_c5.json \
  maps/aigp_costa_mesa_splits2_rail_c8.json \
  maps/aigp_costa_mesa_splits_rail_c10.json \
  maps/aigp_costa_mesa_splits_rail_c10_turnaround.json \
  maps/aigp_costa_mesa_splits_rail_c5.json \
  maps/aigp_costa_mesa_splits_rail_c8.json \
  maps/aigp_costa_mesa_splits_rail_c8_turnaround.json \
  maps/aigp_physical_rail_cap6.json \
  maps/aigp_physical_rail_turn.json \
  maps/aigp_physical_rail_turn_cap6.json \
  maps/q2_aigp_combined_smooth_transfer_rail.json \
  maps/q2_aigp_combined_transfer_rail.json \
  maps/q2_aigp_curriculum_transfer_rail.json \
  maps/q2_aigp_gate0_3_4_recovery_rail.json \
  maps/q2_aigp_gate3_4_recovery_rail.json

# Assets no USD layer, YAML or Python file names. The hangar floor set is about 90 MB on disk
# and its EXR/PNG layers are raw blobs in git rather than LFS objects.
git rm -q maps/assets/gate/gate_rebuilt_v3.usd \
  maps/assets/gate/textures/aigp_gate.png \
  maps/assets/gate/textures/color_0C0C0C.exr \
  hardware/drone_params/arpl_race.yaml \
  hardware/drone_params/hummingbird.yaml
git rm -q -r maps/assets/floors

# Unit test that mirrors tests/makefile_smoke.py's parser; test_makefile_smoke.py already runs the script.
git rm -q tests/test_scripts_makefile_smoke.py

rm -f -- "$0"
echo "Removed $(git status --short | grep -c '^D') tracked files. Review with: git status --short"
