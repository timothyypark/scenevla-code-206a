#!/usr/bin/env bash
# The gate drill: spawn one random gate in front of the drone and fly through it.
#
# Every episode is a single gate at a fresh range (4-14 m), bearing (+-40 deg),
# height (opening centre 1.36-7.06 m, the official course's own range) and yaw,
# with a second gate beyond it so the policy's look-ahead observation carries
# what it carries in the race. Eight seconds, two gates, no course. Same
# observation, reward, plant and sensor noise as
# Isaac-Drone-Racer-Q2-v12, which is what makes the checkpoint a valid warm
# start for the full 17-gate course:
#
#   scripts/train_gate_drill.sh
#   python drone_racer/rl/rsl_rl/train.py --task Isaac-Drone-Racer-Q2-v12 \
#       --headless --num_envs 8192 \
#       --checkpoint logs/rsl_rl/drone_racer_q2_drill/<run>/model_1500.pt
#
# Watch it fly (a second terminal, gates and drone both live):
#   AIGP_VISER_BUS=/dev/shm/aigp_drill.bus scripts/train_gate_drill.sh
#   vendor/env_viser/bin/python -m drone_racer.viz.app --bus /dev/shm/aigp_drill.bus
set -euo pipefail

cd "$(dirname "$0")/.."

NUM_ENVS="${NUM_ENVS:-8192}"
MAX_ITER="${MAX_ITER:-1500}"
DEVICE="${CUDA_VISIBLE_DEVICES:-0}"

OMNI_KIT_ACCEPT_EULA=YES \
PYTHONPATH=.:scripts \
CUDA_VISIBLE_DEVICES="${DEVICE}" \
vendor/env_isaaclab5/bin/python -u drone_racer/rl/rsl_rl/train.py \
    --task Isaac-Drone-Racer-Q2-Gate-Drill-v1 \
    --headless \
    --num_envs "${NUM_ENVS}" \
    --max_iterations "${MAX_ITER}" \
    "$@"
