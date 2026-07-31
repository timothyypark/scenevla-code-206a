#!/usr/bin/env bash
# Train the real objective: one coherent, fast 17-gate race from the Q2 pad.
set -euo pipefail

cd "$(dirname "$0")/.."

NUM_ENVS="${NUM_ENVS:-8192}"
MAX_ITER="${MAX_ITER:-6000}"
DEVICE="${CUDA_VISIBLE_DEVICES:-0}"
CHECKPOINT="${CHECKPOINT:-checkpoints/q2_v11_2550_rewarmed_fixedpad_std010.pt}"
SENSOR_CORRUPTION="${SENSOR_CORRUPTION:-false}"

OMNI_KIT_ACCEPT_EULA=YES \
PYTHONPATH=.:scripts \
CUDA_VISIBLE_DEVICES="${DEVICE}" \
vendor/env_isaaclab5/bin/python -u drone_racer/rl/rsl_rl/train.py \
    --task Isaac-Drone-Racer-Q2-Play-v12 \
    --headless \
    --num_envs "${NUM_ENVS}" \
    --max_iterations "${MAX_ITER}" \
    --checkpoint "${CHECKPOINT}" \
    env.observations.policy.enable_corruption="${SENSOR_CORRUPTION}" \
    "$@"
