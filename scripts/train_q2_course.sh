#!/usr/bin/env bash
# Train the full 17-gate Q2 course on the OFFICIAL track configuration.
#
# Isaac-Drone-Racer-Q2-v12: the simulator's own track config (payload v3391,
# the same file the deployment stack localizes against), the team1 reward,
# the AIGP plant identified on the eleven recorded laps, deployment-matched
# sensor noise, and gate jitter that forbids memorising a trajectory without
# pretending the map is unknown.
#
# Warm start (default): the v11 run's model_2550.pt with its action noise and
# Adam state re-warmed by scripts/rewarm_checkpoint.py. Pass CHECKPOINT="" to
# train from scratch instead.
#
#   scripts/train_q2_course.sh                       # warm start, 6000 iters
#   NUM_ENVS=16384 scripts/train_q2_course.sh        # A6000 throughput mode
#   CHECKPOINT="" scripts/train_q2_course.sh         # from scratch
#
# Evaluate from the pad — which is the only number that answers "can it race":
#   python drone_racer/rl/rsl_rl/play.py --task Isaac-Drone-Racer-Q2-Play-v12 \
#       --num_envs 64 --checkpoint <run>/model_XXXX.pt
set -euo pipefail

cd "$(dirname "$0")/.."

NUM_ENVS="${NUM_ENVS:-8192}"
MAX_ITER="${MAX_ITER:-6000}"
DEVICE="${CUDA_VISIBLE_DEVICES:-0}"
CHECKPOINT="${CHECKPOINT-checkpoints/q2_v11_2550_rewarmed.pt}"

ARGS=(--task Isaac-Drone-Racer-Q2-v12 --headless
      --num_envs "${NUM_ENVS}" --max_iterations "${MAX_ITER}")
if [[ -n "${CHECKPOINT}" ]]; then
    ARGS+=(--checkpoint "${CHECKPOINT}")
fi

OMNI_KIT_ACCEPT_EULA=YES \
PYTHONPATH=.:scripts \
CUDA_VISIBLE_DEVICES="${DEVICE}" \
vendor/env_isaaclab5/bin/python -u drone_racer/rl/rsl_rl/train.py "${ARGS[@]}" "$@"
