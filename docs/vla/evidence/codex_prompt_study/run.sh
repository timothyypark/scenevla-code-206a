#!/usr/bin/env bash
# A separate directory per prompt and split prevents accidentally reusing another policy's replies.
set -euo pipefail
root=$(realpath -m "${1:?supply an output directory}")
style=${2:?supply the prompt style}
index=${3:?supply 0 for seed 43 or 1 for seed 79}
shift 3
export VLA_CPU_VISIBLE_DEVICES=${VLA_CPU_VISIBLE_DEVICES:-0}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
scripts/run_vla_cpu.sh docs/vla/evidence/controller_robustness/fly.py "$root" --backend codex \
    --model "${VLA_CODEX_MODEL:-gpt-6.2-sol}" --codex-prompt "$style" --shard "$index" 2 --port-base "${VLA_PORT_BASE:-5090}" \
    --gpu-lock "${VLA_GPU_LOCK:-$PWD/outputs/synthetic/.gpu.lock}" --tasks "$@"
scripts/run_vla_cpu.sh docs/vla/evidence/controller_robustness/score.py "$root" --backend codex --completed-only
