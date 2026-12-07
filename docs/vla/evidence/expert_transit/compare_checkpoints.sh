#!/usr/bin/env bash
# Run the train-only diagnostic and both checkpoint rollouts on the eight fresh validation starts.
set -euo pipefail
root=$(realpath "${1:?supply the 256-flight campaign root}")
release="$PWD/outputs/datasets/ben_continuous_64_scene"
dest="$root/checkpoint-comparison"
mkdir -p "$dest"
export UV_CACHE_DIR=${UV_CACHE_DIR:-/tmp/uv-cache}
export TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2
source outputs/openvla-runtime/env.sh
original=$OPENVLA_CHECKPOINT
candidate="$PWD/outputs/models/ben_continuous_64_last_block"
lock="$PWD/outputs/synthetic/.gpu.lock"
if [[ ! -f "$dest/train-sample.zip" ]]; then
    uv run --no-project --python "${RELEASE_PYTHON:?set the export interpreter}" python -m docs.vla.evidence.expert_transit.training_sample \
      outputs/datasets/controller_scene_waypoints_1000_v1 "$release" outputs/synthetic "$dest/train-sample.zip.tmp"
    mv "$dest/train-sample.zip.tmp" "$dest/train-sample.zip"
fi
if [[ ! -f "$candidate/training.json" ]]; then
    flock "$lock" uv run --no-project --python "$OPENVLA_PYTHON" python -m docs.vla.evidence.expert_transit.tune_candidate \
      "$dest/train-sample.zip" "$release" "$original" "$candidate" --steps 128
fi
for model in original candidate; do
    export OPENVLA_CHECKPOINT="$original"
    if [[ "$model" == candidate ]]; then OPENVLA_CHECKPOINT="$candidate/checkpoints/step-000128.pt"; fi
    VLA_CPU_VISIBLE_DEVICES=0 scripts/run_vla_cpu.sh docs/vla/evidence/controller_robustness/fly.py "$dest/$model" --release "$release" \
      --campaign "$root" --split val --backend openvla --gpu-lock "$lock"
    scripts/run_vla_cpu.sh docs/vla/evidence/controller_robustness/score.py "$dest/$model" --backend openvla
done
scripts/run_vla_cpu.sh docs/vla/evidence/expert_transit/policy_report.py "$root" "$candidate"
