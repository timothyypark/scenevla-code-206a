#!/usr/bin/env bash
set -euo pipefail
backend=${1:?select codex, openvla or parent}
root=${2:?supply output root}
policy=$backend
case "$backend" in
    codex) settings=(--model gpt-6.2-astra --codex-prompt calibrated) ;;
    openvla) settings=(--checkpoint "$PWD/outputs/models/drone-scene-ft-ben-3ep/checkpoints/step-002208.pt") ;;
    parent) policy=openvla; settings=(--checkpoint "$PWD/outputs/models/vla_12_5/checkpoints/step-011926.pt") ;;
    *) exit 2 ;;
esac
scripts/run_vla_inference.sh offline --backend "$policy" "${settings[@]}" \
    --release outputs/datasets/ben_continuous_256_scene --count 6 --frames-per-flight 4 \
    --seed 31 --timeout 60 --output "$root/$backend/offline"
