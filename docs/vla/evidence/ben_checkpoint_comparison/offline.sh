#!/usr/bin/env bash
set -euo pipefail
backend=${1:?select codex or openvla}
root=${2:?supply output root}
case "$backend" in
    codex) settings=(--model gpt-6.2-astra --codex-prompt calibrated) ;;
    openvla) settings=(--checkpoint "$PWD/outputs/models/drone-scene-ft-ben-3ep/checkpoints/step-002208.pt") ;;
    *) exit 2 ;;
esac
scripts/run_vla_inference.sh offline --backend "$backend" "${settings[@]}" \
    --release outputs/datasets/ben_continuous_256_scene --count 6 --frames-per-flight 4 \
    --seed 31 --timeout 60 --output "$root/$backend/offline"
