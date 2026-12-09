#!/usr/bin/env bash
# Both backends use the same released starts, timing and execution checks.
set -euo pipefail
backend=${1:?select codex or openvla}
root=${2:?supply output root}
archive=outputs/waypoint_validation/codex-prompt-astra/confirmation-calibrated
runner=docs/vla/evidence/controller_robustness
checkpoint=outputs/models/drone-scene-ft-ben-3ep/checkpoints/step-002208.pt
export VLA_CPU_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
fly() {
    local cohort=$1
    shift
    local dest="$root/$backend/$cohort"
    scripts/run_vla_cpu.sh "$runner/fly.py" "$dest" --backend "$backend" --model gpt-6.2-astra \
        --codex-prompt calibrated --checkpoint "$checkpoint" --gpu-lock "$PWD/outputs/synthetic/.gpu.lock" "$@"
    scripts/run_vla_cpu.sh "$runner/score.py" "$dest" --backend "$backend" --completed-only
}
if [[ $backend == openvla || ! -f "$archive/progress.json" ]]; then
    fly original --shard 1 2 --tasks approach_dog observe_above gate_pass find_dog
fi
release=outputs/datasets/ben_continuous_256_scene
fly validation --release "$release" --split val --tasks single_g2_upper_gate_val_00_continuous \
    recovery_g1_lower_dog_val_00_continuous transit_g1_lower_dog_val_00_continuous transit_g2_upper_dino_val_00_continuous
fly composition --release "$release" --split test --tasks composition_g1_upper_dino_test_00_continuous
