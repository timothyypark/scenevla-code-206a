#!/usr/bin/env bash
# Re-enter a completed stage through its receipts after an interrupted session.
set -euo pipefail
root=$(realpath "${1:?supply the campaign root}")
expert=$(realpath "${2:?supply the corrected expert batch_01_v1}")
dir=docs/vla/evidence/expert_transit
mkdir -p "$(dirname "$root")"
exec 9>"$root.run.lock"
flock -n 9
cpu=(scripts/run_vla_cpu.sh)
qualify() {
    "${cpu[@]}" "$dir/campaign.py" qualify --root "$root" --wave "$1" --workers "${CPU_WORKERS:-6}"
}
run_wave() {
    local wave=$1 count=$2
    "${cpu[@]}" "$dir/campaign.py" collect --root "$root" --wave "$wave"
    "${cpu[@]}" "$dir/evaluate.py" "$root" "$expert" --wave "$wave" --recorded
    bash "$dir/release.sh" "$root" "$wave"
    local extra=()
    if [[ "$wave" == 2 ]]; then extra+=(--recordings); fi
    "${cpu[@]}" "$dir/package.py" "$root" "outputs/datasets/ben_continuous_${count}_scene" "${extra[@]}"
}
if [[ ! -f "$root/design.json" ]]; then
    "${cpu[@]}" "$dir/campaign.py" prepare --root "$root"
fi
qualify 1
"${cpu[@]}" "$dir/evaluate.py" "$root" "$expert" --wave 1
# CPU candidate trials write only wave-two directories while Isaac records wave one.
qualify 2 > "$root/wave2-cpu.log" 2>&1 &
candidate_pid=$!
run_wave 1 64
wait "$candidate_pid"
"${cpu[@]}" "$dir/evaluate.py" "$root" "$expert" --wave 2
run_wave 2 256
