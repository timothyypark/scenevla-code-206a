#!/usr/bin/env bash
# Run from the repository root after reviewing the preflight stills.
set -euo pipefail
export WAREHOUSE_COURSE="${WAREHOUSE_COURSE:-warehouse_photo_layout}"
shared=docs/vla/evidence/warehouse_photo_layout
study="docs/vla/evidence/$WAREHOUSE_COURSE"
test -s "$study/verification/control_passages.json"
scripts/run_vla_cpu.sh "$shared/check_routes.py"
if [[ "$WAREHOUSE_COURSE" == warehouse_blue_mat ]]; then
    scripts/run_vla_cpu.sh "$study/check_starts.py"
else
    scripts/run_vla_cpu.sh "$shared/check_placement.py"
fi
# While one Astra flight waits for a reply, the other can use the GPU.
"$study/run.sh" fly codex --worker-count 2 --worker-index 0 &
first_worker=$!
"$study/run.sh" fly codex --worker-count 2 --worker-index 1 &
second_worker=$!
status=0
wait "$first_worker" || status=1
wait "$second_worker" || status=1
(( status == 0 ))
"$study/run.sh" fly openvla
scripts/run_vla_cpu.sh "$shared/verify_flights.py"
"$study/run.sh" render first-person &
first_view=$!
"$study/run.sh" render world &
second_view=$!
wait "$first_view" || status=1
wait "$second_view" || status=1
(( status == 0 ))
"$study/run.sh" combine
"$study/run.sh" results
