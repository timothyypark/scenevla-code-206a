#!/usr/bin/env bash
set -euo pipefail
export WAREHOUSE_COURSE=warehouse_blue_mat
exec docs/vla/evidence/warehouse_prisms/run.sh "$@"
