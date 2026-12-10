#!/usr/bin/env bash
set -euo pipefail
export WAREHOUSE_COURSE=warehouse_photo_layout
exec docs/vla/evidence/warehouse_prisms/run.sh "$@"
