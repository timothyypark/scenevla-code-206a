#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export VLA_EXTRA_LIBRARY_PATH="$REPO_DIR/external/acados/lib"
exec "$REPO_DIR/scripts/run_vla_cpu.sh" -m drone_vla.acados_collection "$@"
