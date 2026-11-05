#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
source "$REPO_DIR/scripts/isaac_python.sh"
FLIGHTSTACK_ROOT="${FLIGHTSTACK_ROOT:-$REPO_DIR/external/flightstack}"
export PYTHONPATH="$REPO_DIR:$FLIGHTSTACK_ROOT/src/control:$FLIGHTSTACK_ROOT/src/sim:$FLIGHTSTACK_ROOT/src/interfaces/betaflight/betaflight_control:$FLIGHTSTACK_ROOT/sitl"
export BF_SITL_SRC="$REPO_DIR/external/betaflight"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/vla-matplotlib}"
export SIM_IPC_BIND_HOST=127.0.0.1 SIM_IPC_PEER_HOST=127.0.0.1
unset LD_LIBRARY_PATH CONDA_PREFIX VIRTUAL_ENV
exec uv run --no-project --python "$ISAAC_PYTHON" python -m drone_vla.sim "$@"
