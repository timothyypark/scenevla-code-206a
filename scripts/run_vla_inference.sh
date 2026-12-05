#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"
source scripts/isaac_python.sh
stack="$REPO_DIR/external/flightstack"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export PYTHONPATH="$REPO_DIR:$stack/src/control:$stack/src/sim:$stack/src/interfaces/betaflight/betaflight_control:$stack/sitl"
unset LD_LIBRARY_PATH CONDA_PREFIX VIRTUAL_ENV
if [[ "${1:-}" == offline ]]; then
    shift
    # The evaluator reads recorded frames. Keep the device visible for a local model.
    export VLA_CPU_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
    exec scripts/run_vla_cpu.sh -m drone_vla.waypoint_eval "$@"
fi
if [[ "${1:-}" == numeric ]]; then
    export VLA_EXTRA_PYTHONPATH="$PYTHONPATH"
    exec scripts/run_vla_cpu.sh -m drone_vla.waypoint_sim "$@"
fi
exec uv run --no-project --python "$ISAAC_PYTHON" python -m drone_vla.waypoint_sim "$@"
