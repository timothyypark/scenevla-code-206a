#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
source "$REPO_DIR/scripts/isaac_python.sh"
export PYTHONPATH="$REPO_DIR"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2
unset LD_LIBRARY_PATH CONDA_PREFIX VIRTUAL_ENV
mkdir -p "$REPO_DIR/outputs/synthetic"
if [ "${1:-}" = batch ]; then
    exec flock "$REPO_DIR/outputs/synthetic/.gpu.lock" uv run --no-project --python "$ISAAC_PYTHON" python -m drone_vla.video_captions "$@"
fi
exec uv run --no-project --python "$ISAAC_PYTHON" python -m drone_vla.video_captions "$@"
