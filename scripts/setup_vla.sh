#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
source "$REPO_DIR/scripts/isaac_python.sh"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
uv run --no-project --python "$ISAAC_PYTHON" python -m drone_vla.assets
FLIGHTSTACK_REV=ecbb2fbafef81b77d2a97181a1086f71267ffbb9
if [ ! -d external/flightstack ]; then
    git clone --no-checkout git@github.com:airobotics-ucberkeley/AIGP_main_flightstack.git external/flightstack
    git -C external/flightstack checkout --detach "$FLIGHTSTACK_REV"
fi
test "$(git -C external/flightstack rev-parse HEAD)" = "$FLIGHTSTACK_REV"
export PYTHONPATH="$REPO_DIR/external/flightstack/sitl"
export BF_SITL_SRC="$REPO_DIR/external/betaflight"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
# Linux SITL only. This command never opens an aircraft serial/DFU endpoint.
uv run --no-project --python "$ISAAC_PYTHON" python -m bf_sitl build
# The exact prepared scene is already in Git LFS. Rebuilding is optional.
