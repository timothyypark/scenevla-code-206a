#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS=1
exec uv run --project tools/hid --locked python -m drone_vla.hid_teleop "$@"
