#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
EXPORT_ROOT="$REPO_DIR/external/3dgrut"
EXPORT_REV=bb203b1fa990e044412396483d4dbc1f3164ae02
if [ ! -d "$EXPORT_ROOT" ]; then
    git clone --filter=blob:none --no-checkout https://github.com/nv-tlabs/3dgrut.git "$EXPORT_ROOT"
    git -C "$EXPORT_ROOT" checkout --detach "$EXPORT_REV"
fi
test "$(git -C "$EXPORT_ROOT" rev-parse HEAD)" = "$EXPORT_REV"
export PYTHONPATH="$REPO_DIR:$EXPORT_ROOT"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
uv run --project tools/splat_export --locked python -m drone_vla.prepare "$@"
# Rebuilds with --output are comparisons and do not replace the distributed bundle.
if [ "$#" -eq 0 ]; then
    uv run --project tools/splat_export --locked python -m drone_vla.assets --write
fi
