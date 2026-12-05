#!/usr/bin/env bash
# Use the installed Isaac Python's USD libraries without starting Isaac/Kit.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
source "$REPO_DIR/scripts/isaac_python.sh"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export CUDA_VISIBLE_DEVICES="${VLA_CPU_VISIBLE_DEVICES:-}"
exec uv run --no-project --python "$ISAAC_PYTHON" python - "$@" <<'PY'
import os
import sys
from pathlib import Path

kit = Path(sys.prefix) / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages/isaacsim"
usd = next((kit / "extscache").glob("omni.usd.libs-*"))
libraries = [usd / "bin", kit / "kit/kernel/bin", kit / "kit/lib", Path(sys.base_prefix) / "lib"]
libraries.extend(Path(p) for p in os.environ.get("VLA_EXTRA_LIBRARY_PATH", "").split(os.pathsep) if p)
environment = {
    **os.environ,
    "PYTHONPATH": os.pathsep.join([str(Path.cwd()), str(usd), os.environ.get("VLA_EXTRA_PYTHONPATH", "")]),
    "LD_LIBRARY_PATH": os.pathsep.join(map(str, libraries)),
}
os.execve(sys.executable, [sys.executable, *sys.argv[1:]], environment)
PY
