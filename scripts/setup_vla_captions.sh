#!/usr/bin/env bash
# Only public model/dependency downloads; recording inputs stay local.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
source "$REPO_DIR/scripts/isaac_python.sh"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export HF_HUB_DISABLE_XET=1
uv pip install --python "$ISAAC_PYTHON" --target external/caption_python --no-deps \
  'transformers==4.57.3' 'tokenizers==0.22.2' 'huggingface-hub==0.36.0'
uv run --no-project --python "$ISAAC_PYTHON" python - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path('external/caption_python').resolve()))
from huggingface_hub import snapshot_download

name = 'Qwen/Qwen3-VL-2B-Instruct'
revision = '89644892e4d85e24eaac8bacfd4f463576704203'
snapshot_download(name, revision=revision, local_dir='external/qwen3_vl_2b',
    allow_patterns=['*.json', '*.txt', '*.jinja', 'README.md', 'LICENSE'], max_workers=4)
PY
uv run --no-project --python "$ISAAC_PYTHON" python scripts/download_vla_caption_model.py
