#!/usr/bin/env bash
# Build an inference-only copy of the scene trainer alongside the simulation.
set -euo pipefail
cd "$(dirname "$0")/.."
runtime="$PWD/outputs/openvla-runtime"
source_repo="${OPENVLA_SOURCE:-../openvla-mini}"
revision=c58dc238e7fde0479f76a27292c738f2c7d11f83
: "${OPENVLA_BASE_PYTHON:?Set this to a Python 3.10 interpreter with torch 2.5.1 and torchvision 0.20.1 for CUDA}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
mkdir -p "$runtime"
if [[ ! -d "$runtime/fork" ]]; then
    stage=$(mktemp -d "$runtime/fork.XXXXXX")
    git -C "$source_repo" archive "$revision" | tar -x -C "$stage"
    patch -d "$stage" -p1 < patches/openvla-mini-complete-checkpoint-inference.patch
    mv -T "$stage" "$runtime/fork"
fi
if [[ ! -d "$runtime/venv" ]]; then
    uv venv --system-site-packages --python "$OPENVLA_BASE_PYTHON" "$runtime/venv"
fi
worker="$runtime/venv/bin/python"
uv run --no-project --python "$worker" python -c 'import sys, torch, torchvision; assert sys.version_info[:2] == (3, 10) and torch.__version__.split("+")[0] == "2.5.1" and torchvision.__version__.split("+")[0] == "0.20.1"'
# Inherit the simulator workstation's CUDA and scientific stack. Installing only
# the trainer overlay prevents uv from resolving another copy of PyTorch.
uv pip install --no-deps --python "$worker" \
    'timm==0.9.10' 'transformers==4.40.1' 'accelerate==0.29.3' 'draccus==0.8.0' \
    'huggingface-hub==0.25.2' 'sentencepiece==0.1.99' \
    'rich==15.0.0' 'mergedeep==1.3.4' 'typing-inspect==0.9.0' 'pyyaml-include==1.4.1' \
    'docstring-parser==0.18.0' 'rich-argparse==1.8.0' 'markdown-it-py==4.3.0' 'mdurl==0.1.2' 'mypy-extensions==1.2.0'
uv run --no-project --python "$worker" python - "$runtime" <<'PY'
import sys
import sysconfig
from pathlib import Path
from huggingface_hub import snapshot_download

runtime = Path(sys.argv[1])
(Path(sysconfig.get_path("purelib")) / "openvla-fork.pth").write_text(str(runtime / "fork") + "\n")
snapshot = Path(snapshot_download(
    "Qwen/Qwen2.5-0.5B", revision="060db6499f32faf8b98477b0a26969ef7d8b9987",
    allow_patterns=["config.json", "tokenizer*", "merges.txt", "vocab.json"],
    cache_dir=runtime / "hub", token=False,
))
# The pinned trainer asks Transformers for the default revision during offline load.
refs = snapshot.parent.parent / "refs"
refs.mkdir(exist_ok=True)
(refs / "main").write_text(snapshot.name)
PY
PRISMATIC_DATA_ROOT="$PWD/outputs/datasets" uv run --no-project --python "$worker" python -c 'from prismatic.models.load import load_vla; from drone_vla.waypoint_policy import predictor'
