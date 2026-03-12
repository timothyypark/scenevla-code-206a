#!/usr/bin/env bash
# Install Isaac Sim 5.1.0 + IsaacLab + project deps into a local venv.
# Usage: ./setup.sh   (creates env_isaaclab venv)
set -euo pipefail
uv venv --python 3.11 --seed env_isaaclab
source env_isaaclab/bin/activate
uv pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
uv pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install "isaaclab[isaacsim,all]" --extra-index-url https://pypi.nvidia.com
uv pip install -e .
