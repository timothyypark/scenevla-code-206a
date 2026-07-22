#!/usr/bin/env bash
# Copyright (c) 2026, Ai Robotics @ Berkeley
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# (Re)create a self-contained venv with pinned Isaac Sim 5.1.0 (pip pkg),
# IsaacLab v2.3.1 (source, editable), PyTorch 2.7.0+cu128, skrl 1.4.3.
# Safe to re-run — the old venv is removed first.
# The previous Isaac Sim 4.5 script is preserved as setup_isaac45.sh.
#
# Usage:
#   ./setup.sh
#   source vendor/env_isaaclab5/bin/activate
set -euo pipefail

VENV_DIR="vendor/env_isaaclab5"
ISAACLAB_TAG="v2.3.1"                                 # last IsaacLab release targeting Isaac Sim 5.1
ISAACLAB_DIR="${ISAACLAB_DIR:-$PWD/vendor/IsaacLab}"  # vendored checkout (NOT /tmp — survives reboot)
mkdir -p vendor

# ── prerequisites ───────────────────────────────────────────────────
for cmd in uv git; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "ERROR: '$cmd' not found. Install it first."; exit 1; }
done
# NOTE: Isaac Sim 5.1's tested Linux driver is 580.65.06; 570.x usually works
# but is officially unsupported — upgrade the driver when possible.

# ── clean slate ─────────────────────────────────────────────────────
[ "${KEEP_VENV:-0}" != "1" ] && [ -d "$VENV_DIR" ] && { echo "Removing existing $VENV_DIR …"; rm -rf "$VENV_DIR"; } || true

# ── 1. venv: Isaac Sim 5.x requires Python 3.11. Use uv's MANAGED CPython —
# the system /usr/bin/python3.11 on this box is a 3.11.0rc1 release candidate.
uv python install 3.11
MANAGED_PY="$(uv python find --managed-python 3.11)"
echo "Using managed python: $MANAGED_PY"
case "$($MANAGED_PY --version)" in *rc*) echo "ERROR: refusing RC python"; exit 1;; esac
uv venv --python "$MANAGED_PY" --seed --clear "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv pip install --upgrade pip

# ── 2. torch first (per IsaacLab 2.3.1 docs): 2.7.0 + cu128 ────────
uv pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128

# ── 3. Isaac Sim 5.1 ───────────────────────────────────────────────
uv pip install 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com

# ── 4. IsaacLab v2.3.1 from source, editable (the PyPI 'isaaclab' wheel is a
#      kit-bootstrap package; source install matches our plain imports of
#      isaaclab_rl.skrl / isaaclab_tasks.utils.hydra) ─────────────────
if [ ! -d "$ISAACLAB_DIR" ]; then
  git clone --depth 1 --branch "$ISAACLAB_TAG" https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_DIR"
fi
# flatdict==4.0.1 (isaaclab dep) has a legacy setup.py needing pkg_resources;
# build it without uv's isolated env (setuptools provides pkg_resources).
# flatdict's legacy setup.py imports pkg_resources, which setuptools>=81
# REMOVED — build it under a pinned setuptools, then restore.
uv pip install 'setuptools<81' wheel
pip install --no-build-isolation flatdict==4.0.1
uv pip install --upgrade setuptools
uv pip install -e "$ISAACLAB_DIR/source/isaaclab" \
               -e "$ISAACLAB_DIR/source/isaaclab_assets" \
               -e "$ISAACLAB_DIR/source/isaaclab_rl" \
               -e "$ISAACLAB_DIR/source/isaaclab_tasks"

# ── 5. RL frameworks: skrl MUST stay <2.0 (2.x is a breaking rewrite;
#      isaaclab_rl 2.3.1 only requires >=1.4.3). rsl-rl pin from IsaacLab 2.3.1.
uv pip install 'skrl==1.4.3' 'rsl-rl-lib==3.0.1'

# ── 6. this project (skrl pinned in the same resolve so >=1.4.2 can't float to 2.x)
uv pip install -e . 'skrl==1.4.3'

# ── 7. sanity ───────────────────────────────────────────────────────
python -c "import torch, skrl; print('torch', torch.__version__, '| skrl', skrl.__version__)"
pip show isaacsim isaaclab | grep -E '^(Name|Version)' || true

echo ""
echo "Done.  Activate with:  source $VENV_DIR/bin/activate"
echo "First run pulls kit extensions (~10 min); set OMNI_KIT_ACCEPT_EULA=YES."
echo "ROS note: do NOT source /opt/ros/humble in this venv's shell — Isaac Sim 5.1's"
echo "bundled Humble (py3.11 rclpy) loads automatically; run external ROS nodes on"
echo "system Humble in a separate shell (DDS bridges the two). ROS 2 Iron is EOL and"
echo "unsupported by the 5.1 bridge — do not pair with /opt/ros/iron."
