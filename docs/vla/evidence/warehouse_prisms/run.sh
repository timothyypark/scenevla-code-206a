#!/usr/bin/env bash
# Run from the repository root. Only Kit camera stages need the Isaac GUI libraries.
set -euo pipefail
REPO_DIR="$PWD"
source scripts/isaac_python.sh
export PYTHONPATH="$PWD" UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}" VLA_CPU_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
runner=docs/vla/evidence/warehouse_prisms/course.py
case "$1" in
  render)
    # Both the full render and opportunistic renders own one writer per camera view.
    mkdir -p outputs/waypoint_validation/warehouse_prisms
    exec 9>"outputs/waypoint_validation/warehouse_prisms/.$2.render.lock"
    flock 9
    kit=(uv run --no-project --python "$ISAAC_PYTHON" python -u "$runner")
    "${kit[@]}" "$@"
    if [[ "$2" == world ]]; then "${kit[@]}" "$@" --wide; fi
    ;;
  stills) exec uv run --no-project --python "$ISAAC_PYTHON" python -u "$runner" "$@" ;;
  *) exec scripts/run_vla_cpu.sh "$runner" "$@" ;;
esac
