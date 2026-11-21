#!/usr/bin/env bash
# Local-only dependencies; never pip-install into the shared Isaac environment.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
SOURCE_CHECKOUT="${1:-$REPO_DIR/../AIGP_main_flightstack}"
REV=01db15d5b78bff8ffee093cb4a55f9f74ca994b8
ACADOS_REV=43354449192aa51557abda37d1bc17d907077354
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
source scripts/isaac_python.sh
if [ ! -d external/ben_acados ]; then
  mkdir -p external/ben_acados
  git -C "$SOURCE_CHECKOUT" archive "$REV" src/mpcc_control src/mpcc_sim LICENSE | tar -x -C external/ben_acados
  printf '%s\n' "$REV" > external/ben_acados/SOURCE_COMMIT
  patch -d external/ben_acados -p1 < patches/acados_collection_speed.patch
fi
test "$(cat external/ben_acados/SOURCE_COMMIT)" = "$REV"
patch --dry-run --reverse --batch -d external/ben_acados -p1 < patches/acados_collection_speed.patch
if [ ! -d external/acados ]; then
  git clone --branch v0.4.0 --depth 1 --recurse-submodules --shallow-submodules https://github.com/acados/acados.git external/acados
fi
test "$(git -C external/acados rev-parse HEAD)" = "$ACADOS_REV"
cmake -S external/acados -B external/acados/build -DCMAKE_INSTALL_PREFIX="$REPO_DIR/external/acados" -DACADOS_INSTALL_DIR="$REPO_DIR/external/acados" -DACADOS_WITH_QPOASES=ON -DACADOS_WITH_OSQP=OFF -DBLASFEO_TARGET=GENERIC -DCMAKE_BUILD_TYPE=Release
cmake --build external/acados/build -j 4
cmake --install external/acados/build
uv pip install --python "$ISAAC_PYTHON" --target external/acados_python --no-deps 'casadi==3.7.2' 'future-fstrings==1.2.0' ./external/acados/interfaces/acados_template
if [ ! -x external/acados/bin/t_renderer ]; then
  curl -fsSL https://github.com/acados/tera_renderer/releases/download/v0.0.34/t_renderer-v0.0.34-linux -o external/acados/bin/t_renderer
  chmod +x external/acados/bin/t_renderer
fi
