#!/usr/bin/env bash
# Extract the team-authored controller without changing the source checkout.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE_CHECKOUT="${1:-$REPO_DIR/../AIGP_main_flightstack}"
REV=cbb6a31f285ec80ec27d9a456265d173662aca01
DEST="$REPO_DIR/external/ben_mpcc"
test ! -e "$DEST"
git -C "$SOURCE_CHECKOUT" cat-file -e "$REV^{commit}"
mkdir -p "$DEST"
git -C "$SOURCE_CHECKOUT" archive "$REV" src/control/perception_aware_mpc_ben LICENSE | tar -x -C "$DEST"
printf '%s\n' "$REV" > "$DEST/SOURCE_COMMIT"
