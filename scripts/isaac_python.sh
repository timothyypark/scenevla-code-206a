# Shared interpreter selection; source after setting REPO_DIR.
# Prefer this checkout's runtime, then the existing workstation runtime.
if [ -z "${ISAAC_PYTHON:-}" ]; then
    ISAAC_PYTHON="$REPO_DIR/vendor/env_isaaclab5/bin/python"
    if [ ! -x "$ISAAC_PYTHON" ]; then
        ISAAC_PYTHON="$REPO_DIR/../isaac_drone_racer_private/vendor/env_isaaclab5/bin/python"
    fi
fi
if [ ! -x "$ISAAC_PYTHON" ]; then
    echo "Set ISAAC_PYTHON to an existing Isaac Sim 5.1 / Isaac Lab 2.3.1 interpreter." >&2
    exit 1
fi
