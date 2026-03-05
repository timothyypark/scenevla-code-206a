#!/usr/bin/env bash
# Launch the Isaac ROS bridge (interface_node) with uv, ROS 2, and main_flightstack.
#
# Standalone mode (interface_node publishes /localization_msg directly):
#   ./scripts/run_isaac_bridge.sh --task Isaac-Drone-Racer-A2RL-full-Play-v5 --num_envs 1 --real-time
#
# Bridge mode (bridge_node in isaac_sim_bridge handles /localization_msg, IMU, rc/in):
#   ./scripts/run_isaac_bridge.sh --bridge-mode --task Isaac-Drone-Racer-A2RL-full-Play-v5 --num_envs 1 --real-time

set -e
ISAAC_DRONE_RACER_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ISAAC_DRONE_RACER_ROOT"

# ROS 2 Humble
source /opt/ros/humble/setup.bash 2>/dev/null || true

# main_flightstack install (for autonomy_msgs, isaac_sim_bridge, etc.)
if [ -n "$MAIN_FLIGHTSTACK_INSTALL" ]; then
    source "$MAIN_FLIGHTSTACK_INSTALL/setup.bash"
elif [ -d "$ISAAC_DRONE_RACER_ROOT/../main_flightstack/install" ]; then
    source "$ISAAC_DRONE_RACER_ROOT/../main_flightstack/install/setup.bash"
fi

# Project root on PYTHONPATH so `tasks`, `utils` are importable
export PYTHONPATH="$ISAAC_DRONE_RACER_ROOT:$PYTHONPATH"

exec uv run python ros_bridge/interface_node.py "$@"
