#!/usr/bin/env bash
# ROS Humble's generated messages and rclpy require the system Python 3.10 ABI.
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash
source outputs/waypoint_tools/ros-install/setup.bash
export PYTHONPATH="$PWD:$PWD/external/flightstack/src/control:$PWD/external/flightstack/src/interfaces/betaflight/betaflight_control:$PYTHONPATH"
export ROS_LOCALHOST_ONLY=1
exec uv run --no-project --python /usr/bin/python3 python -m drone_vla.waypoint_ros "$@"
