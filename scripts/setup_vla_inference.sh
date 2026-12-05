#!/usr/bin/env bash
# Build the repository's gyro-clocked firmware in its own source tree.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
out="$root/outputs/waypoint_tools/betaflight"
patchfile="$root/patches/betaflight/sitl-clock-coherence.patch"
mkdir -p "$out"
if [[ ! -f "$out/src/main/target/SITL/sim_clock.h" ]]; then
    git -C external/betaflight archive 738127e7e11da587f63b9531ec732a37bdb436b0 | tar -x -C "$out"
    patch -d "$out" -p1 < "$patchfile"
fi
make -C "$out" TARGET=SITL ARM_SDK_DIR=/usr -j4 obj/betaflight_4.4.3_SITL.hex
if [[ "${1:-}" == --ros ]]; then
    # ROS generator scripts use /usr/bin/env python3. A Conda interpreter
    # cannot load the system rosidl generators even if CMake finds Python.
    export PATH="/usr/bin:/bin:$PATH"
    set +u
    source /opt/ros/humble/setup.bash
    colcon --log-base outputs/waypoint_tools/ros-log build --base-paths external/flightstack/src/autonomy_msgs \
        --build-base outputs/waypoint_tools/ros-build --install-base outputs/waypoint_tools/ros-install \
        --cmake-clean-cache --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 -DPYTHON_EXECUTABLE=/usr/bin/python3
fi
