#!/usr/bin/env python3
# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Verify ROS telemetry from the Isaac ROS bridge (interface_node).

Run this while the bridge is running in another terminal:
  source /opt/ros/humble/setup.bash
  cd isaac_drone_racer_private
  python3 drone_racer/ros/scripts/verify_telemetry.py

Expects these topics to receive at least one message within 15s:
  /drone/state/pose, /drone/state/twist, /drone/state/raw, /drone/state/rc_active

Optional: /sim/go, /localization_msg, /camera/image_raw
"""

import sys
import time

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
    from geometry_msgs.msg import Pose, Twist
    from std_msgs.msg import Bool, Float32, Float32MultiArray
    from sensor_msgs.msg import Image
except ImportError as e:
    print("ROS2 not sourced or missing packages:", e)
    sys.exit(1)

EXPECTED = [
    ("/drone/state/pose", Pose),
    ("/drone/state/twist", Twist),
    ("/drone/state/raw", Float32MultiArray),
    ("/drone/state/rc_active", Bool),
]
OPTIONAL = [
    ("/drone/state/obs_full", Float32MultiArray),
    ("/drone/state/actions_cmd", Float32MultiArray),
    ("/drone/state/reward", Float32),
    ("/drone/state/done", Bool),
    ("/camera/image_raw", Image),
    ("/sim/go", Bool),
]

QOS = QoSProfile(
    reliability=QoSReliabilityPolicy.BEST_EFFORT,
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=1,
)


def main():
    rclpy.init()
    node = Node("verify_telemetry")
    received = {}

    def make_cb(topic):
        def cb(_msg):
            received[topic] = True
        return cb

    for topic, msg_type in EXPECTED + OPTIONAL:
        received[topic] = False
        node.create_subscription(msg_type, topic, make_cb(topic), QOS)

    timeout_sec = 15.0
    start = time.monotonic()
    while time.monotonic() - start < timeout_sec:
        rclpy.spin_once(node, timeout_sec=0.1)
        if all(received[t] for t, _ in EXPECTED):
            break

    node.destroy_node()
    rclpy.shutdown()

    all_ok = True
    for topic, _ in EXPECTED:
        ok = received.get(topic, False)
        all_ok = all_ok and ok
        print(f"  {'OK' if ok else 'MISSING'}  {topic}")
    for topic, _ in OPTIONAL:
        ok = received.get(topic, False)
        print(f"  {'OK' if ok else '-'}  {topic} (optional)")

    if all_ok:
        print("\nTelemetry check PASSED.")
        return 0
    print("\nTelemetry check FAILED: expected topics did not receive data.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
