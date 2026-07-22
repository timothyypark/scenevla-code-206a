#!/usr/bin/env python3
# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Betaflight SITL bridge: motor output → Isaac Sim motor actions.

Data flow (full SITL loop):
  Flight stack → cmd_to_rcout → PWM → [socket] → Betaflight SITL
  Betaflight SITL → motor % → [socket] → this node → /rc/motor_actions → Isaac Sim

This allows testing the full real-hardware command path (including Betaflight's
mixer, PID loops, and arming logic) against the Isaac Sim physics engine.

Betaflight SITL protocol (TCP):
  - SITL listens on a configurable port (default 5761)
  - Sim sends: fdm_packet (IMU, position, quaternion)
  - SITL replies: servo_packet (motor outputs as float [0, 1])
  - See: betaflight/src/main/target/SITL/target.h

This node handles the motor output side: receives servo_packet motor values
from a socket connection to Betaflight SITL and publishes them as
/rc/motor_actions for interface_node.py.

Usage:
  ros2 run isaac_sim_bridge sitl_bridge  # if wired into isaac_sim_bridge
  # or run directly:
  python3 sitl.py --ros-args -p sitl_host:=127.0.0.1 -p sitl_port:=5761

Subscribes: (none — reads from TCP socket)
Publishes:  /rc/motor_actions (Float32MultiArray, 4 values in [-1, 1])
"""

import socket
import struct
import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray


# Betaflight SITL servo packet: 16 motor values as float32
_SERVO_PACKET_FMT = "<16f"
_SERVO_PACKET_SIZE = struct.calcsize(_SERVO_PACKET_FMT)

# Betaflight SITL fdm packet sent by the sim
# (position, quaternion, velocity, gyro, accel — see betaflight SITL target.h)
_FDM_PACKET_FMT = "<ddddddddddddddddd"  # 17 doubles
_FDM_PACKET_SIZE = struct.calcsize(_FDM_PACKET_FMT)


class SITLTransfer:
    """Transfer function: Betaflight SITL motor output → Isaac Sim action.

    Betaflight SITL outputs motor values in [0, 1] (fraction of max RPM).
    Isaac Sim expects actions in [-1, 1] where:
      -1 = 0% RPM, 0 = 50% RPM (hover), +1 = 100% RPM

    The mapping: action = motor_frac * 2.0 - 1.0
    """

    def __init__(self, scale: float = 1.0):
        self._scale = scale

    def motor_frac_to_sim_action(self, motor_frac: np.ndarray) -> np.ndarray:
        """Convert Betaflight motor output [0, 1] to sim action [-1, 1].

        Args:
            motor_frac: Array of 4 motor outputs in [0, 1] from SITL.

        Returns:
            Array of 4 motor actions in [-1, 1] for Isaac Sim.
        """
        return np.clip((motor_frac * 2.0 - 1.0) * self._scale, -1.0, 1.0).astype(np.float32)


class SITLBridgeNode(Node):
    """ROS node bridging Betaflight SITL motor output to /rc/motor_actions.

    Connects to Betaflight SITL via TCP, reads servo packets (motor outputs),
    converts them via SITLTransfer, and publishes as Float32MultiArray.
    """

    def __init__(self):
        super().__init__("sitl_bridge")

        self.declare_parameter("sitl_host", "127.0.0.1")
        self.declare_parameter("sitl_port", 5761)
        self.declare_parameter("motor_scale", 1.0)
        self.declare_parameter("reconnect_interval_sec", 2.0)
        self.declare_parameter("motor_actions_topic", "/rc/motor_actions")

        self._host = self.get_parameter("sitl_host").value
        self._port = self.get_parameter("sitl_port").value
        self._reconnect_interval = self.get_parameter("reconnect_interval_sec").value
        out_topic = self.get_parameter("motor_actions_topic").value
        scale = self.get_parameter("motor_scale").value

        self._transfer = SITLTransfer(scale=scale)
        self._pub = self.create_publisher(Float32MultiArray, out_topic, 10)
        self._socket = None
        self._running = True
        self._connected = False

        # Socket reading runs in a background thread
        self._thread = threading.Thread(target=self._socket_loop, daemon=True)
        self._thread.start()

        self.get_logger().info(
            f"SITL bridge: {self._host}:{self._port} → {out_topic} "
            f"(scale={scale})"
        )

    def _connect(self) -> bool:
        """Attempt TCP connection to Betaflight SITL."""
        try:
            self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._socket.settimeout(5.0)
            self._socket.connect((self._host, self._port))
            self._socket.settimeout(1.0)
            self._connected = True
            self.get_logger().info(f"Connected to SITL at {self._host}:{self._port}")
            return True
        except (socket.error, OSError) as e:
            self.get_logger().warn(
                f"Cannot connect to SITL at {self._host}:{self._port}: {e}"
            )
            self._socket = None
            self._connected = False
            return False

    def _socket_loop(self):
        """Background thread: connect, read servo packets, publish."""
        while self._running:
            if not self._connected:
                if not self._connect():
                    time.sleep(self._reconnect_interval)
                    continue

            try:
                data = self._recv_exact(_SERVO_PACKET_SIZE)
                if data is None:
                    self._disconnect()
                    continue

                servos = struct.unpack(_SERVO_PACKET_FMT, data)
                # Betaflight uses motors 0-3 (first 4 servos)
                motor_frac = np.array(servos[:4], dtype=np.float64)
                actions = self._transfer.motor_frac_to_sim_action(motor_frac)

                msg = Float32MultiArray()
                msg.data = actions.tolist()
                self._pub.publish(msg)

            except socket.timeout:
                continue
            except (socket.error, OSError, struct.error) as e:
                self.get_logger().warn(f"SITL socket error: {e}")
                self._disconnect()

    def _recv_exact(self, n: int) -> bytes | None:
        """Read exactly n bytes from socket, or return None on disconnect."""
        buf = b""
        while len(buf) < n:
            try:
                chunk = self._socket.recv(n - len(buf))
            except socket.timeout:
                raise
            if not chunk:
                return None
            buf += chunk
        return buf

    def _disconnect(self):
        """Close socket and mark as disconnected."""
        if self._socket:
            try:
                self._socket.close()
            except OSError:
                pass
        self._socket = None
        self._connected = False
        self.get_logger().info("Disconnected from SITL, will reconnect...")

    def destroy_node(self):
        self._running = False
        self._disconnect()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = SITLBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
