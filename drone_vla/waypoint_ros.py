"""ROS Humble side of the simulator ABI boundary. Run the pinned controller node."""

import argparse
import json
import math
import socket
import time
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from autonomy_msgs.msg import DroneState, VehicleState
from builtin_interfaces.msg import Time
from control.node import GeometricControlNode
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import Point, Quaternion, Vector3
from mavros_msgs.msg import OverrideRCIn, State
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import BatteryState, CameraInfo, Image, Imu
from std_msgs.msg import Bool
from std_srvs.srv import Trigger


def xyz(cls: Any, values: list[float]) -> Any:
    return cls(x=values[0], y=values[1], z=values[2])


class SimTopics(Node):
    def __init__(self, external: bool):
        super().__init__("nighttime_waypoint_bridge")
        self.clock_pub = self.create_publisher(Clock, "/clock", 10)
        self.ref = self.create_publisher(DroneState, "/desired_pose", 10)
        self.mocap = (
            None
            if external
            else self.create_publisher(VehicleState, "/state/vehicle", 10)
        )
        self.fc = self.create_publisher(State, "/state", 10)
        self.imu = self.create_publisher(Imu, "/imu/data_raw", qos_profile_sensor_data)
        self.cam = self.create_publisher(
            Image, "/arducam/image_raw", qos_profile_sensor_data
        )
        self.info = self.create_publisher(
            CameraInfo, "/arducam/camera_info", qos_profile_sensor_data
        )
        self.battery = self.create_publisher(BatteryState, "/battery", 10)
        self.rc: list[int] = []
        self.flight_state = ""
        self.create_subscription(
            DiagnosticArray,
            "/geometric_control_node/diagnostics",
            self.on_diagnostics,
            10,
        )
        self.external_pose: list[float] | None = None
        if external:
            self.create_subscription(
                VehicleState,
                "/state/vehicle",
                self.observe_external,
                qos_profile_sensor_data,
            )
        self.ready = False
        self.create_subscription(OverrideRCIn, "/rc/override", self.on_rc, 10)
        self.create_subscription(
            Bool, "/geometric_control_node/takeoff_ready", self.on_ready, 10
        )
        self.arm = self.create_client(Trigger, "/geometric_control_node/arm")
        self.start = self.create_client(Trigger, "/geometric_control_node/start")
        self.tracking = False
        self.software_armed = False

    def on_rc(self, message: OverrideRCIn) -> None:
        self.rc = [int(channel) for channel in message.channels[:4]]

    def on_ready(self, message: Bool) -> None:
        self.ready = message.data

    def on_diagnostics(self, message: DiagnosticArray) -> None:
        for status in message.status:
            for item in status.values:
                if item.key == "flight_state":
                    self.flight_state = item.value

    def observe_external(self, message: VehicleState) -> None:
        p, q = message.position_inertial, message.orientation
        self.external_pose = (
            [p.x, p.y, p.z, q.w, q.x, q.y, q.z] if message.valid else None
        )

    def publish(self, data: dict, output: Path) -> None:
        ns = round(data["stamp"] * 1e9)
        stamp = Time(sec=ns // 10**9, nanosec=ns % 10**9)
        self.clock_pub.publish(Clock(clock=stamp))
        if self.mocap:
            msg = VehicleState()
            msg.header.stamp, msg.header.frame_id, msg.child_frame_id = (
                stamp,
                "map",
                "base_link",
            )
            msg.position_inertial = xyz(Point, data["pose"][:3])
            q = data["pose"][3:]
            msg.orientation = Quaternion(w=q[0], x=q[1], y=q[2], z=q[3])
            msg.velocity_inertial = xyz(Vector3, data["velocity"])
            msg.body_rates = xyz(Vector3, data["rates"])
            msg.valid = True
            self.mocap.publish(msg)

        ref = DroneState()
        ref.header.stamp, ref.header.frame_id = stamp, "map"
        ref.pose.header = ref.twist.header = ref.header
        ref.pose.pose.position = xyz(Point, data["reference"][:3])
        yaw = data["reference"][3]
        ref.pose.pose.orientation = Quaternion(w=math.cos(yaw / 2), z=math.sin(yaw / 2))
        ref.twist.twist.linear = xyz(Vector3, data["ref_velocity"])
        self.ref.publish(ref)
        self.fc.publish(State(connected=True, armed=data["armed"], mode="ACRO"))
        self.battery.publish(BatteryState(voltage=24.0, present=True))
        imu = Imu()
        imu.header.stamp, imu.header.frame_id = stamp, "base_link"
        imu.orientation_covariance[0] = -1.0
        imu.angular_velocity = xyz(Vector3, data["gyro"])
        imu.linear_acceleration = xyz(Vector3, data["specific_force"])
        self.imu.publish(imu)
        if data["image"]:
            rgb = np.load(output / "ros_rgb.npy", allow_pickle=False)
            image = Image()
            image.header.stamp, image.header.frame_id = stamp, "arducam"
            image.height, image.width = rgb.shape[:2]
            image.encoding, image.step, image.data = (
                "rgb8",
                rgb.shape[1] * 3,
                rgb.tobytes(),
            )
            self.cam.publish(image)
            info = CameraInfo()
            info.header, info.width, info.height = (
                image.header,
                image.width,
                image.height,
            )
            f = image.width / 2
            info.k = [f, 0.0, f, 0.0, f, image.height / 2, 0.0, 0.0, 1.0]
            info.r = np.eye(3).ravel().tolist()
            info.p = np.c_[np.array(info.k).reshape(3, 3), np.zeros(3)].ravel().tolist()
            info.distortion_model, info.d = "plumb_bob", [0.0] * 5
            self.info.publish(info)

    def tick(self, data: dict, output: Path, executor: SingleThreadedExecutor) -> dict:
        self.publish(data, output)
        self.rc = []
        deadline = time.monotonic() + 2
        while not self.rc:
            assert time.monotonic() < deadline, "ROS controller command stream stopped"
            executor.spin_once(timeout_sec=0.02)
        if self.ready and not self.tracking:
            client = self.start if self.software_armed else self.arm
            future = client.call_async(Trigger.Request())
            executor.spin_until_future_complete(future, timeout_sec=1)
            result = future.result()
            if result and result.success:
                if self.software_armed:
                    self.tracking = True
                self.software_armed = True
        return {
            "rc": self.rc,
            "released": self.tracking
            and self.flight_state == "TRACKING"
            and 1050 < self.rc[2] <= 2000,
            "flight_state": self.flight_state,
            "estimate": data["pose"] if self.mocap else self.external_pose,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    rclpy.init(args=[])
    try:
        topics = SimTopics(args.external)
        overrides = {
            "use_sim_time": True,
            "command_source": "policy_reference",
            "origin.anchor": "current",
            "fault_handling_enabled": True,
            "preflight.watch": ["/imu/data_raw:0.5"],
            "geometric.dob_tau_s": 0.25,
            "geometric.motor_tau_s": 0.011,
        }
        ctrl = GeometricControlNode(
            cli_args=[
                "--ros-args",
                "--params-file",
                "external/flightstack/config/aigp_drone691460/control.yaml",
            ],
            parameter_overrides=[Parameter(k, value=v) for k, v in overrides.items()],
        )
        executor = SingleThreadedExecutor()
        executor.add_node(ctrl)
        executor.add_node(topics)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.connect(str(args.socket))
            with conn.makefile("rwb") as stream:
                for line in stream:
                    reply = topics.tick(json.loads(line), args.output, executor)
                    stream.write(json.dumps(reply).encode() + b"\n")
                    stream.flush()
        executor.shutdown()
        ctrl.destroy_node()
        topics.destroy_node()
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
