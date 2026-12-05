"""Run ROS with its own Python ABI and transport one stamped simulator sample at a time."""

import argparse
import json
import os
import socket
import subprocess
import tempfile
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from io import BufferedRWPair
from pathlib import Path

import numpy as np
from control.state import StateVector

from drone_vla.waypoint_execution import Reference
from flightstack_sim.numeric import NumericPlant


class RosController:
    def __init__(self, stream: BufferedRWPair, output: Path):
        self.stream, self.output = stream, output

    @classmethod
    @contextmanager
    def open(cls, args: argparse.Namespace) -> Generator["RosController", None, None]:
        with ExitStack() as resources:
            temp = Path(resources.enter_context(tempfile.TemporaryDirectory()))
            address = temp / "control.sock"
            listener = resources.enter_context(
                socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            )
            listener.bind(str(address))
            listener.listen(1)
            listener.settimeout(15)
            log = resources.enter_context((args.output / "ros.log").open("w"))
            cmd = ["scripts/run_vla_ros_control.sh", str(address), str(args.output)]
            if args.feedback == "external":
                cmd.append("--external")
            env = {
                **os.environ,
                "ROS_DOMAIN_ID": str(args.ros_domain),
                "ROS_LOG_DIR": str(args.output.resolve() / "ros-logs"),
            }
            env.pop("LD_LIBRARY_PATH", None)
            env.pop("PYTHONPATH", None)
            proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                conn, _ = listener.accept()
                with conn, conn.makefile("rwb") as stream:
                    conn.settimeout(4.0)
                    yield cls(stream, args.output)
            finally:
                try:
                    proc.wait(2)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(5)

    def command(
        self,
        stamp: float,
        plant: NumericPlant,
        estimate: StateVector,
        ref: Reference,
        armed: bool,
        image: np.ndarray | None,
    ) -> dict:
        if image is not None:
            # The one-request/one-reply protocol fences both sides of this write.
            np.save(self.output / "ros_rgb.npy", image, allow_pickle=False)
        packet = {
            "stamp": stamp,
            "pose": np.r_[estimate.position, estimate.orientation].tolist(),
            "velocity": estimate.velocity.tolist(),
            "rates": estimate.body_rates.tolist(),
            "gyro": plant.w.tolist(),
            "specific_force": plant.specific_force.tolist(),
            "reference": ref.pose.tolist(),
            "ref_velocity": ref.velocity[:3].tolist(),
            "armed": armed,
            "image": image is not None,
        }
        self.stream.write(json.dumps(packet, allow_nan=False).encode() + b"\n")
        self.stream.flush()
        line = self.stream.readline()
        assert line, f"ROS controller exited; see {self.output / 'ros.log'}"
        return json.loads(line)
