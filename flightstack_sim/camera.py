"""Rendered, rectified camera observations and an orbit view from Isaac."""

from collections.abc import Callable
from pathlib import Path

import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.sensors import Camera, CameraCfg

from flightstack_sim.calibration import write_camera_calibration
from flightstack_sim.numeric import NumericPlant


class Cameras:
    def __init__(self, root: Path, output: Path, device: str) -> None:
        self.output, self.device = output, device
        output.mkdir(parents=True, exist_ok=True)
        (output / "camera.npz").unlink(missing_ok=True)
        calibration = write_camera_calibration(root, output / "kalibr_imucam_chain.yaml")
        self.mount = np.linalg.inv(np.asarray(calibration["T_cam_imu"]))
        self.width, self.height = calibration["resolution"]
        # Omniverse pinhole rendering uses centered, square pixels. Export that
        # actual synthetic camera, not the hardware distortion or time delay.
        focal = calibration["intrinsics"][0]
        self.k = np.array([[focal, 0, self.width / 2], [0, focal, self.height / 2], [0, 0, 1]])
        self.fpv = Camera(
            CameraCfg(
                prim_path="/World/Drone/body/Sensors/IMU/CameraOptical/PrimaryCamera",
                width=self.width,
                height=self.height,
                data_types=["rgb"],
                update_period=0,
                spawn=None,
            )
        )
        self.orbit = Camera(
            CameraCfg(
                prim_path="/World/OverviewCamera",
                width=960,
                height=540,
                data_types=["rgb"],
                update_period=0,
                spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.1, 200.0)),
            )
        )

    def initialize(self) -> None:
        self.fpv.set_intrinsic_matrices(torch.as_tensor(self.k[None], device=self.device, dtype=torch.float32))
        self.orbit.set_world_poses_from_view(
            eyes=torch.tensor([[42.0, 22.0, 35.0]], device=self.device),
            targets=torch.tensor([[3.0, -10.0, 1.0]], device=self.device),
        )

    def capture(self, plant: NumericPlant, stamp: float, render: Callable[[], None]) -> None:
        import cv2

        # The camera is a child of the rigid body; USD/PhysX owns its world pose.
        render()
        self.fpv.update(0.1, force_recompute=True)
        self.orbit.update(0.1, force_recompute=True)
        fpv_output, orbit_output = self.fpv.data.output, self.orbit.data.output
        assert fpv_output is not None and orbit_output is not None
        rgb = fpv_output["rgb"][0, :, :, :3].cpu().numpy()
        overview = orbit_output["rgb"][0, :, :, :3].cpu().numpy()
        # Atomic replacement keeps the ROS process independent of Isaac's
        # Python/ROS ABI, and preserves the image's simulation timestamp.
        with (self.output / "camera.tmp").open("wb") as stream:
            np.savez(stream, rgb=rgb, stamp=stamp, k=self.k)
        (self.output / "camera.tmp").replace(self.output / "camera.npz")
        for name, pixels in (("camera", rgb), ("overview", overview)):
            path = self.output / f"{name}.tmp.png"
            assert cv2.imwrite(str(path), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
            path.replace(self.output / f"{name}.png")
