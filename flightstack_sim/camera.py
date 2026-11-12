"""Rendered, rectified camera observations and an orbit view from Isaac."""

from __future__ import annotations

import importlib
import json
import math
import time
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any

import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.sensors import Camera, CameraCfg
from scipy.spatial.transform import Rotation

from flightstack_sim.calibration import (
    ARDUCAM_PRIM,
    ARDUCAM_UPTILT_DEG,
    arducam_mount,
    write_camera_calibration,
)
from flightstack_sim.camera_rig import configure_arducam

if TYPE_CHECKING:
    from flightstack_sim.numeric import NumericPlant
from flightstack_sim.scoring import Course
from flightstack_sim.visual_dataset import (
    Appearance,
    appearance,
    appearance_dict,
    project_gates,
)


class RGBCamera:
    """One RGB render product with explicit optics; no plant or firmware dependency."""

    def __init__(
        self, prim_path: str, width: int, height: int, k: np.ndarray, device: str
    ) -> None:
        self.device, self.width, self.height, self.k = device, width, height, k
        self.timings: dict[str, float] = {}
        self.arducam = Camera(
            CameraCfg(
                prim_path=prim_path,
                width=width,
                height=height,
                data_types=["rgb"],
                update_period=0,
                spawn=None,
            )
        )

    def initialize(self) -> None:
        # Lab 2.3's camera pose buffers query USD, whose transforms can lag
        # PhysX. Query the same Fabric hierarchy used by rendering explicitly.
        prims: Any = importlib.import_module("isaacsim.core.prims")
        self.pose_view = prims.XFormPrim(
            self.arducam.cfg.prim_path, reset_xform_properties=False
        )
        self.pose_view.initialize()
        self.arducam.set_intrinsic_matrices(
            torch.as_tensor(self.k[None], device=self.device, dtype=torch.float32)
        )

    def capture_rgb(self, render: Callable[[], None]) -> np.ndarray:
        self.render_view(render)
        return self.read_rgb()

    def render_view(self, render: Callable[[], None]) -> None:
        # Propagate the latest rigid-body pose through the camera hierarchy
        # before rendering, rather than first updating it when labeling RGB.
        started = time.monotonic()
        self.pose_view.get_world_poses(usd=False)
        synced = time.monotonic()
        render()
        self.timings = {
            "camera_sync_s": synced - started,
            "render_s": time.monotonic() - synced,
        }

    def read_rgb(self) -> np.ndarray:
        started = time.monotonic()
        self.arducam.update(0.0, force_recompute=True)
        updated = time.monotonic()
        rgb = self.arducam.data.output["rgb"][0, :, :, :3].cpu().numpy()
        self.timings.update(
            camera_update_s=updated - started, readback_s=time.monotonic() - updated
        )
        return rgb

    def optical_pose(self) -> np.ndarray:
        positions, quaternions = self.pose_view.get_world_poses(usd=False)
        pose = np.eye(4)
        pose[:3, 3] = positions[0].cpu().numpy()
        quat = quaternions[0].cpu().numpy()
        # Fabric camera axes are OpenGL; the recording uses optical RDF.
        pose[:3, :3] = Rotation.from_quat(np.roll(quat, -1)).as_matrix() @ np.diag(
            [1, -1, -1]
        )
        return pose


class OnboardCamera(RGBCamera):
    def __init__(
        self,
        root: Path,
        output: Path,
        device: str,
        uptilt_deg: float = ARDUCAM_UPTILT_DEG,
        *,
        pilot: bool = False,
        hfov_deg: float = 90.0,
    ) -> None:
        self.output, self.device = output, device
        self.pilot, self.hfov_deg, self.uptilt_deg = pilot, hfov_deg, uptilt_deg
        self.timings: dict[str, float] = {}
        assert pilot or (hfov_deg == 90.0), "Custom FOV requires --pilot-camera"
        self.body_from_camera = arducam_mount(uptilt_deg)
        output.mkdir(parents=True, exist_ok=True)
        (output / "camera.npz").unlink(missing_ok=True)
        calibration = write_camera_calibration(
            root, output / "kalibr_imucam_chain.yaml", uptilt_deg
        )
        self.calibration = calibration
        context: Any = importlib.import_module("omni.usd").get_context()
        stage = context.get_stage()
        camera_path = f"/World/Drone/body/{ARDUCAM_PRIM}"
        if pilot:
            geometry: Any = importlib.import_module("pxr.UsdGeom")
            camera_path = "/World/Drone/body/PilotCamera"
            geometry.Camera.Define(stage, camera_path)
            calibration["scope"] = (
                "configurable_synthetic_pilot_camera_not_hardware_calibration"
            )
        else:
            configure_arducam(stage, "/World/Drone/body", uptilt_deg)
        self.mount = np.linalg.inv(np.asarray(calibration["T_cam_imu"]))
        self.width, self.height = calibration["resolution"]
        # Omniverse pinhole rendering uses centered, square pixels. Export that
        # actual synthetic camera, not the hardware distortion or time delay.
        focal = self.width / (2 * math.tan(math.radians(hfov_deg) / 2))
        self.k = np.array(
            [[focal, 0, self.width / 2], [0, focal, self.height / 2], [0, 0, 1]]
        )
        # The 12 MP Arducam is the only VIO/perception input. Its synthetic
        # stream is reduced to 640x360; the second onboard camera is FPV-only.
        super().__init__(camera_path, self.width, self.height, self.k, device)
        if pilot:
            self.set_view(hfov_deg, uptilt_deg, initialize=False)

    def set_view(
        self, hfov_deg: float, uptilt_deg: float, *, initialize: bool = True
    ) -> None:
        assert self.pilot, (
            "Keep the calibrated Arducam fixed; select --pilot-camera for adjustable optics"
        )
        assert 60 <= hfov_deg <= 130 and 0 <= uptilt_deg <= 60
        self.hfov_deg, self.uptilt_deg = hfov_deg, uptilt_deg
        self.body_from_camera = arducam_mount(uptilt_deg)
        focal = self.width / (2 * math.tan(math.radians(hfov_deg) / 2))
        self.k[0, 0] = self.k[1, 1] = focal
        self.calibration["intrinsics"] = [focal, focal, self.width / 2, self.height / 2]
        self.calibration.update(hfov_deg=hfov_deg, uptilt_deg=uptilt_deg)
        context: Any = importlib.import_module("omni.usd").get_context()
        geometry: Any = importlib.import_module("pxr.UsdGeom")
        gf: Any = importlib.import_module("pxr.Gf")
        camera = geometry.Camera(
            context.get_stage().GetPrimAtPath(self.arducam.cfg.prim_path)
        )
        camera.CreateFocalLengthAttr(20.0)
        camera.CreateHorizontalApertureAttr(20 * self.width / focal)
        camera.CreateVerticalApertureAttr(20 * self.height / focal)
        camera.CreateClippingRangeAttr(gf.Vec2f(0.03, 200.0))
        pose = self.body_from_camera @ np.diag([1.0, -1.0, -1.0, 1.0])
        geometry.Xformable(camera.GetPrim()).MakeMatrixXform().Set(
            gf.Matrix4d(pose.T.tolist())
        )
        # T_cam_imu must follow the synthetic camera too.
        imu: Any = geometry.Xformable(
            context.get_stage().GetPrimAtPath("/World/Drone/body/Sensors/IMU")
        )
        self.calibration["T_cam_imu"] = (
            np.linalg.inv(self.body_from_camera)
            @ np.asarray(imu.GetLocalTransformation()).T
        ).tolist()
        if initialize:
            self.arducam.set_intrinsic_matrices(
                torch.as_tensor(self.k[None], device=self.device, dtype=torch.float32)
            )


class Cameras(OnboardCamera):
    def __init__(
        self,
        root: Path,
        output: Path,
        device: str,
        uptilt_deg: float = ARDUCAM_UPTILT_DEG,
    ) -> None:
        super().__init__(root, output, device, uptilt_deg)
        self.dataset_enabled, self.randomize_background = False, False
        self.visual_seed, self.background_interval_s = 0, 2.0
        self.appearance: Appearance | None = None
        self.dataset_index, self.last_dataset_stamp = 0, float("-inf")
        self.orbit = Camera(
            CameraCfg(
                prim_path="/World/OverviewCamera",
                width=960,
                height=540,
                data_types=["rgb"],
                update_period=0,
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=18.0, clipping_range=(0.1, 200.0)
                ),
            )
        )

    def configure_visuals(
        self,
        course: Course,
        gate_map: Path,
        *,
        randomize: bool,
        seed: int,
        interval: float,
        record: bool,
    ) -> None:
        """Enable visual-only variation and a separate truth-label recording sink."""
        appearance(seed, 0.0, interval)  # Validate even before the first render.
        self.course = course
        self.dataset_enabled, self.randomize_background = record, randomize
        self.visual_seed, self.background_interval_s = seed, interval
        if record:
            folder = self.output / "perception_dataset"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "images").mkdir(exist_ok=True)
            if (folder / "frames.jsonl").exists():
                raise ValueError(
                    "Perception dataset already exists; select a fresh output directory"
                )
            manifest = {
                "schema": "aigp_projected_apertures_v1",
                "label_source": "surveyed_map_and_simulation_truth",
                "visibility_scope": "geometric_only",
                "occlusion_verified": False,
                "camera": self.calibration,
                "T_body_camera_optical": self.body_from_camera.tolist(),
                "gate_map": str(gate_map.resolve()),
                "gate_map_sha256": sha256(gate_map.read_bytes()).hexdigest(),
                "visual_seed": seed,
                "background_interval_s": interval,
                "randomize_background": randomize,
                "appearance_scope": "ground_color_only_fixed_lighting_and_assets",
                "capture_max_hz": 10.0,
                "flight_only": True,
                "corner_order": [
                    "negative_lateral_upper",
                    "positive_lateral_upper",
                    "positive_lateral_lower",
                    "negative_lateral_lower",
                ],
            }
            (folder / "manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )

    def update_background(self, stamp: float) -> None:
        if not self.randomize_background:
            return
        profile = appearance(self.visual_seed, stamp, self.background_interval_s)
        if self.appearance is not None and profile.index == self.appearance.index:
            return
        usd = importlib.import_module("pxr.Usd")
        # Generated USD factory stubs return None despite runtime object APIs.
        shade: Any = importlib.import_module("pxr.UsdShade")
        geometry = importlib.import_module("pxr.UsdGeom")
        sdf = importlib.import_module("pxr.Sdf")
        gf = importlib.import_module("pxr.Gf")
        context: Any = importlib.import_module("omni.usd").get_context()
        stage = context.get_stage()
        material = shade.Material.Define(
            stage, "/World/VisualRandomization/GroundMaterial"
        )
        shader = shade.Shader.Define(
            stage, "/World/VisualRandomization/GroundMaterial/Shader"
        )
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", sdf.ValueTypeNames.Color3f).Set(
            gf.Vec3f(*profile.ground_rgb)
        )
        shader.CreateInput("roughness", sdf.ValueTypeNames.Float).Set(0.85)
        material.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(), "surface"
        )
        for prim in usd.PrimRange(stage.GetPrimAtPath("/World/Ground")):
            if prim.IsA(geometry.Mesh):
                shade.MaterialBindingAPI.Apply(prim).Bind(material)
        self.appearance = profile

    def initialize(self) -> None:
        super().initialize()
        self.orbit.set_world_poses_from_view(
            eyes=torch.tensor([[42.0, 22.0, 35.0]], device=self.device),
            targets=torch.tensor([[3.0, -10.0, 1.0]], device=self.device),
        )

    def capture(
        self, plant: NumericPlant, stamp: float, render: Callable[[], None]
    ) -> None:
        import cv2

        # The camera is a child of the rigid body; USD/PhysX owns its world pose.
        # Keep the preflight image stable for static VIO initialization.
        self.update_background(float(plant.t))
        rgb = self.capture_rgb(render)
        self.orbit.update(0.1, force_recompute=True)
        orbit_output = self.orbit.data.output
        assert orbit_output is not None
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
        if (
            self.dataset_enabled
            and plant.t > 0
            and stamp - self.last_dataset_stamp >= 0.1 - 1e-9
        ):
            world_from_body = np.eye(4)
            world_from_body[:3, :3], world_from_body[:3, 3] = (
                plant.rotation.as_matrix(),
                plant.p,
            )
            world_from_camera = world_from_body @ self.body_from_camera
            folder = self.output / "perception_dataset"
            relative = f"images/{self.dataset_index:08d}.png"
            assert cv2.imwrite(
                str(folder / relative), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            )
            frame = {
                "frame_id": self.dataset_index,
                "image": relative,
                "stamp": float(stamp),
                "flight_time_s": float(plant.t),
                "width": self.width,
                "height": self.height,
                "K": self.k.tolist(),
                "T_world_camera_optical": world_from_camera.tolist(),
                "calibration": "manifest.json",
                "appearance": appearance_dict(self.appearance),
                "gates": project_gates(
                    self.course, world_from_camera, self.k, self.width, self.height
                ),
            }
            with (folder / "frames.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(frame, allow_nan=False) + "\n")
            self.dataset_index += 1
            self.last_dataset_stamp = stamp
