"""Isaac adapter; imported only after starting its SimulationApp."""

import importlib
from pathlib import Path
from typing import Any

import isaaclab.sim as sim_utils
import numpy as np
import torch
import warp as wp
from isaaclab.assets import RigidObjectCfg
from isaaclab_physx.assets import RigidObject
from isaaclab_physx.sim.schemas import CollisionPropertiesCfg, PhysxRigidBodyPropertiesCfg
from scipy.spatial.transform import Rotation

from flightstack_sim.assets import asset_path
from flightstack_sim.numeric import NumericPlant
from flightstack_sim.scoring import Array, Course

DEFAULT_GATE_ASSET = asset_path("gate/aigp_physical_qualifier_gate_ben.usda")
DEFAULT_DRONE_ASSET = asset_path("archer_b2.usda")


class PhysxPlant(NumericPlant):
    def __init__(
        self,
        hardware: Path,
        dt: float,
        position: Array,
        yaw: float,
        *,
        course: Course,
        device: str,
        gate_asset: Path = DEFAULT_GATE_ASSET,
        drone_asset: Path = DEFAULT_DRONE_ASSET,
        light_intensity: float = 2000.0,
    ) -> None:
        super().__init__(hardware, position, yaw, dt)
        self.fixture_pose = np.r_[position, self.rotation.as_quat()]
        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device=device, render_interval=8))
        self.sim.set_camera_view(eye=tuple(position + [-1.1, -1.2, 0.65]), target=tuple(position))
        ground = sim_utils.GroundPlaneCfg()
        assert callable(ground.func)
        ground.func("/World/Ground", ground)
        light = sim_utils.DomeLightCfg(intensity=light_intensity)
        assert callable(light.func)
        light.func("/World/Light", light)
        # Ben's original AI-GP asset is referenced intact. The existing course
        # bars own collision; the referenced asset supplies appearance only.
        assert gate_asset.is_file(), f"Missing AI-GP gate asset: {gate_asset}"
        usd = importlib.import_module("omni.usd")
        # This Kit build's generated USD stubs annotate C++ object factories
        # as returning None; keep the dynamic USD boundary explicitly typed.
        geometry: Any = importlib.import_module("pxr.UsdGeom")
        physics: Any = importlib.import_module("pxr.UsdPhysics")
        gf = importlib.import_module("pxr.Gf")
        usd_core = importlib.import_module("pxr.Usd")
        stage = usd.get_context().get_stage()
        seen: set[tuple] = set()
        for i in range(len(course.centres)):
            centre, normal = course.centres[i], course.normals[i]
            key = tuple(centre.round(5))
            if key in seen or i in course.virtual:
                continue
            seen.add(key)
            angle = np.arctan2(normal[1], normal[0])
            quat = (0.0, 0.0, float(np.sin(angle / 2)), float(np.cos(angle / 2)))
            left = np.array([-normal[1], normal[0], 0])
            iw, ih = course.inner
            ow, oh = course.outer
            bars = [
                (0, -(ow + iw) / 2, 0, course.depth, ow - iw, 2 * oh),
                (0, (ow + iw) / 2, 0, course.depth, ow - iw, 2 * oh),
                (0, 0, -(oh + ih) / 2, course.depth, 2 * iw, oh - ih),
                (0, 0, (oh + ih) / 2, course.depth, 2 * iw, oh - ih),
            ]
            for j, (_, side, height, sx, sy, sz) in enumerate(bars):
                bar = sim_utils.CuboidCfg(
                    size=(float(sx), float(sy), float(sz)),
                    collision_props=CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.5, 0.1)),
                )
                assert callable(bar.func)
                bar.func(
                    f"/World/Gate_{i}/Bar_{j}",
                    bar,
                    translation=tuple(centre + side * left + [0, 0, height]),
                    orientation=quat,
                )
                geometry.Imageable(stage.GetPrimAtPath(f"/World/Gate_{i}/Bar_{j}")).MakeInvisible()
            skin = geometry.Xform.Define(stage, f"/World/GateSkin_{i}")
            skin.GetPrim().GetReferences().AddReference(str(gate_asset.resolve()))
            skin.AddTranslateOp().Set(gf.Vec3d(*(centre - [0, 0, oh])))
            skin.AddRotateZOp().Set(float(np.degrees(angle)))
            skin.AddScaleOp().Set(gf.Vec3f(course.depth / 0.26, ow / 1.35, oh / 1.35))
            for prim in usd_core.PrimRange(skin.GetPrim()):
                if prim.HasAPI(physics.RigidBodyAPI):
                    prim.RemoveAPI(physics.RigidBodyAPI)
                if prim.HasAPI(physics.CollisionAPI):
                    prim.RemoveAPI(physics.CollisionAPI)
        # The supported preflight pose is an elevated landing pad at the
        # surveyed course start; it remains visible after takeoff.
        pad = sim_utils.CuboidCfg(
            size=(1.0, 1.0, 0.08),
            collision_props=CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.08, 0.12, 0.18)),
        )
        assert callable(pad.func)
        pad.func("/World/LandingPad", pad, translation=tuple(position - [0, 0, 0.14]))
        for index, (offset, size) in enumerate(
            (
                ((-0.2, 0, 0), (0.06, 0.5, 0.002)),
                ((0.2, 0, 0), (0.06, 0.5, 0.002)),
                ((0, 0, 0), (0.4, 0.06, 0.002)),
            )
        ):
            marking = sim_utils.CuboidCfg(
                size=size,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.9, 0.9)),
            )
            assert callable(marking.func)
            marking.func(
                f"/World/LandingPad/H_{index}",
                marking,
                translation=tuple(np.asarray(offset) + [0, 0, 0.041]),
            )
        self.body = RigidObject(
            RigidObjectCfg(
                prim_path="/World/Drone",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=str(drone_asset),
                    rigid_props=PhysxRigidBodyPropertiesCfg(linear_damping=0, angular_damping=0),
                    mass_props=sim_utils.MassPropertiesCfg(mass=self.model.mass),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(position), rot=tuple(self.rotation.as_quat())),
            )
        )
        self.sim.reset()
        self.body.write_root_pose_to_sim_index(root_pose=self.body.data.default_root_pose.torch.clone())
        self.body.write_root_velocity_to_sim_index(root_velocity=self.body.data.default_root_vel.torch.clone())
        self.body.reset()
        measured_mass = float(wp.to_torch(self.body.root_view.get_masses())[0])
        assert np.isclose(measured_mass, self.model.mass), "PhysX mass differs from the airframe"
        # PhysX consumes model properties on the CPU. IsaacLab 6's indexed
        # setter copies asynchronously into a pinned host buffer then consumes
        # it before synchronization, installing zero inertia (locked rotation).
        inertia = np.diag(self.model.inertia).reshape(1, 9).astype(np.float32)
        self.body.root_view.set_inertias(
            wp.array(inertia, dtype=wp.float32, device="cpu"),
            indices=wp.array([0], dtype=wp.int32, device="cpu"),
        )
        measured_inertia = wp.to_torch(self.body.root_view.get_inertias()).cpu().numpy()
        assert np.allclose(measured_inertia, inertia), "PhysX inertia differs from the calibrated airframe"
        self.ticks = 0
        self.physics_step_origin = self.sim.get_physics_step_count()

    def reset_fixture(self) -> None:
        """Restore the supported start pose after warming GPU/render kernels."""
        pose = torch.tensor(self.fixture_pose[None], dtype=torch.float32, device=self.sim.device)
        self.body.write_root_pose_to_sim_index(root_pose=pose)
        self.body.write_root_velocity_to_sim_index(root_velocity=self.body.data.default_root_vel.torch.clone())
        self.body.reset()
        self.p = pose[0, :3].cpu().numpy().astype(float)
        self.v, self.w = np.zeros(3), np.zeros(3)
        self.rotation = Rotation.from_quat(pose[0, 3:7].cpu().numpy())
        self.model.forces[:] = 0
        self.specific_force = np.array([0.0, 0.0, self.model.gravity])
        self.t, self.ticks = 0.0, 0
        self.physics_step_origin = self.sim.get_physics_step_count()

    def step(self, commands: Array) -> None:
        force, torque = self.wrench(commands)
        previous_velocity = self.v.copy()
        self.body.permanent_wrench_composer.set_forces_and_torques_index(
            torch.tensor(force.reshape(1, 1, 3), device=self.sim.device, dtype=torch.float32),
            torch.tensor(torque.reshape(1, 1, 3), device=self.sim.device, dtype=torch.float32),
        )
        self.body.write_data_to_sim()
        # Keep physics advancement explicit and independent of camera cadence.
        self.sim.step(render=False)
        # Cameras.capture owns GUI/render cadence, independently of physics.
        self.body.update(self.dt)
        pose = self.body.data.root_link_pose_w.torch[0].detach().cpu().numpy().astype(float)
        velocity = self.body.data.root_link_vel_w.torch[0].detach().cpu().numpy().astype(float)
        self.p, self.v = pose[:3], velocity[:3]
        self.rotation = Rotation.from_quat(pose[3:7])
        self.w = self.rotation.inv().apply(velocity[3:])
        self.specific_force = self.rotation.inv().apply(
            (self.v - previous_velocity) / self.dt + [0, 0, self.model.gravity]
        )
        self.t += self.dt
        self.ticks += 1
        if self.sim.get_physics_step_count() - self.physics_step_origin != self.ticks:
            raise RuntimeError("PhysX clock advanced outside the commanded physics steps")
