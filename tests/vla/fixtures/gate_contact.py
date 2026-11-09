"""Test-only elevated fixture over a PVC rail; actual session and firmware.

No transport/plant mocks or production spawn changes. Low throttle releases the
Archer to fall onto the rail. This tests contact handling, not piloting skill.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    launcher = AppLauncher(headless=True, enable_cameras=True, device="cpu")
    try:
        import numpy as np
        from isaaclab.sensors import ContactSensor, ContactSensorCfg

        from drone_vla.gates import transform, usd_modules
        from drone_vla.scene import Scene
        from drone_vla.session import run
        from drone_vla.viewer import PilotView
        from flightstack_sim.camera import OnboardCamera
        from flightstack_sim.physx import PhysxPlant

        root = Path(__file__).resolve().parents[3]
        scene = Scene.read(
            root / "configs/vla/nighttime_net.json",
            root / "configs/vla/gate_layouts/nighttime_pvc_practice.yaml",
        )
        plant = PhysxPlant(
            root / "hardware/archer_b2.yaml",
            0.0025,
            np.array(scene.settings["spawn_position_m"]),
            scene.settings["spawn_yaw_rad"],
            build_scene=scene.compose,
            device="cpu",
        )
        cameras = OnboardCamera(root, args.output, "cpu", 10, pilot=True, hfov_deg=90)
        contacts = ContactSensor(
            ContactSensorCfg(
                prim_path="/World/Drone/body", update_period=0, history_length=1
            )
        )
        plant.sim.reset()
        cameras.initialize()
        for step in range(80):
            plant.step(np.zeros(4))
            if step % 4 == 0:
                cameras.render_view(plant.sim.render)
        assert scene.gates is not None
        gate = scene.gates.gates[0]
        plant.fixture_pose[:3] = transform(np.array([[0, 0, 1.65]]), gate.matrix)[0]
        plant.reset_fixture()
        contacts.reset()
        for _ in range(10):
            cameras.render_view(plant.sim.render)
        # Record the test fixture explicitly in the episode's scene metadata.
        scene.settings["spawn_position_m"] = plant.p.tolist()
        scene.settings["test_scope"] = (
            "Elevated rail-contact fixture; no controlled-flight acceptance"
        )
        usd, geometry, _, _ = usd_modules()
        import omni.usd

        context: Any = omni.usd.get_context()
        stage = context.get_stage()
        layout = scene.gates

        def poses() -> dict:
            return {
                item.id: np.asarray(
                    geometry.Xformable(
                        stage.GetPrimAtPath(item.prim_path)
                    ).ComputeLocalToWorldTransform(usd.TimeCode.Default())
                ).tolist()
                for item in layout.gates
            }

        before = poses()
        result = run(
            scene,
            plant,
            cameras,
            contacts,
            args.output,
            launcher.app,
            90,
            source="external",
            reference={},
            viewer=PilotView(False, cameras),
        )
        (args.output / "session.json").write_text(json.dumps(result, indent=2))
        (args.output / "gate_contact_fixture.json").write_text(
            json.dumps(
                {
                    "scope": scene.settings["test_scope"],
                    "fixture": plant.fixture_pose.tolist(),
                    "before": before,
                    "after": poses(),
                },
                indent=2,
            )
        )
        assert not result["error"]
    finally:
        launcher.app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
