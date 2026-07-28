# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Watch a headless Isaac run in the browser, and move its gates while it flies.

Run the sim with no renderer at all and draw the scene client-side from a pose
bus. The trade this makes is worth being explicit about: ``view_track.py``
renders with RTX and gives you photographic gates at ~7 fps for ONE
environment, while this gives you untextured-but-true geometry for four
thousand at video rate, over SSH, with the GPU still spending all its time on
physics. For watching a swarm learn, the second is the useful one.

The gate editor closes the loop the other way. Drag a gate's transform control
and it is written to a JSON override file; the training run applies the file at
its next reset (``mdp.events.apply_gate_overrides``), and the moved gates come
back over the pose bus. So "move a gate and retry" is a real experiment against
the live run, not a preview — which is the honest way to ask whether a policy
has learned the course or memorized our reconstruction of it.

    vendor/env_viser/bin/python -m drone_racer.viz.app \\
        --bus /dev/shm/aigp_q2.bus --track drone_racer/tracks/q2_17gate_msam.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import viser
import yaml

from .assets import load_drone, load_gate
from .bus import PoseBusReader

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=np.float32)


def load_track(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Nominal gate positions and orientations from a track YAML."""
    spec = yaml.safe_load(Path(path).read_text())
    gates = [spec["gates"][key] for key in sorted(spec["gates"], key=int)]
    positions = np.array([g["pos"] for g in gates], dtype=np.float32)
    quats = np.stack([_yaw_quat(float(g["yaw"])) for g in gates])
    return positions, quats


class Viewer:
    def __init__(self, args: argparse.Namespace) -> None:
        self.server = viser.ViserServer(port=args.port)
        self.overrides_path = Path(args.overrides)
        self.gate_meshes = load_gate()
        self.drone_meshes = load_drone()

        positions, quats = load_track(Path(args.track))
        self.num_gates = len(positions)
        self.nominal_pos, self.nominal_quat = positions, quats

        self.reader = PoseBusReader(args.bus) if Path(args.bus).exists() else None
        self.max_drones = args.max_drones

        self._build_scene()
        self._build_gui(args)

    # -- scene ------------------------------------------------------------
    def _build_scene(self) -> None:
        self.server.scene.add_grid("/ground", width=260.0, height=260.0,
                                   cell_size=5.0, position=(0.0, 0.0, 0.0))
        self.gate_frames = []
        for i in range(self.num_gates):
            frame = self.server.scene.add_frame(
                f"/gate_{i}", show_axes=False,
                position=tuple(self.nominal_pos[i]), wxyz=tuple(self.nominal_quat[i]),
            )
            for j, mesh in enumerate(self.gate_meshes):
                self.server.scene.add_mesh_simple(
                    f"/gate_{i}/part_{j}", vertices=mesh.vertices, faces=mesh.faces,
                    color=mesh.color, flat_shading=False,
                )
            # Race order, readable from a still frame: gate i wears label i.
            self.server.scene.add_label(f"/gate_{i}/label", text=str(i),
                                        position=(0.0, 0.0, 3.1))
            self.gate_frames.append(frame)

        num = self.max_drones if self.reader is None else min(self.max_drones,
                                                              self.reader.num_envs)
        self.drone_frames = []
        for i in range(num):
            frame = self.server.scene.add_frame(f"/drone_{i}", show_axes=False,
                                                position=(0.0, 0.0, -50.0))
            for j, mesh in enumerate(self.drone_meshes):
                self.server.scene.add_mesh_simple(
                    f"/drone_{i}/part_{j}", vertices=mesh.vertices, faces=mesh.faces,
                    color=mesh.color, flat_shading=True,
                )
            self.drone_frames.append(frame)

    # -- gui --------------------------------------------------------------
    def _build_gui(self, args: argparse.Namespace) -> None:
        server = self.server
        with server.gui.add_folder("Run"):
            self.status = server.gui.add_text("status", initial_value="waiting for bus")
            self.shown = server.gui.add_slider("drones shown", min=1,
                                               max=len(self.drone_frames),
                                               step=1, initial_value=len(self.drone_frames))

        with server.gui.add_folder("Gate editor"):
            server.gui.add_markdown(
                "Pick a gate, drag its control, then **Apply to sim**. The "
                "training run picks the override up at its next reset."
            )
            self.gate_pick = server.gui.add_dropdown(
                "gate", options=[str(i) for i in range(self.num_gates)], initial_value="0"
            )
            apply_button = server.gui.add_button("Apply to sim")
            clear_button = server.gui.add_button("Clear overrides")
            self.edit_status = server.gui.add_text("overrides", initial_value="none")

            self.control = server.scene.add_transform_controls(
                "/gate_edit", scale=3.0,
                position=tuple(self.nominal_pos[0]), wxyz=tuple(self.nominal_quat[0]),
            )

            @self.gate_pick.on_update
            def _(_) -> None:
                idx = int(self.gate_pick.value)
                self.control.position = tuple(self.nominal_pos[idx])
                self.control.wxyz = tuple(self.nominal_quat[idx])

            @apply_button.on_click
            def _(_) -> None:
                idx = int(self.gate_pick.value)
                overrides = self._read_overrides()
                overrides[str(idx)] = {
                    "pos": [float(v) for v in self.control.position],
                    "quat": [float(v) for v in self.control.wxyz],
                }
                self.overrides_path.write_text(json.dumps(overrides, indent=2))
                self.edit_status.value = f"{len(overrides)} gate(s) -> {self.overrides_path.name}"

            @clear_button.on_click
            def _(_) -> None:
                self.overrides_path.write_text("{}")
                self.edit_status.value = "cleared"

    def _read_overrides(self) -> dict:
        if not self.overrides_path.exists():
            return {}
        return json.loads(self.overrides_path.read_text() or "{}")

    # -- loop -------------------------------------------------------------
    def run(self) -> None:
        print(f"[viser] http://localhost:{self.server.get_port()}", flush=True)
        last_seq = -1
        while True:
            if self.reader is None:
                self.status.value = "no bus — showing the nominal track"
                time.sleep(1.0)
                continue
            frame = self.reader.read()
            if frame is None or frame["seq"] == last_seq:
                time.sleep(0.01)
                continue
            last_seq = frame["seq"]

            # Gates come from the SIM, not the YAML: randomization redraws them
            # every reset, so this is the only view that shows what is flown.
            for i, gate in enumerate(self.gate_frames):
                gate.position = tuple(frame["gate_pos"][i])
                gate.wxyz = tuple(frame["gate_quat"][i])

            shown = int(self.shown.value)
            for i, drone in enumerate(self.drone_frames):
                if i < shown:
                    drone.position = tuple(frame["drone_pos"][i])
                    drone.wxyz = tuple(frame["drone_quat"][i])
                else:
                    drone.position = (0.0, 0.0, -50.0)
            self.status.value = (
                f"step {frame['step']}  |  mean reward {float(np.mean(frame['reward'])):+.2f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bus", default="/dev/shm/aigp_q2.bus")
    parser.add_argument("--track", default=str(REPO_ROOT / "drone_racer/tracks/q2_17gate_msam.yaml"))
    parser.add_argument("--overrides", default=str(REPO_ROOT / "outputs/gate_overrides.json"))
    parser.add_argument("--port", type=int, default=7007)
    parser.add_argument("--max-drones", type=int, default=64,
                        help="Drawing every one of 4096 drones costs more than it shows.")
    Viewer(parser.parse_args()).run()


if __name__ == "__main__":
    main()
