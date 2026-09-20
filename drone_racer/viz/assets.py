# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""The real gate and drone geometry, loaded without an Isaac runtime.

The viewer is only worth having if what it draws is the article the sim flies.
Boxes standing in for gates would hide exactly the thing you open a viewer to
see — whether the drone is threading the opening or clipping the frame — so
both assets are read from the same files the simulator loads.

Neither needs USD tooling. The gate ``.usda`` files in this repo are ASCII and
describe the gate as four ``Cube`` bars plus two textured quads, which is
little enough structure to read directly; that avoids a ``usd-core`` install
that would sit next to Isaac's own USD and eventually disagree with it. The
drone is a URDF referencing COLLADA meshes, which trimesh loads natively.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ASSET_ROOT = Path(__file__).resolve().parents[2] / "hardware"

# Unit cube corners for USD's `size = 2` convention (half-extent 1 before scale).
_CUBE_VERTS = np.array(
    [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float32
)
_CUBE_FACES = np.array(
    [(0, 1, 3), (0, 3, 2), (4, 7, 5), (4, 6, 7), (0, 4, 5), (0, 5, 1),
     (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)],
    dtype=np.uint32,
)


@dataclass(frozen=True)
class Mesh:
    """A triangle mesh in its asset's local frame."""

    vertices: np.ndarray  # (V, 3) float32
    faces: np.ndarray     # (F, 3) uint32
    color: tuple[int, int, int]


def _floats(text: str) -> list[float]:
    return [float(t) for t in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", text)]


def load_gate(usda_path: Path | str = ASSET_ROOT.parent / "maps" / "assets" / "gate" / "aigp_gate.usda") -> list[Mesh]:
    """Read a race gate's geometry out of its USDA source.

    Handles the two prim types these gate assets use: ``Cube`` (USD's
    ``size = 2`` unit cube, positioned by ``xformOp:translate`` and sized by
    ``xformOp:scale``, which is how the four collision bars are written) and
    ``Mesh`` (explicit ``points`` and ``faceVertexIndices``, which is how the
    two skin quads carrying the mined AI-GP texture are written).

    Returns:
        One :class:`Mesh` per prim, in the gate's local frame — origin at the
        frame bottom, +x through the opening, matching what the task's
        ``gate_center_z_offset`` is measured against.
    """
    text = Path(usda_path).read_text()
    meshes: list[Mesh] = []

    for block in re.split(r"\n    def ", text)[1:]:
        kind = block.split('"')[0].strip()
        if kind == "Cube":
            translate = _floats(re.search(r"xformOp:translate = \(([^)]*)\)", block).group(1))
            scale = _floats(re.search(r"xformOp:scale = \(([^)]*)\)", block).group(1))
            verts = _CUBE_VERTS * np.array(scale, dtype=np.float32) + np.array(
                translate, dtype=np.float32
            )
            meshes.append(Mesh(verts, _CUBE_FACES, (218, 165, 32)))
        elif kind == "Mesh":
            points = np.array(_floats(re.search(r"points = \[([^\]]*)\]", block).group(1)),
                              dtype=np.float32).reshape(-1, 3)
            idx = [int(v) for v in _floats(re.search(r"faceVertexIndices = \[([^\]]*)\]",
                                                     block).group(1))]
            # The skin prims are quads; split each into two triangles.
            faces = np.array([[idx[0], idx[1], idx[2]], [idx[0], idx[2], idx[3]]],
                             dtype=np.uint32)
            meshes.append(Mesh(points, faces, (200, 30, 40)))
    assert meshes, f"no gate geometry found in {usda_path}"
    return meshes


def load_drone(
    urdf_path: Path | str = ASSET_ROOT / "drones" / "seven_in" / "urdf" / "7_in_drone.urdf",
    scale: float = 1.45,
    max_faces: int = 600,
) -> list[Mesh]:
    """Assemble the seven-inch airframe from its URDF and COLLADA meshes.

    The URDF places four propellers at the rotor offsets the dynamics actually
    use, so the drawing has the right span — which is the property that lets
    you judge, by eye, whether a pass cleared the frame. ``scale`` is the
    five-inch-to-seven-inch factor the drone family applies (see
    ``hardware/drone_physics.py``); the meshes on disk are the five-inch body.

    Falls back to the bare body mesh if a propeller mesh will not load, since a
    drone without visible props is still a usable picture and a viewer that
    refuses to start is not.
    """
    import trimesh

    root = ET.parse(urdf_path).getroot()
    mesh_dir = Path(urdf_path).parent.parent / "meshes"
    meshes: list[Mesh] = []

    def _load(name: str, offset: np.ndarray, color: tuple[int, int, int]) -> None:
        loaded = trimesh.load(mesh_dir / name, force="mesh")
        # base_link.dae is a 1.04-million-face CAD assembly — every standoff and
        # screw as its own shell. Quadric decimation cannot collapse across
        # disconnected components, so it bottoms out near 88k faces, and 64 of
        # those is four million triangles in a browser tab. The convex hull
        # keeps the silhouette and the span, which is everything that is legible
        # at the size a drone occupies on screen; the propellers, which are what
        # make it read AS a quadrotor, keep their real outline.
        if len(loaded.faces) > max_faces:
            simplified = loaded.simplify_quadric_decimation(face_count=max_faces)
            loaded = simplified if len(simplified.faces) <= max_faces else loaded.convex_hull
        verts = np.asarray(loaded.vertices, dtype=np.float32) * scale + offset * scale
        meshes.append(Mesh(verts, np.asarray(loaded.faces, dtype=np.uint32), color))

    _load("base_link.dae", np.zeros(3, dtype=np.float32), (40, 44, 52))
    for joint in root.findall("joint"):
        origin = joint.find("origin")
        if origin is None or "prop" not in (joint.find("child").get("link") or ""):
            continue
        offset = np.array(_floats(origin.get("xyz")), dtype=np.float32)
        try:
            _load("prop.dae", offset, (150, 160, 175))
        except Exception:  # noqa: BLE001 - a propless drone still reads correctly
            break
    return meshes
