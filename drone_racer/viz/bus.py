# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Shared-memory pose bus between a headless Isaac run and a viser viewer.

The point of the split is that RTX rendering costs more than the physics it
illustrates. ``drone_racer/viz/view_track.py`` renders server-side and manages ~7 fps
on an A6000 for ONE environment; a training run at 4096 environments with
``env_spacing=0`` would have to draw seventeen thousand overlapping gates to
show you anything. So the sim renders nothing at all and publishes numbers,
and the browser draws the scene client-side from those numbers.

The transport is a memory-mapped file with a seqlock: the writer bumps a
counter to odd, writes, and bumps it to even. A reader that sees an odd
counter, or a different counter before and after its copy, retries. No locks,
no blocking, one writer and any number of readers, and a reader that dies
costs the writer nothing — which matters when the writer is a training run you
do not want to stall behind a browser tab.

Poses are published in the ENVIRONMENT-LOCAL frame (world minus env origin),
so all environments overlay on one course, which is how they are laid out in
the sim anyway (``env_spacing=0.0``).

Gate poses ride along with the drones. They are not constant: gate
randomization redraws them every reset, and the gate editor can move them
mid-run, so a viewer that assumed the track YAML would be showing you a course
the sim stopped flying some time ago.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_MAGIC = 0x41494750  # "AIGP"
_VERSION = 1
_HEADER_SLOTS = 8  # magic, version, seq, num_envs, num_gates, step, spare, spare


def _layout(num_envs: int, num_gates: int) -> dict[str, tuple[int, tuple[int, ...]]]:
    """Byte offset and shape of each float32 block, after the int64 header."""
    base = _HEADER_SLOTS * 8
    blocks: dict[str, tuple[int, tuple[int, ...]]] = {}
    for name, shape in (
        ("drone_pos", (num_envs, 3)),
        ("drone_quat", (num_envs, 4)),
        ("gate_pos", (num_gates, 3)),
        ("gate_quat", (num_gates, 4)),
        ("reward", (num_envs,)),
    ):
        blocks[name] = (base, shape)
        base += int(np.prod(shape)) * 4
    return blocks


def _nbytes(num_envs: int, num_gates: int) -> int:
    offset, shape = _layout(num_envs, num_gates)["reward"]
    return offset + int(np.prod(shape)) * 4


class PoseBusWriter:
    """The sim side. One per training run."""

    def __init__(self, path: str | Path, num_envs: int, num_gates: int) -> None:
        self.path = Path(path)
        self.num_envs = num_envs
        self.num_gates = num_gates
        self.path.parent.mkdir(parents=True, exist_ok=True)
        size = _nbytes(num_envs, num_gates)
        with open(self.path, "wb") as handle:
            handle.write(b"\0" * size)
        self._mm = np.memmap(self.path, dtype=np.uint8, mode="r+", shape=(size,))
        self._header = np.frombuffer(self._mm, dtype=np.int64, count=_HEADER_SLOTS)
        self._blocks = {
            name: np.frombuffer(self._mm, dtype=np.float32, offset=off,
                                count=int(np.prod(shape))).reshape(shape)
            for name, (off, shape) in _layout(num_envs, num_gates).items()
        }
        self._header[0] = _MAGIC
        self._header[1] = _VERSION
        self._header[3] = num_envs
        self._header[4] = num_gates

    def publish(
        self,
        drone_pos: np.ndarray,
        drone_quat: np.ndarray,
        gate_pos: np.ndarray,
        gate_quat: np.ndarray,
        reward: np.ndarray,
        step: int,
    ) -> None:
        """Write one frame. Odd seq while writing, even when consistent."""
        self._header[2] += 1  # -> odd: readers back off
        for name, value in (
            ("drone_pos", drone_pos), ("drone_quat", drone_quat),
            ("gate_pos", gate_pos), ("gate_quat", gate_quat), ("reward", reward),
        ):
            self._blocks[name][:] = value
        self._header[5] = step
        self._header[2] += 1  # -> even: frame is whole


class PoseBusReader:
    """The viewer side. Any number, none of which the writer waits for."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        header = np.fromfile(self.path, dtype=np.int64, count=_HEADER_SLOTS)
        assert header[0] == _MAGIC, f"{self.path} is not a pose bus"
        assert header[1] == _VERSION, f"pose bus version {header[1]}, expected {_VERSION}"
        self.num_envs, self.num_gates = int(header[3]), int(header[4])
        size = _nbytes(self.num_envs, self.num_gates)
        self._mm = np.memmap(self.path, dtype=np.uint8, mode="r", shape=(size,))
        self._header = np.frombuffer(self._mm, dtype=np.int64, count=_HEADER_SLOTS)
        self._blocks = {
            name: np.frombuffer(self._mm, dtype=np.float32, offset=off,
                                count=int(np.prod(shape))).reshape(shape)
            for name, (off, shape) in _layout(self.num_envs, self.num_gates).items()
        }

    def read(self) -> dict[str, np.ndarray | int] | None:
        """A consistent frame, or None if the writer was mid-write.

        Returning None rather than retrying in a loop is deliberate: the caller
        is a render loop that would rather draw the previous frame again than
        block on a training step.
        """
        before = int(self._header[2])
        if before % 2:
            return None
        frame = {name: np.array(block) for name, block in self._blocks.items()}
        step = int(self._header[5])
        if int(self._header[2]) != before:
            return None
        frame["step"] = step
        frame["seq"] = before
        return frame
