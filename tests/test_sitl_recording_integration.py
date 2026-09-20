# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Actual UDP telemetry recording across a2MiB boundary with kernel page policy."""

import mmap
import re
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/validation"))
from run_sitl_stability import RateTelemetry


def test_real_telemetry_records_every_packet_without_huge_pages() -> None:
    count = 20000
    telemetry = RateTelemetry(0, count)
    assert isinstance(telemetry.samples.base, mmap.mmap)
    assert telemetry.samples.flags.c_contiguous
    address = telemetry.samples.ctypes.data
    active = False
    flags: list[str] = []
    for line in Path("/proc/self/smaps").read_text().splitlines():
        if re.match(r"^[0-9a-f]+-[0-9a-f]+ ", line):
            first, last = line.split()[0].split("-")
            active = int(first, 16) <= address < int(last, 16)
        elif active and line.startswith("VmFlags:"):
            flags = line.split()[1:]
            break
    assert "nh" in flags, flags  # actual kernel MADV_NOHUGEPAGE state
    assert telemetry.samples.nbytes > 2**21
    elapsed = np.empty(count)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            for row in range(count):
                values = [float(row), *[float(row + axis) for axis in range(13)]]
                sender.sendto(
                    struct.pack("=14d", *values), telemetry.socket.getsockname()
                )
                started = time.monotonic()
                telemetry.drain()
                elapsed[row] = time.monotonic() - started
                assert telemetry.count == row + 1
        np.testing.assert_array_equal(telemetry.samples[:, 0], np.arange(count))
        np.testing.assert_array_equal(
            telemetry.samples[:, 1:], np.arange(count)[:, None] + np.arange(13)[None]
        )
        maximum = float(np.max(elapsed))
        assert maximum < 0.050
        print(f"TELEMETRY_PACKETS={count} MAX_DRAIN_S={maximum:.9f} VM_FLAGS={flags}")
    finally:
        telemetry.socket.close()
