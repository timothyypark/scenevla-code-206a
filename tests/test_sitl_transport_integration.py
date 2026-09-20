# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Real loopback UDP, kernel receive timestamps, motor decoding and expiry."""

import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/validation"))
from run_sitl_stability import MotorTransport


def test_kernel_receive_age_survives_queued_packet() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        sender.bind(("127.0.0.1", 0))
        link = MotorTransport(0, (sender.getsockname()[1], 0))
        try:
            sent_at = time.monotonic()
            sender.sendto(struct.pack("<4f", 0.2, 0.3, 0.4, 0.5), link.rx.getsockname())
            time.sleep(0.020)
            motors = link.exchange(b"test FDM payload")
            # SITL wire order is FR, RL, FL, RR (target.c), distinct from
            # hardware/blackbox RR, FR, RL, FL. The plant uses FL, FR, RR, RL.
            np.testing.assert_allclose(motors, [0.4, 0.2, 0.5, 0.3])
            assert sent_at - 0.001 <= link.received_at <= sent_at + 0.005
            assert link.maximum_age_s >= 0.015
            time.sleep(0.035)
            with pytest.raises(AssertionError, match="motor output expired"):
                link.exchange(b"test FDM payload")
        finally:
            link.close()


def test_physics_pause_fails_even_if_new_motor_packet_is_queued() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        sender.bind(("127.0.0.1", 0))
        link = MotorTransport(0, (sender.getsockname()[1], 0))
        try:
            time.sleep(0.060)
            sender.sendto(struct.pack("<4f", *([0.3] * 4)), link.rx.getsockname())
            with pytest.raises(AssertionError, match="physics exchange stalled"):
                link.exchange(b"test FDM payload")
        finally:
            link.close()


@pytest.mark.parametrize("reply_time", [12.5, 12.499875])
def test_lockstep_requires_matching_sample(reply_time: float) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        sender.bind(("127.0.0.1", 0))
        link = MotorTransport(0, (sender.getsockname()[1], 0), lockstep=True)
        try:
            sender.sendto(
                struct.pack("=d4f", reply_time, 0.2, 0.3, 0.4, 0.5),
                link.rx.getsockname(),
            )
            if reply_time == 12.5:
                np.testing.assert_allclose(
                    link.exchange(struct.pack("=d", 12.5)), [0.4, 0.2, 0.5, 0.3]
                )
            else:
                with pytest.raises(AssertionError, match="wrong lockstep sample"):
                    link.exchange(struct.pack("=d", 12.5))
        finally:
            link.close()


def test_lockstep_missing_acknowledgement_fails() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        sender.bind(("127.0.0.1", 0))
        link = MotorTransport(0, (sender.getsockname()[1], 0), lockstep=True)
        try:
            with pytest.raises(
                AssertionError, match="lockstep acknowledgement timed out"
            ):
                link.exchange(struct.pack("=d", 1.0))
            assert link.timeouts == 1
            assert link.maximum_roundtrip_s >= 0.050
        finally:
            link.close()
