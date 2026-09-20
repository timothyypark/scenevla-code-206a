# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Exercise the recorder/decoder/auditor boundary and corrupt-input quarantine."""

import struct
from pathlib import Path

import numpy as np
from mcap.writer import CompressionType
from mcap_ros2.writer import Writer

from scripts.validation.audit_recordings import audit
from scripts.validation.audit_sensor_timing import latest_age

SCHEMA = """std_msgs/Header header
float64[] rpm
bool armed
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
"""


def test_mcap_roundtrip_and_quarantine(tmp_path: Path) -> None:
    source = tmp_path / "valid" / "recording.mcap"
    source.parent.mkdir()
    writer = Writer(str(source), compression=CompressionType.NONE, enable_crcs=True)
    schema = writer.register_msgdef("test_msgs/msg/MotorTelemetry", SCHEMA)
    for index in range(3):
        writer.write_message(
            "/motor/telemetry",
            schema,
            {
                "header": {
                    "stamp": {"sec": 100, "nanosec": index * 20_000_000},
                    "frame_id": "body",
                },
                "rpm": [1234.5 + index, 1300.0, 1400.0, 1500.0],
                "armed": True,
            },
            log_time=100_005_000_000 + index * 20_000_000,
            publish_time=100_002_000_000 + index * 20_000_000,
            sequence=index,
        )
    writer.finish()
    original = source.read_bytes()
    report = audit(source, tmp_path / "output")
    assert report["complete"] and not report["quarantined"]
    assert report["checksummed_chunks"] > 0
    assert report["decode_errors"] == {}
    topic = report["topics"]["/motor/telemetry"]
    assert topic["frame_ids"] == ["body"]
    assert topic["columns"] == ["armed", "rpm[0]", "rpm[1]", "rpm[2]", "rpm[3]"]
    assert topic["record_age_ms"]["p50"] == 5.0
    assert topic["header_interval_ms"]["p50"] == 20.0
    with np.load(tmp_path / "output/valid.npz") as arrays:
        values = arrays[topic["array_key"] + "_values"]
        np.testing.assert_allclose(values[:, 1], [1234.5, 1235.5, 1236.5])
        assert arrays[topic["array_key"] + "_timestamps_ns"].dtype == np.int64
        clock = arrays[topic["array_key"] + "_timestamps_ns"]
        age, indices = latest_age(
            np.array([100.004, 100.005, 100.023, 100.025]),
            clock[:, 0] / 1e9,
            clock[:, 2] / 1e9,
        )
        assert np.isnan(age[0])
        np.testing.assert_array_equal(indices, [-1, 0, 0, 1])
        np.testing.assert_allclose(age[1:], [0.005, 0.023, 0.005], atol=1e-12)

    damaged = tmp_path / "corrupt" / "recording.mcap"
    damaged.parent.mkdir()
    offset = original.index(struct.pack("<d", 1234.5))
    broken = bytearray(original)
    broken[offset] ^= 1
    damaged.write_bytes(broken)
    rejected = audit(damaged, tmp_path / "output")
    assert rejected["quarantined"] and not rejected["complete"]
    assert any("CRCValidationError" in error for error in rejected["errors"])
    assert not rejected["topics"], (
        "a failing chunk must not leak into the sample arrays"
    )

    truncated = tmp_path / "truncated" / "recording.mcap"
    truncated.parent.mkdir()
    truncated.write_bytes(original[:-64])
    prefix = audit(truncated, tmp_path / "output")
    assert prefix["quarantined"] and not prefix["complete"]
    assert not prefix["footer_seen"]
    assert source.read_bytes() == original
