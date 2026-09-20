# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Compile and compare the real firmware clock functions under changing rates."""

import os
from pathlib import Path

import pytest

from drone_racer.interfaces.check_sitl_clock import run

ORIGINAL = Path(
    os.environ.get("AIGP_SITL_ORIGINAL", "/tmp/cakeflight-betaflight-4.4.3")
)
PATCHED = Path(
    os.environ.get("AIGP_SITL_PATCHED", "/tmp/aigp-overnight-betaflight-443")
)


@pytest.mark.skipif(
    not ORIGINAL.is_dir() or not PATCHED.is_dir(),
    reason="requires original and patched Betaflight checkouts",
)
def test_clock_units_and_rate_changes(tmp_path: Path) -> None:
    result = run(ORIGINAL, PATCHED, tmp_path / "compiled")
    assert result["legacy_microseconds"] // 1000 != result["legacy_milliseconds"]
    assert result["fixed_microseconds"] == 11000
    assert result["fixed_milliseconds"] == 11
