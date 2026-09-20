# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Launch the real Isaac runtime before collecting simulator integration tests."""

import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
launcher = AppLauncher(headless=True, device="cuda:0")
os.environ["AIGP_ISAAC_TESTS"] = "1"
try:
    import pytest

    result = pytest.main(sys.argv[1:])
finally:
    launcher.app.close()
raise SystemExit(result)
