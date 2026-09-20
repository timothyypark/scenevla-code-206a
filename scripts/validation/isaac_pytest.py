# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Launch the real Isaac runtime before collecting simulator integration tests."""

import faulthandler
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
launcher = AppLauncher(headless=True, device="cuda:0")
# Kit intercepts buffered stdout and exits inside close(). Preserve both the
# complete PyTest report and its process status across that shutdown boundary.
sys.stdout = sys.__stdout__
sys.stderr = sys.__stderr__
os.environ["AIGP_ISAAC_TESTS"] = "1"
result = 2
try:
    import pytest

    faulthandler.dump_traceback_later(60, repeat=True)
    result = pytest.main(sys.argv[1:])
    print(f"ISAAC_PYTEST_EXIT_CODE={int(result)}", flush=True)
finally:
    import omni.kit.app

    faulthandler.cancel_dump_traceback_later()
    sys.stdout.flush()
    sys.stderr.flush()
    omni.kit.app.get_app().post_quit(int(result))
    launcher.app.close()
raise SystemExit(result)
