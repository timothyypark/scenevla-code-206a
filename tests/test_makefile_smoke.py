# Copyright (c) 2025, C.K. Wolfe
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Thin pytest wrapper around ``tests/makefile_smoke.py``.

The script is the canonical checker (no pytest plugins required). Use::

    make smoke-makefile
    python3 tests/makefile_smoke.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT = REPO_ROOT / "tests" / "makefile_smoke.py"


def test_makefile_smoke_script():
    proc = subprocess.run(
        [sys.executable, str(_SCRIPT)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
