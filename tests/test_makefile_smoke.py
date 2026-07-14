# Copyright (c) 2025, C.K. Wolfe
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Thin pytest wrapper around ``scripts/makefile_smoke.py``.

The script is the canonical checker (no pytest plugins required). Use::

    make smoke-makefile
    python3 scripts/makefile_smoke.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT = REPO_ROOT / "scripts" / "makefile_smoke.py"


@pytest.mark.skipif(not _SCRIPT.is_file(), reason="scripts/makefile_smoke.py missing")
def test_makefile_smoke_script():
    proc = subprocess.run(
        [sys.executable, str(_SCRIPT)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
