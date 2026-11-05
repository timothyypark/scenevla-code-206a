"""Use the actual sibling flightstack's controller and transport in integration tests."""

import os
import sys
from pathlib import Path

ROOT = Path(
    os.environ.setdefault(
        "FLIGHTSTACK_ROOT",
        str(Path(__file__).resolve().parents[2] / "external/flightstack"),
    )
)
for relative in (
    "src/control",
    "src/sim",
    "src/ml",
    "src/interfaces/betaflight/betaflight_control",
    "sitl",
):
    sys.path.insert(0, str(ROOT / relative))
