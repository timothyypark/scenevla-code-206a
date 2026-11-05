"""Use the pinned, local simulation flightstack without a ROS installation."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for relative in (
    "src/control",
    "src/sim",
    "src/interfaces/betaflight/betaflight_control",
    "sitl",
):
    sys.path.insert(0, str(ROOT / "external/flightstack" / relative))
