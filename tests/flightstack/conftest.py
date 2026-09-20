"""Use the actual sibling flightstack's controller and transport in integration tests."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "AIGP_main_flightstack_ck_dev"
for relative in (
    "src/control",
    "src/sim",
    "src/ml",
    "src/interfaces/betaflight/betaflight_control",
    "sitl",
):
    sys.path.insert(0, str(ROOT / relative))
