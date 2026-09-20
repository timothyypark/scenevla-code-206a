"""Locate the Isaac racer's versioned drone and gate assets."""

from pathlib import Path


def asset_path(relative: str) -> Path:
    root = Path(__file__).resolve().parents[1]
    asset = (
        root / "maps/assets" / relative
        if relative.startswith("gate/")
        else root / "hardware/drones/archer_b2" / relative
    )
    assert asset.is_file(), f"Missing Isaac racer asset: {asset}"
    return asset
