"""One world selection for rendered gates, scoring and the ROS controller map."""

from dataclasses import dataclass
from pathlib import Path

import yaml

from flightstack_sim.assets import asset_path
from flightstack_sim.calibration import ARDUCAM_UPTILT_DEG


@dataclass(frozen=True)
class World:
    config: Path
    drone_type: str
    rendering_mode: str
    arducam_uptilt_deg: float
    gate_map: Path
    gate_asset: Path
    light_intensity: float
    ros_domain_id: int
    state_port: int
    command_port: int


def load_world(root: Path, config: Path) -> World:
    """Paths in world YAML are relative to the flightstack root, or absolute."""
    config = (root / config).resolve()
    settings = yaml.safe_load(config.read_text())
    drone_type = settings["drone_type"]
    assert drone_type == "archer_b2_dual_camera_v6", f"Unsupported drone_type: {drone_type}"
    rendering_mode = settings.get("rendering_mode", "performance")
    assert rendering_mode in ("performance", "balanced", "quality")
    uptilt = float(settings.get("arducam_uptilt_deg", ARDUCAM_UPTILT_DEG))
    assert -90 <= uptilt <= 90, "arducam_uptilt_deg must be finite and between -90 and 90"
    gate_map = (root / settings["gate_map"]).resolve()
    gate_asset = (
        (root / settings["gate_asset"]).resolve()
        if settings.get("gate_asset")
        else asset_path("gate/aigp_physical_qualifier_gate_ben.usda")
    )
    assert gate_map.is_file() and gate_asset.is_file(), "World map or gate asset is missing"
    intensity = float(settings.get("light_intensity", 2000.0))
    assert 0 < intensity < float("inf"), "World light_intensity must be positive and finite"
    domain = int(settings.get("ros_domain_id", 87))
    state_port, command_port = (
        int(settings.get(name, default)) for name, default in (("state_port", 9010), ("command_port", 9011))
    )
    assert 1 <= domain <= 232, "Use an isolated, nonzero simulation ROS domain"
    assert 1024 <= state_port <= 65535 and 1024 <= command_port <= 65535 and state_port != command_port
    return World(
        config, drone_type, rendering_mode, uptilt, gate_map, gate_asset, intensity, domain, state_port, command_port
    )
