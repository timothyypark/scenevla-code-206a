"""Local numerical flight using real Betaflight SITL motor outputs."""

import argparse

from control.geometric import TrackReference

from flightstack_sim.flight import configuration
from flightstack_sim.numeric import NumericPlant
from flightstack_sim.runner import arguments, run
from flightstack_sim.world import load_world


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    args = parser.parse_args()
    hardware = args.root / "calibrations/aigp_drone691460/dynamics/archer_b2_hw.yaml"
    _, _, _, track_cfg = configuration(args.root, hardware)
    track = TrackReference(load_world(args.root, args.world_config).gate_map, track_cfg)
    plant = NumericPlant(hardware, track.start, track.start_yaw, args.dt)
    return run(args, plant, "numeric_betaflight")


if __name__ == "__main__":
    raise SystemExit(main())
