# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Competition-calibrated continuation of the Q2-v12 policy lineage."""

import json
import math
from pathlib import Path

from isaaclab.utils import configclass

from . import q2_16gate as q2


TRACKS = Path(__file__).resolve().parents[1] / "tracks"
FULL_TRACK_RAIL = str(TRACKS / "q2_aigp_tape_rail.json")
COMPETITION_RESET_RAIL = str(TRACKS / "q2_competition_reset_rail.json")
with (TRACKS / "q2_competition_calibration.json").open() as stream:
    PERCEPTION_MODEL = json.load(stream)["perception_model"]

# CTBR lag coefficients are specified at the reference 2 ms physics period.
COMPETITION_ROTOR_ALPHA = 1.0 - math.exp(-0.002 / 0.010)


def _apply_competition_plant(cfg, *, is_play: bool) -> None:
    """Apply only plant changes qualified on the held-out competition run."""
    action = cfg.actions.control_action
    action.action_latency_steps = (1, 1, 2, 2)
    action.drag_coef = 0.03116865773937913
    action.airspeed_thrust_wmax = 0.0
    action.dr_airspeed_thrust_tw = None
    if is_play:
        # Q2 play disables DR. Restore the measured nominal actuator response
        # without re-enabling any randomization event.
        action.dr_tau_up = (COMPETITION_ROTOR_ALPHA, COMPETITION_ROTOR_ALPHA)
        action.dr_tau_down = (COMPETITION_ROTOR_ALPHA, COMPETITION_ROTOR_ALPHA)


def _apply_competition_observation(cfg) -> None:
    """Match the deployed detector-hold/map-fallback observation contract."""
    current = cfg.observations.policy.gate_uv.params
    current.update(
        {
            "association_probability": PERCEPTION_MODEL[
                "association_probability"
            ],
            "association_edge_bins_px": PERCEPTION_MODEL[
                "edge_bin_upper_px"
            ],
            "detector_rate_hz": 30.0,
            "detection_hold_s": 0.1,
            # Whole-detection failure is already represented by association.
            "detection_dropout": 0.0,
            "ego_noise_key": "q2_fused_track_pose",
        }
    )
    following = cfg.observations.policy.next_gate_uv.params
    following.update(
        {
            # Deployment obtains the following gate solely from the known map
            # projected through the fused ego pose.
            "bearing_mrad": (0.0, 0.0),
            "range_frac": (0.0, 0.0),
            "corner_jitter_px": 0.0,
            "corner_dropout": 0.0,
            "detection_dropout": 0.0,
            "corner_swap": 0.0,
            "ego_noise_key": "q2_fused_track_pose",
        }
    )


@configclass
class DroneRacerEnvCfg_Q2Competition(q2.DroneRacerEnvCfg_Q2):
    """Q2-v12 continuation with coherent target-domain reset states."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_competition_plant(self, is_play=False)
        _apply_competition_observation(self)

        target = self.commands.target
        target.gate_lineup_distance = None
        target.rail_json = FULL_TRACK_RAIL
        target.competition_rail_json = COMPETITION_RESET_RAIL
        target.competition_rail_frac = 0.5
        target.competition_focus_passage_gate = 1
        target.competition_focus_after_s = 0.0
        target.competition_focus_weight = 4.0
        target.rail_uniform_gate_sampling = True
        target.rail_start_pad_frac = 0.25
        target.replay_buffer_frac = 0.0

        # Both rails are expressed against the fixed official course.
        self.events.randomize_gates = None


@configclass
class DroneRacerEnvCfg_Q2Competition_PLAY(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Pad-start Q2-v12 evaluation under calibrated target-domain sensing."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_competition_plant(self, is_play=True)
        _apply_competition_observation(self)
