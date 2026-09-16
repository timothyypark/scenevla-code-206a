# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Q2 course with a relative-gate-pose observation (Swift-style), not image corners.

The image-corner observation vanishes in the last few metres of every gate pass
(the gate leaves the 640x360 frame) and degenerates when the quad clips the
border -- exactly when precision is needed -- which is why an MLP trained on it
collapses under the real detector. The champion approach (Swift, Nature 2023)
instead feeds the policy a *state* estimate: the relative pose of the upcoming
gates, maintained by a Kalman filter that propagates through detection dropouts
using the IMU and a known gate map. Because it is map-derived it never vanishes;
it only grows noisier when unseen and snaps back on a fix.

``mdp.gate_geometry_ego`` already produces exactly this vector (target + next
gate centres and facings in the ego frame, plus a fix-valid flag and age) with a
measured dropout/noise model. This task swaps it in for the two corner terms.

Step 1 (this file's default) uses a PERFECT fix (always available, zero noise)
to establish the ceiling of the representation and provide a warm-start for the
recurrent + noisy variants. Dial ``fix_available`` / ``fix_noise_m`` /
``max_fix_age_s`` (hydra-overridable) toward the measured 0.825 / 0.35 m / 0.75 s
to add realistic perception.
"""

from __future__ import annotations

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import GaussianNoiseCfg as Gnoise

from .. import mdp
from . import q2_16gate as q2
from . import qualifier1_106b as q1
from .q2_live_perception import _apply_incumbent_plant


@configclass
class RelPoseObservationsCfg:
    """Egocentric relative-gate-pose actor obs; the Q2 privileged critic obs."""

    @configclass
    class PolicyCfg(ObsGroup):
        # Order defines the concatenated layout — do not reorder.
        gravity_b = ObsTerm(func=mdp.projected_gravity, noise=Gnoise(std=0.05))
        gyro_b = ObsTerm(func=mdp.root_ang_vel_b, noise=Gnoise(std=0.3))
        vel_b = ObsTerm(func=mdp.root_lin_vel_b, noise=Gnoise(std=0.8))
        # 14-D: target centre(3), next centre(3), target facing(3), next facing(3),
        # fix-valid(1), fix-age(1). Perfect fix by default (Step 1 ceiling).
        gate_ego = ObsTerm(
            func=mdp.gate_geometry_ego,
            params={
                "command_name": "target",
                "fix_available": 1.0,
                "fix_noise_m": 0.0,
                "max_fix_age_s": 100.0,
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """The Q2 privileged critic vector, unchanged."""

        root_pos_g = ObsTerm(func=mdp.root_pos_g)
        pose_in_gate = ObsTerm(func=mdp.root_pose_g, params={"command_name": "target"})
        next_gate_in_gate = ObsTerm(
            func=mdp.next_gate_pose_g, params={"command_name": "target"}
        )
        vel_w = ObsTerm(func=mdp.root_lin_vel_w)
        ang_vel_w = ObsTerm(func=mdp.root_ang_vel_w)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class DroneRacerEnvCfg_Q2RelPose(q2.DroneRacerEnvCfg_Q2):
    """Training config: incumbent plant, perfect relative-pose gate observation."""

    def __post_init__(self) -> None:
        super().__post_init__()
        q1._disable_dynamics_dr(self)
        _apply_incumbent_plant(self)
        self.observations = RelPoseObservationsCfg()


@configclass
class DroneRacerEnvCfg_Q2RelPose_PLAY(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Pad-start evaluation with the relative-pose observation."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_incumbent_plant(self)
        self.observations = RelPoseObservationsCfg()


# --- Augmented variant: keep the flying policy's image corners AND append the
#     persistent relative-pose, so the 22s/incumbent policy can be warm-started
#     (new dims zero-initialised) and learn to lean on relative pose through the
#     blind final approach. This honours "start from the 22s best policy".
from .q2_16gate import DETECTOR  # noqa: E402


@configclass
class RelPoseAugObservationsCfg(RelPoseObservationsCfg):
    """Image-corner obs (33) + appended relative-pose gate_ego (14) = 47-D actor."""

    @configclass
    class PolicyCfg(ObsGroup):
        # Order defines the concatenated layout — gate_ego MUST stay last so a
        # width-expanded checkpoint (scripts/expand_input.py) lines up.
        gravity_b = ObsTerm(func=mdp.projected_gravity, noise=Gnoise(std=0.05))
        gyro_b = ObsTerm(func=mdp.root_ang_vel_b, noise=Gnoise(std=0.3))
        vel_b = ObsTerm(func=mdp.root_lin_vel_b, noise=Gnoise(std=0.8))
        gate_uv = ObsTerm(
            func=mdp.gate_corners_image_annealed,
            params={
                **DETECTOR, "gate_attr": "target_gate_inner_corners_w",
                "dropout_target": 0.4, "dropout_warmup_steps": 90000,
            },
        )
        next_gate_uv = ObsTerm(
            func=mdp.gate_corners_image_annealed,
            params={
                **DETECTOR, "gate_attr": "next_gate_inner_corners_w",
                "dropout_target": 0.4, "dropout_warmup_steps": 90000,
            },
        )
        gate_ego = ObsTerm(
            func=mdp.gate_geometry_ego,
            params={
                "command_name": "target",
                "fix_available": 1.0,
                "fix_noise_m": 0.0,
                "max_fix_age_s": 100.0,
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class DroneRacerEnvCfg_Q2RelPoseAug(q2.DroneRacerEnvCfg_Q2):
    """Warm-startable: image corners + appended relative pose, incumbent plant."""

    def __post_init__(self) -> None:
        super().__post_init__()
        q1._disable_dynamics_dr(self)
        _apply_incumbent_plant(self)
        self.observations = RelPoseAugObservationsCfg()


@configclass
class DroneRacerEnvCfg_Q2RelPoseAug_PLAY(q2.DroneRacerEnvCfg_Q2_PLAY):
    """Pad-start eval for the augmented policy, at the full target corner dropout."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_incumbent_plant(self)
        self.observations = RelPoseAugObservationsCfg()
        # Evaluate at the anneal's endpoint (warmup 0 -> full target immediately).
        self.observations.policy.gate_uv.params["dropout_warmup_steps"] = 0
        self.observations.policy.next_gate_uv.params["dropout_warmup_steps"] = 0


# --- GRU arm: recurrent policy on the relative-pose obs with the MEASURED fix
#     dropout/noise, so the memory has real dropouts to bridge (the swift+gru
#     test). The GRU cannot warm-start from the feed-forward seed, so it trains
#     from scratch; the stall free-exit is removed to fight the hover trap.
@configclass
class DroneRacerEnvCfg_Q2RelPoseGru(DroneRacerEnvCfg_Q2RelPose):
    """Relative-pose obs (truth first) for a GRU; stall free-exit + penalty removed.

    First run: establish from-scratch flight on the easy persistent obs. Add the
    measured fix noise (``gate_ego.params`` fix_available 0.825 / fix_noise 0.35 /
    max_fix_age 0.75, hydra-overridable) once it flies, to test the GRU's memory.
    """

    def __post_init__(self) -> None:
        super().__post_init__()  # inherits truth relpose from RelPoseObservationsCfg
        # Remove the hover escape AND its reward term (term_keys=["stalled"] would
        # otherwise fail to resolve once the termination is gone).
        self.terminations.stalled = None
        self.rewards.stall = None


@configclass
class DroneRacerEnvCfg_Q2RelPoseGru_PLAY(DroneRacerEnvCfg_Q2RelPose_PLAY):
    """Pad-start eval for the GRU (truth relpose)."""

    def __post_init__(self) -> None:
        super().__post_init__()
