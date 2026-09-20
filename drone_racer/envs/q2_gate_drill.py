# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""The gate drill — one random gate in front of the drone, and one past it.

The 17-gate task (:mod:`drone_racer.envs.q2_16gate`) asks a policy to fly a
203 m course, and the run that stopped on 2026-07-28 spent 5.4 billion steps
learning to chain about two gates of it. This is the primitive underneath that:
every episode is a single gate at a fresh range, bearing, height and yaw, with
a second gate beyond it so the observation's look-ahead half means what it
means in the race. Pass both and the episode ends.

Everything else is deliberately identical to the race task — the same
egocentric 33-dim observation, the same asymmetric critic, the same team1
reward and terminal conditions, the same identified AIGP plant, the same
sensor noise. A policy trained here is doing the race's job on a shorter
horizon, so its weights load straight into the 17-gate task, which is the
point: this is where "thread a 1.5 m opening at speed" is cheap to learn, and
the course is where chaining is.

Usage::

    scripts/train_gate_drill.sh                       # drill, then the course
    python drone_racer/training/rsl_rl/train.py \\
        --task Isaac-Drone-Racer-Q2-Gate-Drill-v1 --headless --num_envs 4096
"""

from drone_racer.randomization import events as randomization
import math

from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCollectionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
import isaaclab.sim as sim_utils

from .. import mdp
from ..tracks.track_generator import build_scene_cfg
from . import q2_16gate as q2
from . import qualifier1_106b as q1
from drone_racer.assets.seven_in_drone import SEVEN_IN_DRONE  # isort:skip

DRILL_TRACK, DRILL_ROBOT_POS, _ = build_scene_cfg("q2_gate_drill.yaml")


@configclass
class DroneRacerSceneDrillCfg(InteractiveSceneCfg):
    """Ground, drone, and the two gates the drill rewrites every reset."""

    ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
    track: RigidObjectCollectionCfg = DRILL_TRACK
    robot: ArticulationCfg = SEVEN_IN_DRONE.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=SEVEN_IN_DRONE.init_state.replace(pos=DRILL_ROBOT_POS),
    )
    collision_sensor: ContactSensorCfg = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", debug_vis=True)
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )


@configclass
class DroneRacerEnvCfg_Q2Drill(q2.DroneRacerEnvCfg_Q2):
    """Two gates, resampled every reset, on an 8-second episode.

    Three things differ from the race task and each is the same argument: on a
    two-gate episode there is no course, so anything that exists to make a
    course learnable is either meaningless or actively harmful here.

    * **No replay buffer.** Its job is to spread starts over a course the
      policy cannot yet reach the end of. Two gates from a lineup spawn are
      already reachable, and banking states from a track that no longer exists
      by the next reset would only replay them into a different geometry.
    * **8-second episodes, not 60.** Two gates take about two seconds to fly.
      The rest of a 60 s episode is a drone doing something else, at full
      simulator cost, with the living penalty as its only remaining signal.
    * **No gate jitter event.** :func:`randomization.sample_gate_drill` already places
      both gates at random; jittering a random placement adds nothing.

    What does NOT differ: reward, terminations, observations, critic, plant,
    sensor noise, action space, control rate. That is what makes a checkpoint
    trained here a valid warm start for ``Isaac-Drone-Racer-Q2-v12``.
    """

    scene: DroneRacerSceneDrillCfg = DroneRacerSceneDrillCfg(num_envs=4096, env_spacing=0.0)

    def __post_init__(self) -> None:
        super().__post_init__()

        # Replace the course-level randomization with the drill's own.
        self.events.randomize_gates = None
        self.events.gate_overrides = None
        self.events.sample_gate_drill = EventTerm(func=randomization.sample_gate_drill, mode="reset")

        target = self.commands.target
        target.replay_buffer_frac = 0.0
        # The lineup spawn is what makes the first gate solvable by accident;
        # keep it, but stand further back than the course task's 1.5 m so the
        # drill also contains an approach rather than only a threading.
        target.gate_lineup_distance = 2.5

        # Spawn level and facing +x. The drill's gates are placed relative to
        # this heading (randomization.sample_gate_drill takes the pad heading to be world
        # +x), and the lineup spawn overrides the pose anyway; what this fixes
        # is the play/eval variant, which does start on the pad.
        self.scene.robot.init_state.rot = (1.0, 0.0, 0.0, 0.0)
        self.episode_length_s = 8.0
        self.viewer.eye = (-12.0, -12.0, 8.0)
        self.viewer.lookat = (10.0, 0.0, 1.0)


@configclass
class DroneRacerEnvCfg_Q2Drill_PLAY(DroneRacerEnvCfg_Q2Drill):
    """Eval: the same drill from the pad, with the training scaffolding off."""

    def __post_init__(self) -> None:
        super().__post_init__()
        q1._disable_dynamics_dr(self)
        self.commands.target.gate_lineup_distance = None
        self.events.reset_base = EventTerm(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={"pose_range": {}, "velocity_range": {}},
        )
        self.scene.num_envs = 64
        # Clean sensors are wrong for an eval of a deployed policy, but this
        # variant answers a narrower question — did the geometry and the reward
        # wire up — so it removes every source of variance it can.
        self.observations.policy.enable_corruption = False
        assert math.isclose(self.episode_length_s, 8.0)
