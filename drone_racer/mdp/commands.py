# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""MDP command generators for gate-targeting drone racing.

Provides command terms that track gate progression and detect gate passage
events during autonomous drone racing episodes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import cv2
import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import Articulation, RigidObjectCollection
from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.sensors import TiledCamera
from isaaclab.utils import configclass

from drone_racer.tracks.crossing import opening_crossing
from .events import reset_after_prev_gate

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class GateTargetingCommand(CommandTerm):
    """Command generator that tracks gate progression along a racing track.

    Maintains a per-environment gate index and detects gate passage (or miss)
    by projecting the drone position onto the gate normal between consecutive
    steps. The command tensor is the world-frame pose of the next target gate.
    """

    cfg: GateTargetingCommandCfg
    """Configuration for the command generator."""

    def __init__(self, cfg: GateTargetingCommandCfg, env: ManagerBasedEnv):
        """Initialize the gate-targeting command generator.

        Args:
            cfg: Configuration specifying assets, gate geometry, and start mode.
            env: The simulation environment.
        """
        super().__init__(cfg, env)

        self.cfg = cfg

        if self.cfg.record_fpv:
            self.video_id = 0
            self.fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.sensor_cfg: SceneEntityCfg = SceneEntityCfg("tiled_camera")
            self.sensor: TiledCamera = self._env.scene.sensors[self.sensor_cfg.name]

        self.robot: Articulation = env.scene[cfg.asset_name]
        self.track: RigidObjectCollection = env.scene[cfg.track_name]
        self.gate_size = cfg.gate_size
        self.num_gates = cfg.course_stations or self.track.num_objects
        assert 1 <= self.num_gates <= self.track.num_objects
        assert all(
            0 <= station < self.num_gates
            and self.num_gates <= alternative < self.track.num_objects
            for station, alternative in cfg.gate_alternatives
        )
        assert not cfg.finish_line or (cfg.loop_track and cfg.laps_to_complete > 0)
        assert len(cfg.finish_line) in (0, 4) and cfg.laps_to_complete >= 0

        self.env_ids = torch.arange(self.num_envs, device=self.device)
        self.prev_robot_pos_w = self.robot.data.root_pos_w
        self._gate_missed = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._gate_passed = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.next_gate_idx = torch.zeros(
            self.num_envs, dtype=torch.int32, device=self.device
        )
        self.next_gate_w = torch.zeros(self.num_envs, 7, device=self.device)
        self._next_next_gate_w = torch.zeros(self.num_envs, 7, device=self.device)
        self._gates_passed_count = torch.zeros(
            self.num_envs, dtype=torch.int32, device=self.device
        )
        self._track_completed = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

        # Isaac Lab emits these as ``Metrics/target/<name>`` at episode reset.
        # Count events directly so reward weights and horizons cannot distort
        # the meaning of a gate passage.
        self.metrics["gates_passed"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["track_completed"] = torch.zeros(self.num_envs, device=self.device)
        for gate_number in range(1, self.num_gates + 1):
            self.metrics[f"gate_{gate_number:02d}_passed"] = torch.zeros(
                self.num_envs, device=self.device
            )

        iw = cfg.gate_inner_half_width
        ih = cfg.gate_inner_half_height
        ow = cfg.gate_outer_half_width
        oh = cfg.gate_outer_half_height
        self._gate_corner_offsets_local = torch.tensor(
            [
                # inner corners (in gate-local frame, X=0 plane)
                [0.0, -iw, +ih],  # inner top-left (viewed from approach)
                [0.0, +iw, +ih],  # inner top-right
                [0.0, +iw, -ih],  # inner bottom-right
                [0.0, -iw, -ih],  # inner bottom-left
                # outer corners
                [0.0, -ow, +oh],  # outer top-left
                [0.0, +ow, +oh],  # outer top-right
                [0.0, +ow, -oh],  # outer bottom-right
                [0.0, -ow, -oh],  # outer bottom-left
            ],
            device=self.device,
            dtype=torch.float32,
        )  # (8, 3)

        self._target_gate_keypoints_w = torch.zeros(
            self.num_envs, 8, 3, device=self.device
        )
        self._all_gate_keypoints_w: torch.Tensor | None = None

    def _gate_center_w(self, link_pos_w: torch.Tensor) -> torch.Tensor:
        """Gate opening-center from prim-origin position(s).

        Adds ``cfg.gate_center_z_offset`` on world +z (gates are yaw-only, so
        world z == gate-local z). Clones to avoid mutating the sim data view.
        Anchoring at the prim origin (not the rigid-body COM) makes the gate
        center independent of the asset's mass geometry — the a2rl gate's COM
        sits ~1.25 m below the opening, which steered policies into the frame.
        """
        if self.cfg.gate_center_z_offset == 0.0:
            return link_pos_w
        pos = link_pos_w.clone()
        pos[..., 2] += self.cfg.gate_center_z_offset
        return pos

    def __str__(self) -> str:
        """Return a human-readable summary of the command generator."""
        msg = "GateTargetingCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        return msg

    @property
    def command(self) -> torch.Tensor:
        """The target gate pose in world frame.

        Returns:
            Tensor of ``[x, y, z, qw, qx, qy, qz]``. Shape: ``(num_envs, 7)``.
        """
        return self.next_gate_w

    @property
    def gate_missed(self) -> torch.Tensor:
        """Boolean mask for environments where the drone missed the gate this step."""
        return self._gate_missed

    @property
    def gate_passed(self) -> torch.Tensor:
        """Boolean mask for environments where the drone passed the gate this step."""
        return self._gate_passed

    @property
    def previous_pos(self) -> torch.Tensor:
        """The drone's world position from the previous step. Shape: ``(num_envs, 3)``."""
        return self.prev_robot_pos_w

    @property
    def next_gate(self) -> torch.Tensor:
        """Pose of the gate *after* the current target (look-ahead).

        Wraps around modulo ``num_gates`` so the last gate's "next" is gate 0.

        Returns:
            Tensor of ``[x, y, z, qw, qx, qy, qz]``. Shape: ``(num_envs, 7)``.
        """
        return self._next_next_gate_w

    @property
    def gates_passed_count(self) -> torch.Tensor:
        """Cumulative number of gates passed per environment this episode.

        Shape: ``(num_envs,)``.
        """
        return self._gates_passed_count

    @property
    def track_completed(self) -> torch.Tensor:
        """True once the last gate has been passed (non-looping tracks only)."""
        return self._track_completed

    @property
    def target_gate_keypoints_w(self) -> torch.Tensor:
        """8 keypoints of the current target gate in world frame.

        Layout: inner (top-left, top-right, bottom-right, bottom-left),
        then outer (same winding). Shape: ``(num_envs, 8, 3)``.
        """
        return self._target_gate_keypoints_w

    @property
    def target_gate_inner_corners_w(self) -> torch.Tensor:
        """4 inner corners of the current target gate in world frame.

        Shape: ``(num_envs, 4, 3)``.
        """
        return self._target_gate_keypoints_w[:, :4]

    @property
    def target_gate_outer_corners_w(self) -> torch.Tensor:
        """4 outer corners of the current target gate in world frame.

        Shape: ``(num_envs, 4, 3)``.
        """
        return self._target_gate_keypoints_w[:, 4:]

    @property
    def next_gate_inner_corners_w(self) -> torch.Tensor:
        """4 inner corners of the LOOK-AHEAD gate in world frame.

        The same square :attr:`target_gate_inner_corners_w` gives for the
        current target, one gate further along, so a policy fed both can see
        the turn out of the current gate before it stops seeing the gate.

        Shape: ``(num_envs, 4, 3)``.
        """
        return self._compute_keypoints_w(
            self._next_next_gate_w[:, :3], self._next_next_gate_w[:, 3:7]
        )[:, :4]

    def _update_metrics(self) -> None:
        """Leave event accounting to :meth:`_update_command`.

        Recording passage events there preserves the pre-increment gate index
        and counts a final gate before Isaac Lab resets it in the same step.
        """

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        """Resample gate targets and optionally reset drone pose.

        On resample, optionally saves the current FPV recording, resets the
        target gate index (either to 0, 1, or a random gate), and if
        ``randomise_start`` is enabled, repositions the drone behind the
        previous gate via :func:`.events.reset_after_prev_gate`.

        Args:
            env_ids: Environment indices being resampled.
        """
        if hasattr(self, "out") and self.cfg.record_fpv:
            self.out.release()
            self.video_id += 1

        if self.cfg.record_fpv:
            # TODO: FPS (100) and resolution (1000x1000) are hardcoded; make configurable.
            self.out = cv2.VideoWriter(
                f"fpv_{self.video_id}.mp4", self.fourcc, 100, (1000, 1000)
            )

        if self.cfg.replay_buffer_frac > 0.0:
            self._rb_init()
            done_gates = float(self._gates_passed_count[env_ids].float().mean())
            self._competence = 0.99 * self._competence + 0.01 * done_gates
        self._gates_passed_count[env_ids] = 0
        self._track_completed[env_ids] = False

        env_ids_t = torch.as_tensor(env_ids, device=self.device)
        from_rb = self._replay_reset(env_ids_t)
        remaining = env_ids_t[~from_rb] if from_rb is not None else env_ids_t
        if remaining.numel() > 0:
            self._respawn(remaining)

        # Re-anchor the previous-position memory on wherever the drone now is.
        # Every reset path above teleports it, while prev_robot_pos_w still
        # holds last episode's position — and _update_command reads a passage
        # off the segment between the two. That segment runs from somewhere
        # else on the course to the new spawn and crosses gate planes for
        # geometric reasons that have nothing to do with flying, so without
        # this the first step of an episode can book a passage, a miss, or a
        # reverse crossing. Cheap while those were shaping terms; fatal once
        # a miss or a reverse crossing ENDS the episode (the Q2 RewardsCfg).
        self.prev_robot_pos_w[env_ids_t] = self.robot.data.root_pos_w[env_ids_t]
        # A reset changes the target index immediately. Publish the matching
        # current/lookahead poses in the same transaction so the first policy
        # observation and the first flyaway check cannot see the prior
        # episode's gate.
        self._refresh_gate_targets(env_ids_t)

    def _refresh_gate_targets(self, env_ids: torch.Tensor) -> None:
        """Refresh current and lookahead world poses for selected environments."""
        gate_indices = self.next_gate_idx[env_ids]
        object_indices = self.preferred_opening(env_ids, gate_indices)
        positions = self._gate_center_w(
            self.track.data.object_link_pos_w[env_ids, object_indices]
        )
        orientations = self.track.data.object_quat_w[env_ids, object_indices]
        self.next_gate_w[env_ids] = torch.cat([positions, orientations], dim=1)

        if self.cfg.loop_track:
            lookahead_indices = (gate_indices + 1) % self.num_gates
        else:
            lookahead_indices = (gate_indices + 1).clamp(max=self.num_gates - 1)
        lookahead_indices = self.preferred_opening(env_ids, lookahead_indices)
        lookahead_positions = self._gate_center_w(
            self.track.data.object_link_pos_w[env_ids, lookahead_indices]
        )
        lookahead_orientations = self.track.data.object_quat_w[
            env_ids, lookahead_indices
        ]
        self._next_next_gate_w[env_ids] = torch.cat(
            [lookahead_positions, lookahead_orientations], dim=1
        )
        self._target_gate_keypoints_w[env_ids] = self._compute_keypoints_w(
            positions, orientations
        )

    def preferred_opening(
        self, env_ids: torch.Tensor, stations: torch.Tensor
    ) -> torch.Tensor:
        """Point observations at the closest opening; both remain valid for scoring."""
        indices = stations.clone()
        robot = self.robot.data.root_pos_w[env_ids]
        for station, alternative in self.cfg.gate_alternatives:
            primary_pos = self._gate_center_w(
                self.track.data.object_link_pos_w[env_ids, station]
            )
            alternative_pos = self._gate_center_w(
                self.track.data.object_link_pos_w[env_ids, alternative]
            )
            nearer = (alternative_pos - robot).square().sum(-1) < (
                primary_pos - robot
            ).square().sum(-1)
            indices[(stations == station) & nearer] = alternative
        return indices

    def _respawn(self, env_ids: torch.Tensor) -> None:
        """Place the drone and pick its target gate, by the configured scheme."""
        if self.cfg.gate_lineup_distance is not None:
            # A fraction of every batch starts where the RACE starts. Without
            # this the pad appears in training exactly never: the replay buffer
            # holds states the policy survived mid-course and the lineup puts
            # it 1.5 m in front of a random gate, so the one state every real
            # attempt begins from is the one state never practised.
            #
            # It is not a hypothetical gap. A 400-iteration stage improved its
            # training gate reward 9x (0.0095 -> 0.0842) and its pad-start
            # score went 2.04 gates -> 0.00: the seed had inherited pad skill
            # from an earlier lineage and this training distribution quietly
            # trained it away. The 17-gate task is scored from the pad, so the
            # pad belongs in the distribution.
            if self.cfg.pad_start_frac > 0.0:
                at_pad = (
                    torch.rand(env_ids.numel(), device=self.device)
                    < self.cfg.pad_start_frac
                )
                if bool(at_pad.any()):
                    self._pad_reset(env_ids[at_pad])
                if bool((~at_pad).any()):
                    self._lineup_reset(env_ids[~at_pad])
                return
            self._lineup_reset(env_ids)
            return

        if self.cfg.rail_json is not None:
            self._rail_reset(env_ids)
            return

        if self.cfg.randomise_start is None:
            self.next_gate_idx[env_ids] = 0

        else:
            if self.cfg.randomise_start:
                self.next_gate_idx[env_ids] = torch.randint(
                    low=0,
                    high=self.num_gates,
                    size=(len(env_ids),),
                    device=self.device,
                    dtype=torch.int32,
                )
            else:
                self.next_gate_idx[env_ids] = 1

            if self.cfg.loop_track:
                gate_indices = self.next_gate_idx - 1
                forward_offset = 1.0
            else:
                # Point-to-point: a start at gate 0 spawns BEHIND gate 0 (start
                # leg) instead of wrapping to the last gate, which would place
                # the drone ~a full track away from its target and trip the
                # flyaway termination immediately.
                gate_indices = (self.next_gate_idx - 1).clamp(min=0)
                forward_offset = torch.where(
                    self.next_gate_idx == 0,
                    torch.full_like(self.next_gate_idx, -3.0, dtype=torch.float32),
                    torch.ones_like(self.next_gate_idx, dtype=torch.float32),
                )
            gate_positions = self._gate_center_w(
                self.track.data.object_link_pos_w[self.env_ids, gate_indices]
            )
            gate_orientations = self.track.data.object_quat_w[
                self.env_ids, gate_indices
            ]
            gate_w = torch.cat([gate_positions, gate_orientations], dim=1)

            reset_after_prev_gate(
                env=self._env,
                env_ids=env_ids,
                gate_pose=gate_w,
                pose_range=self.cfg.reset_pose_range,
                velocity_range=self.cfg.reset_velocity_range,
                asset_cfg_name=self.cfg.asset_name,
                forward_offset=forward_offset,
            )

    def _course_scale(self) -> torch.Tensor:
        """Per-environment course stretch from gate DR. Shape ``(num_envs, 1)``.

        :func:`~drone_racer.randomization.events.randomize_gate_poses` may scale the
        whole track about the launch pad, differently in each environment and
        afresh at every reset. The RSI rail is expressed in nominal map
        coordinates and has to be stretched by the same factor or it describes
        a course that is no longer there. (The replay buffer needs none of
        this: it is gate-relative, so a stretch cannot reach it.)

        Ones when the track is not randomized, so callers multiply
        unconditionally rather than branching on whether DR is configured.
        """
        scale = getattr(self._env, "gate_scale", None)
        if scale is None:
            return torch.ones(self.num_envs, 1, device=self.device)
        return scale.unsqueeze(-1)

    def _lineup_reset(self, env_ids: torch.Tensor) -> None:
        """team1's initialization: lined up on a random gate, one hop away, at rest."""
        gate_low, configured_gate_high = self.cfg.gate_lineup_range
        gate_high = min(configured_gate_high, self.num_gates)
        assert 0 <= gate_low < gate_high
        self.next_gate_idx[env_ids] = torch.randint(
            gate_low,
            gate_high,
            (env_ids.numel(),),
            device=self.device,
            dtype=torch.int32,
        )
        gate_pos = self._gate_center_w(
            self.track.data.object_link_pos_w[self.env_ids, self.next_gate_idx]
        )
        gate_quat = self.track.data.object_quat_w[self.env_ids, self.next_gate_idx]
        # Negative offset: the gate frame's +x is the through-axis, so the
        # approach side — where the drone must start — is x < 0.
        reset_after_prev_gate(
            env=self._env,
            env_ids=env_ids,
            gate_pose=torch.cat([gate_pos, gate_quat], dim=1),
            pose_range=self.cfg.reset_pose_range,
            velocity_range=self.cfg.reset_velocity_range,
            asset_cfg_name=self.cfg.asset_name,
            forward_offset=-self.cfg.gate_lineup_distance,
        )

    def _pad_reset(self, env_ids: torch.Tensor) -> None:
        """Sample the seated-pad and post-launch handoff state distribution."""
        asset = self.robot
        root = asset.data.default_root_state[env_ids].clone()
        # default_root_state is env-local; the pad sits at the environment origin.
        root[:, :3] += self._env.scene.env_origins[env_ids]

        n = env_ids.numel()
        pose_rng = torch.tensor(self.cfg.pad_pose_range, device=self.device)
        samples = math_utils.sample_uniform(
            pose_rng[:, 0], pose_rng[:, 1], (n, 6), device=self.device
        )
        positions = root[:, :3] + samples[:, :3]
        orientations = math_utils.quat_mul(
            root[:, 3:7],
            math_utils.quat_from_euler_xyz(samples[:, 3], samples[:, 4], samples[:, 5]),
        )

        vel_rng = torch.tensor(self.cfg.pad_velocity_range, device=self.device)
        velocities = root[:, 7:13] + math_utils.sample_uniform(
            vel_rng[:, 0], vel_rng[:, 1], (n, 6), device=self.device
        )

        asset.write_root_pose_to_sim(
            torch.cat([positions, orientations], dim=-1), env_ids=env_ids
        )
        asset.write_root_velocity_to_sim(velocities, env_ids=env_ids)
        self.next_gate_idx[env_ids] = 0

    def _to_gate_frame(
        self,
        gate_idx: torch.Tensor,
        pos_w: torch.Tensor,
        quat_w: torch.Tensor,
        vel_w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Express a world-frame state relative to the gate it is flying at.

        Everything the replay buffer stores goes through here, and that is what
        makes the buffer survive a course that is rebuilt at every reset
        (:func:`~drone_racer.mdp.events.sample_procedural_track`). A state
        banked as a MAP position describes a place on the course it was flown
        on; replayed into an environment whose course was resampled since, it
        is an arbitrary point in empty space, tens of metres from the gate it
        is labelled with -- which is a flyaway on the episode's first step.
        "1.2 m short of the gate, 3 m/s down its axis" survives the rebuild
        because it never mentions the course at all.
        """
        gate_pos = self._gate_center_w(
            self.track.data.object_link_pos_w[self.env_ids, gate_idx]
        )
        gate_quat = self.track.data.object_quat_w[self.env_ids, gate_idx]
        inv = math_utils.quat_inv(gate_quat)
        pos = math_utils.quat_apply(inv, pos_w - gate_pos)
        quat = math_utils.quat_mul(inv, quat_w)
        vel = torch.cat(
            [
                math_utils.quat_apply(inv, vel_w[:, :3]),
                math_utils.quat_apply(inv, vel_w[:, 3:]),
            ],
            dim=-1,
        )
        return pos, quat, vel

    def _from_gate_frame(
        self,
        env_ids: torch.Tensor,
        gate_idx: torch.Tensor,
        pos: torch.Tensor,
        quat: torch.Tensor,
        vel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Inverse of :meth:`_to_gate_frame`, onto THIS episode's course."""
        gate_pos = self._gate_center_w(
            self.track.data.object_link_pos_w[env_ids, gate_idx]
        )
        gate_quat = self.track.data.object_quat_w[env_ids, gate_idx]
        vel_w = torch.cat(
            [
                math_utils.quat_apply(gate_quat, vel[:, :3]),
                math_utils.quat_apply(gate_quat, vel[:, 3:]),
            ],
            dim=-1,
        )
        return (
            gate_pos + math_utils.quat_apply(gate_quat, pos),
            math_utils.quat_mul(gate_quat, quat),
            vel_w,
        )

    def _rb_init(self) -> None:
        if getattr(self, "_rb_pos", None) is not None:
            return
        G, S = self.num_gates, int(self.cfg.replay_states_per_gate)
        dev = self.device
        self._rb_pos = torch.zeros((G, S, 3), device=dev)
        self._rb_quat = torch.zeros((G, S, 4), device=dev)
        self._rb_quat[..., 0] = 1.0
        self._rb_vel = torch.zeros((G, S, 6), device=dev)
        self._rb_ptr = torch.zeros(G, dtype=torch.long, device=dev)
        self._rb_size = torch.zeros(G, dtype=torch.long, device=dev)
        # BC demonstration states live in their OWN immutable arrays so the
        # policy's ring can never overwrite them; the mix between the two is
        # annealed by measured competence instead.
        self._bc_pos = torch.zeros((G, S, 3), device=dev)
        self._bc_quat = torch.zeros((G, S, 4), device=dev)
        self._bc_quat[..., 0] = 1.0
        self._bc_vel = torch.zeros((G, S, 6), device=dev)
        self._bc_size = torch.zeros(G, dtype=torch.long, device=dev)
        self._competence = 0.0
        self._rb_seed_from_rail()

    def _rb_seed_from_rail(self) -> None:
        """Seed every gate bucket from the BC demonstration (the rail).

        An empty buffer is useless for the first thousand iterations -- there
        is nothing to respawn from until the policy has already earned states,
        which is exactly when it needs the help least. The r003 rail IS a
        behaviour-cloning dataset of the whole course: 50 Hz position,
        velocity and differential-flatness attitude, with the gate each sample
        was flying at known from its crossing schedule. Scatter it into the
        buckets at init, so from iteration 0 the replay sampler already has
        every gate covered by states a real flight actually visited. The ring
        buffer then overwrites them with the policy's own surviving states as
        training earns them -- demo first, self-generated later, no switch.

        The rail was flown on the NOMINAL map, so it is referred to the nominal
        gate poses; from there it is gate-relative like everything else in the
        buffer and replays onto whatever course an environment draws.
        """
        if self.cfg.rail_json is None:
            return

        self._rail_lazy_load()
        rail = self._rail
        p, q = rail["p"], rail["quat"]
        v, w_b = rail["v"], rail["omega"]
        gi = rail["next_gate"].long().clamp(0, self.num_gates - 1)
        nominal = self.track.data.default_object_state[0, gi, :7]
        inv = math_utils.quat_inv(nominal[:, 3:7])
        p_rel = math_utils.quat_apply(inv, p - self._gate_center_w(nominal[:, :3]))
        q_rel = math_utils.quat_mul(inv, q)
        vel6 = torch.cat(
            [
                math_utils.quat_apply(inv, v),
                math_utils.quat_apply(inv, math_utils.quat_apply(q, w_b)),
            ],
            dim=-1,
        )
        S = self._rb_pos.shape[1]
        for g in torch.unique(gi).tolist():
            m = gi == g
            n = min(int(m.sum().item()), S)
            self._bc_pos[g, :n] = p_rel[m][:n]
            self._bc_quat[g, :n] = q_rel[m][:n]
            self._bc_vel[g, :n] = vel6[m][:n]
            self._bc_size[g] = n
        print(
            f"[replay] seeded from BC rail: "
            f"{int(self._bc_size.sum().item())} states across "
            f"{int((self._bc_size > 0).sum().item())} gate buckets",
            flush=True,
        )

    def _replay_bank(self) -> None:
        """Bank a random sample of surviving upright states, per target gate."""
        if self.cfg.replay_buffer_frac <= 0.0:
            return
        self._rb_init()
        asset = self._env.scene[self.cfg.asset_name]
        quat = asset.data.root_quat_w
        # body-z axis dotted with world z == R[2,2], from the quaternion
        upright = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
        valid = upright > self.cfg.replay_min_upright
        # skip envs that just reset (their state is the spawn, not earned)
        if hasattr(self._env, "episode_length_buf"):
            valid &= self._env.episode_length_buf > 5
        # only bank states the policy EARNED (already through a gate this
        # episode) -- otherwise a flailing policy poisons its own buffer
        if self.cfg.replay_min_gates_to_bank > 0:
            valid &= self._gates_passed_count >= self.cfg.replay_min_gates_to_bank
        take = valid & (
            torch.rand(self.num_envs, device=self.device) < self.cfg.replay_add_prob
        )
        if not bool(take.any()):
            return
        gi = self.next_gate_idx.long().clamp(0, self.num_gates - 1)
        pos_rel, quat_rel, vel_rel = self._to_gate_frame(
            gi,
            asset.data.root_pos_w,
            quat,
            torch.cat([asset.data.root_lin_vel_w, asset.data.root_ang_vel_w], dim=-1),
        )
        for g in torch.unique(gi[take]).tolist():
            m = take & (gi == g)
            n = int(m.sum().item())
            if n == 0:
                continue
            ptr = int(self._rb_ptr[g].item())
            idx = (torch.arange(n, device=self.device) + ptr) % self._rb_pos.shape[1]
            self._rb_pos[g, idx] = pos_rel[m]
            self._rb_quat[g, idx] = quat_rel[m]
            self._rb_vel[g, idx] = vel_rel[m]
            self._rb_ptr[g] = (ptr + n) % self._rb_pos.shape[1]
            self._rb_size[g] = min(
                int(self._rb_size[g].item()) + n, self._rb_pos.shape[1]
            )

    def _replay_reset(self, env_ids: torch.Tensor):
        """Respawn a fraction of resetting envs from banked states."""
        if self.cfg.replay_buffer_frac <= 0.0:
            return None
        self._rb_init()
        n = env_ids.numel()
        use = torch.rand(n, device=self.device) < self.cfg.replay_buffer_frac
        pool = (self._rb_size > 0) | (self._bc_size > 0)
        valid_gates = torch.nonzero(pool, as_tuple=False).flatten()
        if valid_gates.numel() == 0 or not bool(use.any()):
            return torch.zeros(n, dtype=torch.bool, device=self.device)
        sel = env_ids[use]
        k = sel.numel()
        # BC vs self-generated: anneal from all-demonstration to mostly-own
        # states as measured competence rises (see cfg.replay_bc_wean_gates)
        p_bc = 1.0 - self._competence / max(self.cfg.replay_bc_wean_gates, 1e-6)
        p_bc = float(min(1.0, max(self.cfg.replay_bc_floor, p_bc)))
        use_bc = torch.rand(k, device=self.device) < p_bc
        has_self = self._rb_size > 0
        if not bool(has_self.any()):
            use_bc[:] = True
        elif not bool((self._bc_size > 0).any()):
            use_bc[:] = False

        pos = torch.zeros(k, 3, device=self.device)
        quat = torch.zeros(k, 4, device=self.device)
        quat[:, 0] = 1.0
        vel = torch.zeros(k, 6, device=self.device)
        g = torch.zeros(k, dtype=torch.long, device=self.device)
        for is_bc, sizes_all, P, Q, V in (
            (True, self._bc_size, self._bc_pos, self._bc_quat, self._bc_vel),
            (False, self._rb_size, self._rb_pos, self._rb_quat, self._rb_vel),
        ):
            m = use_bc if is_bc else ~use_bc
            n = int(m.sum().item())
            if n == 0:
                continue
            gates_ok = torch.nonzero(sizes_all > 0, as_tuple=False).flatten()
            if gates_ok.numel() == 0:
                continue
            # uniform over gates the policy has REACHED (not over stored
            # states), so sparse frontier gates are not drowned out
            gg = gates_ok[torch.randint(0, gates_ok.numel(), (n,), device=self.device)]
            ii = (
                (torch.rand(n, device=self.device) * sizes_all[gg])
                .long()
                .clamp(max=P.shape[1] - 1)
            )
            pos[m] = P[gg, ii]
            quat[m] = Q[gg, ii]
            vel[m] = V[gg, ii]
            g[m] = gg
        # The buffer holds gate-relative states, so they land on whatever
        # course THIS environment was just given, at the same geometry to the
        # gate they were earned at.
        pos, quat, vel = self._from_gate_frame(sel, g, pos, quat, vel)
        pos = pos + torch.empty(k, 3, device=self.device).uniform_(-0.2, 0.2)
        vel[:, :3] += torch.empty(k, 3, device=self.device).uniform_(-0.3, 0.3)
        asset = self._env.scene[self.cfg.asset_name]
        asset.write_root_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=sel)
        asset.write_root_velocity_to_sim(vel, env_ids=sel)
        self.next_gate_idx[sel] = g.to(self.next_gate_idx.dtype)
        return use

    def _rail_lazy_load(self) -> None:
        if getattr(self, "_rail", None) is not None:
            return
        self._rail = self._load_rail(self.cfg.rail_json, competition=False)
        self._competition_rail = (
            self._load_rail(self.cfg.competition_rail_json, competition=True)
            if self.cfg.competition_rail_json
            else None
        )
        dev = self.device
        self._last_rail_idx = torch.zeros(self.num_envs, dtype=torch.long, device=dev)
        self._last_rail_source = torch.zeros(
            self.num_envs, dtype=torch.bool, device=dev
        )

    def _load_rail(self, path: str, *, competition: bool) -> dict[str, torch.Tensor]:
        """Load one reset rail and precompute its sampling distribution."""
        import json as _json

        with open(path) as f:
            rail = _json.load(f)
        dev = self.device
        loaded = {
            "tau": torch.tensor(rail["tau"], dtype=torch.float32, device=dev),
            "p": torch.tensor(rail["p_enu"], dtype=torch.float32, device=dev),
            "v": torch.tensor(rail["v_enu"], dtype=torch.float32, device=dev),
            "yaw": torch.tensor(rail["yaw"], dtype=torch.float32, device=dev),
            # full demonstrated attitude / body rates (differential-flatness
            # reconstruction: consistent with the rail's own position and
            # velocity, unlike the gyro-only IMU yaw which drifts 130 deg)
            "quat": torch.tensor(rail["quat_wxyz"], dtype=torch.float32, device=dev),
            "omega": torch.tensor(rail["omega_flu"], dtype=torch.float32, device=dev),
        }
        tau = loaded["tau"]
        if "next_gate" in rail:
            # Multi-run rails (scripts/build_msam_rail.py concatenates eleven
            # laps) have no single monotonic tau, so they carry the gate index
            # per sample instead of a crossing-time table.
            nxt = torch.tensor(rail["next_gate"], dtype=torch.int32, device=dev)
        else:
            # next Isaac gate index at each rail sample = number of gate credits
            # with crossing time <= tau (crossings_tau keys are 1-indexed agi)
            cross = sorted(float(v) for v in rail["meta"]["crossings_tau"].values())
            nxt = torch.zeros_like(tau, dtype=torch.int32)
            for tc in cross:
                nxt += (tau >= tc).int()
        loaded["next_gate"] = nxt.clamp(max=self.num_gates - 1)
        gate_counts = torch.bincount(
            loaded["next_gate"].long(), minlength=self.num_gates
        )
        loaded["uniform_gate_weights"] = (
            gate_counts[loaded["next_gate"].long()].float().reciprocal()
        )
        # Which samples count as a race start. A single-run rail begins on the
        # pad, so its first half-second is the pad; a multi-run rail says so.
        if "pad_idx" in rail:
            loaded["pad_idx"] = torch.tensor(
                rail["pad_idx"], dtype=torch.long, device=dev
            )
        else:
            loaded["pad_idx"] = torch.arange(
                max(2, int(0.5 * 50)), dtype=torch.long, device=dev
            )
        if competition:
            passage_gate = torch.tensor(
                rail["passage_gate"], dtype=torch.long, device=dev
            )
            passage_time = torch.tensor(
                rail["time_from_passage_s"], dtype=torch.float32, device=dev
            )
            passage_counts = torch.bincount(
                passage_gate, minlength=self.num_gates
            ).clamp_min(1)
            reset_weights = passage_counts[passage_gate].float().reciprocal()
            focus = (passage_gate == self.cfg.competition_focus_passage_gate) & (
                passage_time >= self.cfg.competition_focus_after_s
            )
            reset_weights[focus] *= self.cfg.competition_focus_weight
            loaded["reset_weights"] = reset_weights
            loaded["action_history"] = torch.tensor(
                rail["action_history_squashed"],
                dtype=torch.float32,
                device=dev,
            )
            loaded["collective_tw"] = torch.tensor(
                rail["collective_tw_state"], dtype=torch.float32, device=dev
            )
        return loaded

    def _rail_reset(self, env_ids: Sequence[int]) -> None:
        """Mix full-track demonstrations with synchronized competition states."""
        self._rail_lazy_load()
        dev = self.device
        env_ids_t = torch.as_tensor(env_ids, device=dev)
        competition = torch.zeros(len(env_ids_t), dtype=torch.bool, device=dev)
        if self._competition_rail is not None:
            competition = (
                torch.rand(len(env_ids_t), device=dev)
                < self.cfg.competition_rail_frac
            )
        if bool((~competition).any()):
            selected = env_ids_t[~competition]
            rail = self._rail
            n = len(selected)
            if self.cfg.rail_uniform_gate_sampling:
                idx = torch.multinomial(
                    rail["uniform_gate_weights"], n, replacement=True
                )
            else:
                idx = torch.randint(0, rail["tau"].shape[0], (n,), device=dev)
            pad = torch.rand(n, device=dev) < self.cfg.rail_start_pad_frac
            if bool(pad.any()):
                pad_idx = rail["pad_idx"]
                assert len(pad_idx) > 0
                idx[pad] = pad_idx[
                    torch.randint(0, len(pad_idx), (int(pad.sum()),), device=dev)
                ]
            self._rail_reset_subset(selected, rail, idx, coherent=False)
        if bool(competition.any()):
            selected = env_ids_t[competition]
            rail = self._competition_rail
            assert rail is not None
            idx = torch.multinomial(
                rail["reset_weights"], len(selected), replacement=True
            )
            self._rail_reset_subset(selected, rail, idx, coherent=True)

    def _rail_reset_subset(
        self,
        env_ids: torch.Tensor,
        rail: dict[str, torch.Tensor],
        idx: torch.Tensor,
        *,
        coherent: bool,
    ) -> None:
        """Write one rail selection, preserving logged state when available."""
        import isaaclab.utils.math as math_utils

        n = len(env_ids)
        dev = self.device
        origins = self._env.scene.env_origins[env_ids]
        # If the gates were stretched about the pad this reset
        # (mdp.events.randomize_gate_poses), stretch the rail the same way --
        # otherwise RSI spawns the drone on the nominal racing line while its
        # target gate has moved. Velocities are NOT scaled: a longer course
        # does not make the drone faster.
        pos = rail["p"][idx] * self._course_scale()[env_ids] + origins
        if not coherent:
            pos += torch.empty(n, 3, device=dev).uniform_(-0.3, 0.3)
            pos[:, 2].clamp_(min=0.35)
        # spawn with the DEMONSTRATED attitude (a 7.6 m/s racing state is
        # pitched ~23 deg forward; spawning level with rail velocity is
        # dynamically inconsistent and the policy burns the episode
        # recovering), jittered by a small random rotation.
        quat = rail["quat"][idx]
        if not coherent:
            jit = torch.empty(n, 3, device=dev).uniform_(-0.10, 0.10)
            dq = math_utils.quat_from_euler_xyz(jit[:, 0], jit[:, 1], jit[:, 2])
            quat = math_utils.quat_mul(quat, dq)
        vel = torch.zeros(n, 6, device=dev)
        vel[:, :3] = rail["v"][idx]
        if not coherent:
            vel[:, :3] *= torch.empty(n, 1, device=dev).uniform_(0.9, 1.05)
            vel[:, :3] += torch.empty(n, 3, device=dev).uniform_(-0.4, 0.4)
        # body rates: rail rates rotated into world (IsaacLab expects world
        # angular velocity in root state), plus jitter
        w_body = rail["omega"][idx]
        vel[:, 3:] = math_utils.quat_apply(quat, w_body)
        if not coherent:
            vel[:, 3:] += torch.empty(n, 3, device=dev).uniform_(-0.15, 0.15)

        asset = self._env.scene[self.cfg.asset_name]
        asset.write_root_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
        asset.write_root_velocity_to_sim(vel, env_ids=env_ids)
        self.next_gate_idx[env_ids] = rail["next_gate"][idx]
        self._last_rail_idx[env_ids] = idx
        self._last_rail_source[env_ids] = coherent
        if coherent:
            action = self._env.action_manager.get_term(
                self.cfg.competition_action_name
            )
            action.seed_competition_state(
                env_ids,
                rail["action_history"][idx],
                rail["collective_tw"][idx],
            )

    def _inner_half(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-gate pass-window half sizes (``cfg.gate_inner_half_override`` applied)."""
        if getattr(self, "_inner_half_wh", None) is None:
            w = torch.full((self.num_gates,), float(self.cfg.gate_inner_half_width), device=self.device)
            h = torch.full((self.num_gates,), float(self.cfg.gate_inner_half_height), device=self.device)
            for idx, half in self.cfg.gate_inner_half_override:
                w[int(idx)] = float(half)
                h[int(idx)] = float(half)
            self._inner_half_wh = (w, h)
        return self._inner_half_wh

    def _update_command(self) -> None:
        """Update gate command and detect gate passage events.

        Refreshes the target gate pose from the track, then checks if the drone
        crossed the gate plane between the previous and current step by
        projecting positions onto the gate's forward normal. Classifies the
        crossing as a pass (within gate bounds) or miss (outside bounds) and
        advances the gate index on successful passage.
        """
        if self.cfg.record_fpv:
            image = self.sensor.data.output["rgb"][0].cpu().numpy()
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            self.out.write(image)

        self._refresh_gate_targets(self.env_ids)

        # Gate-local pass detection (correct for ANY gate heading, incl.
        # procedural/tilted gates — the previous world-axis AABB was only valid
        # for axis-aligned gates). Transform the drone's previous and current
        # world positions into the gate's local frame, where +x is the
        # through-axis (travel direction) and y/z span the opening.
        gate_pos = self.next_gate_w[:, :3]
        inv_gate_quat = math_utils.quat_inv(self.next_gate_w[:, 3:7])
        prev_local = math_utils.quat_apply(
            inv_gate_quat, self.prev_robot_pos_w - gate_pos
        )
        curr_local = math_utils.quat_apply(
            inv_gate_quat, self.robot.data.root_pos_w - gate_pos
        )

        half_w, half_h = self._inner_half()
        gi = self.next_gate_idx.long()
        passed_gate_plane, self._gate_passed = opening_crossing(
            prev_local, curr_local, half_w[gi], half_h[gi]
        )
        # The selected observation opening does not constrain race validity.
        # Score either physical opening at an alternative station, exactly once.
        for station, alternative in self.cfg.gate_alternatives:
            for index in (station, alternative):
                position = self._gate_center_w(
                    self.track.data.object_link_pos_w[self.env_ids, index]
                )
                inverse = math_utils.quat_inv(
                    self.track.data.object_quat_w[self.env_ids, index]
                )
                previous = math_utils.quat_apply(
                    inverse, self.prev_robot_pos_w - position
                )
                current = math_utils.quat_apply(
                    inverse, self.robot.data.root_pos_w - position
                )
                crossed, passed = opening_crossing(
                    previous, current, half_w[gi], half_h[gi]
                )
                relevant = gi == station
                passed_gate_plane |= crossed & relevant
                self._gate_passed |= passed & relevant
        self._gate_missed = passed_gate_plane & ~self._gate_passed

        required_passes = self.cfg.laps_to_complete * self.num_gates
        if required_passes:
            self._gate_passed &= self._gates_passed_count < required_passes

        self.metrics["gates_passed"] += self._gate_passed
        completed_now = self._gate_passed & (self.next_gate_idx == self.num_gates - 1)
        for gate_idx in range(self.num_gates):
            passed_this_gate = self._gate_passed & (self.next_gate_idx == gate_idx)
            self.metrics[f"gate_{gate_idx + 1:02d}_passed"] += passed_this_gate

        self._gates_passed_count[self._gate_passed] += 1
        if self.cfg.loop_track:
            completed_now = (
                self._gates_passed_count >= required_passes
                if required_passes
                else torch.zeros_like(completed_now)
            )
            if self.cfg.finish_line:
                x, y, yaw, width = self.cfg.finish_line
                relative_previous = (
                    self.prev_robot_pos_w[:, :2] - self._env.scene.env_origins[:, :2]
                )
                relative_current = (
                    self.robot.data.root_pos_w[:, :2]
                    - self._env.scene.env_origins[:, :2]
                )
                normal = torch.tensor(
                    [math.cos(yaw), math.sin(yaw)], device=self.device
                )
                tangent = torch.stack([-normal[1], normal[0]])
                origin = torch.tensor([x, y], device=self.device)
                previous_xy, current_xy = (
                    relative_previous - origin,
                    relative_current - origin,
                )
                previous = torch.stack(
                    [
                        previous_xy @ normal,
                        previous_xy @ tangent,
                        torch.zeros(self.num_envs, device=self.device),
                    ],
                    -1,
                )
                current = torch.stack(
                    [
                        current_xy @ normal,
                        current_xy @ tangent,
                        torch.zeros(self.num_envs, device=self.device),
                    ],
                    -1,
                )
                _, finish_crossed = opening_crossing(
                    previous,
                    current,
                    torch.tensor(width / 2, device=self.device),
                    torch.tensor(float("inf"), device=self.device),
                )
                completed_now &= finish_crossed
        self.metrics["track_completed"] += completed_now & ~self._track_completed
        self._track_completed |= completed_now
        self.next_gate_idx[self._gate_passed] += 1
        if self.cfg.loop_track:
            self.next_gate_idx = self.next_gate_idx % self.num_gates
        else:
            self.next_gate_idx = self.next_gate_idx.clamp(max=self.num_gates - 1)

        # A snapshot, not a view: ``root_pos_w`` slices a buffer that
        # ``write_root_pose_to_sim`` mutates IN PLACE, so an un-cloned alias
        # silently follows every teleport and the segment this compares against
        # collapses to a point.
        self.prev_robot_pos_w = self.robot.data.root_pos_w.clone()

        self._replay_bank()

        self._target_gate_keypoints_w = self._compute_keypoints_w(
            self.next_gate_w[:, :3], self.next_gate_w[:, 3:7]
        )

    def _compute_keypoints_w(
        self, positions: torch.Tensor, quaternions: torch.Tensor
    ) -> torch.Tensor:
        """Transform local gate corner offsets into world frame.

        Args:
            positions: Gate centre positions ``(N, 3)``.
            quaternions: Gate orientations ``(N, 4)`` as ``[w, x, y, z]``.

        Returns:
            World-frame keypoints ``(N, 8, 3)``.
        """
        offsets = self._gate_corner_offsets_local.unsqueeze(0).expand(
            positions.shape[0], -1, -1
        )  # (N, 8, 3)
        rotated = math_utils.quat_apply(
            quaternions.unsqueeze(1).expand(-1, 8, -1).reshape(-1, 4),
            offsets.reshape(-1, 3),
        ).reshape(positions.shape[0], 8, 3)
        return rotated + positions.unsqueeze(1)

    def compute_all_gate_keypoints_w(self) -> torch.Tensor:
        """Compute world-frame keypoints for *every* gate (env 0 only).

        Returns:
            ``(num_gates, 8, 3)`` tensor of keypoints.
        """
        pos = self._gate_center_w(self.track.data.object_link_pos_w[0])  # (G, 3)
        quat = self.track.data.object_quat_w[0]  # (G, 4)
        return self._compute_keypoints_w(pos, quat)

    def _set_debug_vis_impl(self, debug_vis: bool) -> None:
        """Toggle debug visualisation markers for gate targets and drone pose.

        When enabled, draws frame markers at the current target gate, the
        drone body, and coordinate-frame axes at every gate in the track.

        Args:
            debug_vis: Whether to enable or disable the debug markers.
        """
        if debug_vis:
            if not hasattr(self, "target_visualizer"):
                self.target_visualizer = VisualizationMarkers(
                    self.cfg.target_visualizer_cfg
                )
                self.drone_visualizer = VisualizationMarkers(
                    self.cfg.drone_visualizer_cfg
                )
            self.target_visualizer.set_visibility(True)
            self.drone_visualizer.set_visibility(True)

            if not hasattr(self, "_gate_frame_markers"):
                gate_marker_cfg = FRAME_MARKER_CFG.replace(
                    prim_path="/Visuals/Command/gate_frames"
                )
                gate_marker_cfg.markers["frame"].scale = (0.3, 0.3, 0.3)
                self._gate_frame_markers = VisualizationMarkers(gate_marker_cfg)
            self._gate_frame_markers.set_visibility(True)
        else:
            if hasattr(self, "target_visualizer"):
                self.target_visualizer.set_visibility(False)
                self.drone_visualizer.set_visibility(False)
            if hasattr(self, "_gate_frame_markers"):
                self._gate_frame_markers.set_visibility(False)

    def _debug_vis_callback(self, event) -> None:
        """Callback invoked each frame to update debug visualisation markers.

        Draws the current target gate, the drone body, and coordinate frame
        axes at every gate position (env 0 only to reduce visual clutter).

        Args:
            event: The visualisation callback event (unused).
        """
        if not self.robot.is_initialized:
            return
        self.target_visualizer.visualize(
            self.next_gate_w[:, :3], self.next_gate_w[:, 3:]
        )
        self.drone_visualizer.visualize(
            self.robot.data.root_pos_w, self.robot.data.root_quat_w
        )

        if hasattr(self, "_gate_frame_markers"):
            all_gate_pos = self._gate_center_w(self.track.data.object_link_pos_w[0])
            all_gate_quat = self.track.data.object_quat_w[0]
            self._gate_frame_markers.visualize(all_gate_pos, all_gate_quat)


@configclass
class GateTargetingCommandCfg(CommandTermCfg):
    """Configuration for :class:`GateTargetingCommand`.

    Specifies the robot and track assets, gate geometry, start randomisation
    behaviour, and debug visualisation marker settings.
    """

    class_type: type = GateTargetingCommand

    asset_name: str = MISSING
    """Name of the robot asset in the scene."""

    track_name: str = MISSING
    """Name of the gate track :class:`RigidObjectCollection` in the scene."""

    randomise_start: bool | None = None
    """Controls starting gate selection on reset.

    - ``None``: always start at gate 0.
    - ``False``: always start at gate 1.
    - ``True``: uniformly sample a random starting gate.
    """

    gate_lineup_distance: float | None = None
    """Spawn this far in FRONT of the target gate, lined up on it, at rest (m).

    EECS106B-team1's initialization, and the single largest reason their run
    reached all gates in a few hours: every episode that does not come from the
    replay buffer starts 1.5 m from a uniformly random gate, centred on the
    opening, stationary, with only attitude and position jitter
    (``drone_race.py:_reset_idx``, ``offset_local = [-1.5, 0, height/2]``,
    velocities zeroed). One gate from a standstill is a problem a random policy
    solves by accident often enough to get a gradient; the replay buffer then
    grows outward from wherever the policy actually survived.

    Contrast the demonstration rail (:attr:`rail_json`), which spawns on a
    human's racing line at ~6.4 m/s with the gate ~8 m ahead and off-axis. That
    is a better distribution of states to be GOOD at, and a much worse one to
    LEARN from: it demands a correct approach be flown before any gate is ever
    passed. Takes precedence over ``rail_json`` for placement when set; the
    rail is still loaded, because the replay buffer seeds its BC pool from it.
    """

    pad_start_frac: float = 0.0
    """Fraction of lineup resets that instead start on the launch pad, at rest,
    with gate 0 as the target — i.e. the race as it is actually begun.

    Zero reproduces the old behaviour, in which the pad appears in training
    exactly never: the replay buffer holds mid-course states and the lineup
    starts 1.5 m in front of a random gate. A 400-iteration stage under that
    distribution raised its training gate reward 9x while its pad-start score
    fell 2.04 gates -> 0.00, which is what training away the only state the
    task is scored from looks like.
    """

    pad_pose_range: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
    )
    """Pad/handoff x, y, z, roll, pitch, yaw reset ranges in SI units."""

    pad_velocity_range: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
    )
    """Pad/handoff world linear xyz and body angular xyz velocity ranges."""

    gate_lineup_range: tuple[int, int] = (0, 1_000_000)
    """Half-open target-gate range used by lineup resets.

    The upper bound is clamped to the track's gate count. Restricting this
    range supports frontier curricula without changing the ordered course or
    fabricating gate geometry.
    """

    record_fpv: bool = False
    """If True, record FPV camera frames as an MP4 video each episode."""

    loop_track: bool = True
    """If True (default), the gate sequence wraps around after the last gate
    (looping track). If False (point-to-point track, e.g. AI-GP Qualifier 1),
    the target clamps at the last gate and the next-gate lookahead points at
    the last gate itself — matching the 106B env's no-wrap-around clamping.
    Pair with a ``track_complete`` termination to end the episode."""

    course_stations: int = 0
    """Number of ordered primary openings; zero uses the whole object collection.
    Additional objects can be alternative openings without extra race credit."""

    gate_alternatives: tuple[tuple[int, int], ...] = ()
    """Pairs of (station index, additional physical object index)."""

    laps_to_complete: int = 0
    """For a looping course, finish after this many complete station sequences.
    Zero leaves looping courses unbounded, as in the generic racing task."""

    finish_line: tuple[float, ...] = ()
    """Optional (x, y, forward yaw, width) timing line in environment coordinates.
    It must be crossed after the required passes and has no physical frame or
    gate observation. Use only with a fixed reference course."""

    reset_pose_range: dict = {
        "x": (-0.5, 0.5),
        "y": (-0.5, 0.5),
        "z": (-0.5, 0.5),
        "roll": (-3.14159 / 4, 3.14159 / 4),
        "pitch": (-3.14159 / 4, 3.14159 / 4),
        "yaw": (-3.14159 / 4, 3.14159 / 4),
    }
    """Uniform pose offsets applied when repositioning the drone on reset
    (only used when ``randomise_start`` is not None)."""

    reset_velocity_range: dict = {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
        "z": (0.0, 0.0),
        "roll": (0.0, 0.0),
        "pitch": (0.0, 0.0),
        "yaw": (0.0, 0.0),
    }
    """Uniform velocity ranges applied when repositioning the drone on reset.
    The 106B Q1 config uses ±0.5 m/s linear / ±0.2 rad/s angular to cover the
    deployment takeoff-handover envelope."""

    gate_inner_half_override: tuple[tuple[int, float], ...] = ()
    """Per-gate pass-window half-size overrides, ``((gate_index, half_metres), ...)``.

    The opening a crossing must fall inside is the real 0.75 m half everywhere by default. The
    physical course's shadow gates (``virtual: true``) are reward targets read off the racing
    line, not frames to thread: holding them to a real gate's precision makes the credit for the
    G0 turnaround harder than the turnaround itself, so they are widened here.
    """

    rail_json: str | None = None
    """Path to a rail JSON (q2pilot.rail schema: tau/p_enu/v_enu/yaw at a
    fixed rate + meta.crossings_tau). When set, resets use RAIL
    REFERENCE-STATE INITIALIZATION: the drone spawns ON the demonstrated
    trajectory at a uniformly sampled rail time, with the rail velocity and
    heading (plus small jitter), and the target gate set to the rail's next
    gate. Dynamically consistent racing states at every course depth -- fixes
    the fixed-start exposure decay WITHOUT the hover-behind-a-random-gate
    spawns that collapsed to progress-farming on Q1. Overrides
    ``randomise_start``."""

    competition_rail_json: str = ""
    """Reset-ready competition rail with synchronized estimator state,
    post-squash action history, and reconstructed collective actuator state.
    It augments ``rail_json`` and is never used to seed the immutable
    full-track replay buckets."""

    competition_rail_frac: float = 0.0
    """Share of direct rail resets drawn from ``competition_rail_json``."""

    competition_focus_passage_gate: int = 1
    """Passed-gate index whose outgoing leg receives additional reset weight."""

    competition_focus_after_s: float = 0.0
    """Only competition states this many seconds after the focused passage
    receive the additional outgoing-leg weight."""

    competition_focus_weight: float = 1.0
    """Multiplier for focused competition reset states."""

    competition_action_name: str = "control_action"
    """Action term restored from competition action/collective history."""

    replay_buffer_frac: float = 0.0
    """Fraction of resets drawn from the SELF-GENERATED state replay buffer
    (EECS106B-team1's design; their history singles it out as the change that
    "helped a lot"). Every step, surviving upright states are banked into a
    bucket keyed by the gate the drone was flying at, IN THAT GATE'S FRAME. On
    reset this fraction of envs respawns from a uniformly-sampled bucket, so
    every gate the policy can actually REACH gets equal spawn share regardless
    of how rare reaching it is -- an automatic curriculum that tracks the
    policy's own frontier, made of states the current policy demonstrably
    survives. Storing states gate-relative rather than as map positions is what
    lets it coexist with a course that is rebuilt at every reset. Remaining
    resets fall through to the rail / fixed-start path. 0.0 disables."""

    replay_states_per_gate: int = 3000
    """Ring-buffer depth per gate (team1: 50000 // num_gates)."""

    replay_add_prob: float = 0.05
    """Per-step probability that a valid state is banked (team1: 0.05)."""

    replay_bc_floor: float = 0.15
    """Once the policy is competent, the share of replay spawns still drawn
    from the immutable BC demonstration. Never 0: the demo keeps a foothold on
    parts of the course the policy has not yet earned."""

    replay_bc_wean_gates: float = 3.0
    """Competence (mean gates passed per episode, EMA) at which the BC share
    has annealed all the way from 1.0 down to ``replay_bc_floor``. The wean is
    driven by MEASURED competence, not an iteration schedule, so a policy that
    plateaus keeps its demonstrations instead of being cut loose on time."""

    replay_min_gates_to_bank: int = 1
    """Quality bar for banking a SELF-generated state: the episode must
    already have passed this many gates. Without it a flailing policy banks
    its own mediocre-but-upright states, they become spawn points, and the
    buffer trains the policy on its own bad habits."""

    replay_min_upright: float = 0.5
    """Bank only states with body-z world-z above this (team1: uprightness
    > 0.5), so tumbling states never become spawn points."""

    rail_start_pad_frac: float = 0.15
    """Fraction of rail resets that instead use the fixed start pad (tau<=0
    region of the rail), so the race start keeps dense coverage too."""

    rail_uniform_gate_sampling: bool = False
    """Sample rail target gates uniformly instead of sampling rail time.

    This prevents long straight segments from dominating crossing-state
    fine-tuning. Within the selected target-gate segment, samples remain
    uniform over time, preserving the demonstrated approach distribution.
    """

    gate_size: float = 1.5
    """Full gate opening size in meters (axis-aligned bounding box half-width
    used to classify pass vs. miss)."""

    gate_center_z_offset: float = 0.0
    """Vertical offset (m, world +z) from each gate prim's LINK origin to the
    flyable opening center. Gate poses are anchored at the prim origin plus
    this offset — never at the rigid-body COM, whose location depends on the
    asset's mass geometry (the a2rl gate's COM sits ~1.25 m below the opening,
    which steered the policy into the frame). grand_prix gate: 1.36 (origin at
    frame bottom); a2rl gate: 1.25."""

    gate_inner_half_width: float = 0.75
    """Half-width of the inner gate opening in meters (local Y)."""

    gate_inner_half_height: float = 0.75
    """Half-height of the inner gate opening in meters (local Z, above gate origin)."""

    gate_outer_half_width: float = 1.0
    """Half-width of the outer gate frame in meters (local Y)."""

    gate_outer_half_height: float = 1.0
    """Half-height of the outer gate frame in meters (local Z, above gate origin)."""

    target_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
        prim_path="/Visuals/Command/goal_pose"
    )
    """Visualisation marker config for the target gate pose."""

    drone_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
        prim_path="/Visuals/Command/body_pose"
    )
    """Visualisation marker config for the drone body pose."""

    target_visualizer_cfg.markers["frame"].scale = (0.0001, 0.0001, 0.0001)
    drone_visualizer_cfg.markers["frame"].scale = (0.0001, 0.0001, 0.0001)
