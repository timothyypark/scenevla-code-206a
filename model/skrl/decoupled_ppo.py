# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""106B-faithful PPO: separate actor/critic optimizers + grad-clips, policy-loss x action_dim.

skrl's stock PPO (with separate networks) uses ONE Adam over chain(policy, value)
and a SINGLE combined grad-norm clip, so the large 4x512 critic dominates the
clip and starves the actor gradient. It also does NOT scale the policy loss by
the action dimension. The 106B trainer (omni_drones/learning/ppo/ppo.py) that
produced the winning Q1 policy instead:
  * used two optimizers (actor lr 3e-4, critic lr 2e-4),
  * clipped actor and critic gradients SEPARATELY to grad_norm_clip each,
  * multiplied the policy surrogate loss by action_dim (=4).

This subclass reproduces exactly that. Everything else (GAE, ratio clip, value
clip, KL, preprocessors) is inherited unchanged. Resolved via Runner106B, which
maps the "PPO" agent class to this subclass.
"""

from __future__ import annotations

import itertools

import torch
import torch.nn as nn
import torch.nn.functional as F
from skrl import config
from skrl.agents.torch.ppo import PPO
from skrl.resources.schedulers.torch import KLAdaptiveLR

_VALUE_LR_DEFAULT = 2.0e-4  # 106B critic lr (actor lr comes from cfg["learning_rate"] = 3e-4)


class DecoupledActorCriticPPO(PPO):
    """PPO with 106B-style separate optimizers/grad-clips and action_dim policy scaling."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._policy_lr = self._learning_rate
        self._value_lr = float(self.cfg.get("value_learning_rate", _VALUE_LR_DEFAULT))
        try:
            self._action_dim = int(self.action_space.shape[-1])
        except Exception:
            self._action_dim = 1
        self._separate_opt = False
        # Critic warm-up: freeze the actor for the first N updates so a
        # freshly-initialized value net (e.g. warm-starting from the npz-
        # imported q1_policy, which carries NO critic) can learn meaningful
        # values before its garbage advantages wreck the pretrained actor
        # (observed: warm-start gate_passed 0.118 -> 0.039 within 9k steps).
        self._critic_warmup_updates = int(self.cfg.get("critic_warmup_updates", 0))
        self._updates_done = 0

    def init(self, trainer_cfg=None) -> None:
        super().init(trainer_cfg)
        # Replace the single shared optimizer with separate actor/critic ones.
        if self.policy is not None and self.value is not None and self.policy is not self.value:
            self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=self._policy_lr)
            self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=self._value_lr)
            self.checkpoint_modules["policy_optimizer"] = self.policy_optimizer
            self.checkpoint_modules["value_optimizer"] = self.value_optimizer
            self._separate_opt = True

    def _update(self, timestep: int, timesteps: int) -> None:
        if not self._separate_opt:
            return super()._update(timestep, timesteps)

        def compute_gae(rewards, dones, values, next_values, discount_factor=0.99, lambda_coefficient=0.95):
            advantage = 0
            advantages = torch.zeros_like(rewards)
            not_dones = dones.logical_not()
            memory_size = rewards.shape[0]
            for i in reversed(range(memory_size)):
                next_values = values[i + 1] if i < memory_size - 1 else last_values
                advantage = (
                    rewards[i] - values[i]
                    + discount_factor * not_dones[i] * (next_values + lambda_coefficient * advantage)
                )
                advantages[i] = advantage
            returns = advantages + values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            return returns, advantages

        with torch.no_grad(), torch.autocast(device_type=self._device_type, enabled=self._mixed_precision):
            self.value.train(False)
            last_values, _, _ = self.value.act(
                {"states": self._state_preprocessor(self._current_next_states.float())}, role="value"
            )
            self.value.train(True)
            last_values = self._value_preprocessor(last_values, inverse=True)

        values = self.memory.get_tensor_by_name("values")
        returns, advantages = compute_gae(
            rewards=self.memory.get_tensor_by_name("rewards"),
            dones=self.memory.get_tensor_by_name("terminated") | self.memory.get_tensor_by_name("truncated"),
            values=values,
            next_values=last_values,
            discount_factor=self._discount_factor,
            lambda_coefficient=self._lambda,
        )
        self.memory.set_tensor_by_name("values", self._value_preprocessor(values, train=True))
        self.memory.set_tensor_by_name("returns", self._value_preprocessor(returns, train=True))
        self.memory.set_tensor_by_name("advantages", advantages)

        sampled_batches = self.memory.sample_all(names=self._tensors_names, mini_batches=self._mini_batches)
        cumulative_policy_loss = 0
        cumulative_entropy_loss = 0
        cumulative_value_loss = 0

        for epoch in range(self._learning_epochs):
            kl_divergences = []
            for (
                sampled_states, sampled_actions, sampled_log_prob,
                sampled_values, sampled_returns, sampled_advantages,
            ) in sampled_batches:
                with torch.autocast(device_type=self._device_type, enabled=self._mixed_precision):
                    sampled_states = self._state_preprocessor(sampled_states, train=not epoch)
                    _, next_log_prob, _ = self.policy.act(
                        {"states": sampled_states, "taken_actions": sampled_actions}, role="policy"
                    )
                    with torch.no_grad():
                        ratio = next_log_prob - sampled_log_prob
                        kl_divergence = ((torch.exp(ratio) - 1) - ratio).mean()
                        kl_divergences.append(kl_divergence)
                    if self._kl_threshold and kl_divergence > self._kl_threshold:
                        break

                    if self._entropy_loss_scale:
                        entropy_loss = -self._entropy_loss_scale * self.policy.get_entropy(role="policy").mean()
                    else:
                        entropy_loss = 0

                    ratio = torch.exp(next_log_prob - sampled_log_prob)
                    surrogate = sampled_advantages * ratio
                    surrogate_clipped = sampled_advantages * torch.clip(
                        ratio, 1.0 - self._ratio_clip, 1.0 + self._ratio_clip
                    )
                    # 106B: policy loss scaled by the action dimension.
                    policy_loss = -self._action_dim * torch.min(surrogate, surrogate_clipped).mean()

                    predicted_values, _, _ = self.value.act({"states": sampled_states}, role="value")
                    if self._clip_predicted_values:
                        predicted_values = sampled_values + torch.clip(
                            predicted_values - sampled_values, min=-self._value_clip, max=self._value_clip
                        )
                    value_loss = self._value_loss_scale * F.mse_loss(sampled_returns, predicted_values)

                # 106B: separate optimizers + separate grad-norm clips (actor not
                # starved by the critic's larger gradient). During critic warm-up
                # only the value net trains; the (pretrained) actor is frozen.
                warmup = self._updates_done < self._critic_warmup_updates
                self.policy_optimizer.zero_grad()
                self.value_optimizer.zero_grad()
                loss = value_loss if warmup else policy_loss + entropy_loss + value_loss
                self.scaler.scale(loss).backward()

                if config.torch.is_distributed:
                    self.policy.reduce_parameters()
                    if self.policy is not self.value:
                        self.value.reduce_parameters()

                if self._grad_norm_clip > 0:
                    if not warmup:
                        self.scaler.unscale_(self.policy_optimizer)
                        nn.utils.clip_grad_norm_(self.policy.parameters(), self._grad_norm_clip)
                    self.scaler.unscale_(self.value_optimizer)
                    nn.utils.clip_grad_norm_(self.value.parameters(), self._grad_norm_clip)

                if not warmup:
                    self.scaler.step(self.policy_optimizer)
                self.scaler.step(self.value_optimizer)
                self.scaler.update()

                cumulative_policy_loss += policy_loss.item()
                cumulative_value_loss += value_loss.item()
                if self._entropy_loss_scale:
                    cumulative_entropy_loss += entropy_loss.item()

            if self._learning_rate_scheduler:
                if isinstance(self.scheduler, KLAdaptiveLR):
                    kl = torch.tensor(kl_divergences, device=self.device).mean()
                    if config.torch.is_distributed:
                        torch.distributed.all_reduce(kl, op=torch.distributed.ReduceOp.SUM)
                        kl /= config.torch.world_size
                    self.scheduler.step(kl.item())
                else:
                    self.scheduler.step()

        self._updates_done += 1

        # track data
        n = self._learning_epochs * self._mini_batches
        self.track_data("Loss / Policy loss", cumulative_policy_loss / n)
        self.track_data("Loss / Value loss", cumulative_value_loss / n)
        if self._entropy_loss_scale:
            self.track_data("Loss / Entropy loss", cumulative_entropy_loss / n)
        self.track_data("Policy / Standard deviation", self.policy.distribution(role="policy").stddev.mean().item())
