# Native plant override integration handoff

The campaign now preserves the causal excitation center while applying the
human38 native uncertainty ranges without double-counting lag:

- poles: `122.0/119.6/42.9 1/s`;
- latency endpoint: `3/3/2/3` 100 Hz control steps;
- gain DR endpoint: roll `0.88545–1.04055`, pitch `0.96448–1.04605`, yaw
  `0.89030–1.05953`;
- thrust-authority DR endpoint: `0.91498–1.11388`;
- deployment wire contract: `(-,+,+)`, recorded only at the AIGP boundary and
  not injected into Isaac physical body-rate axes.

Positive latency stages use `ceil(alpha * endpoint)`, so alpha `0.125` is
`1/1/1/1`, not the previous accidental zero-delay plant. Alpha `0.25` is also
`1/1/1/1`; the endpoint remains `3/3/2/3`. Pole dynamics remain causal and
fast; the slower human closed-loop ARX fit is not combined with explicit
transport delay.

Every training stage is split into at most 25-iteration chunks (16 at alpha
`0.125`). Each chunk gets a unique run name and deterministic 64-attempt
candidate evaluation. Any completion, collision, floor, or action-violation
regression rolls back immediately and prevents later stages.
Each accepted boundary becomes the next weights-only checkpoint; this
deliberately resets optimizer state at the safety boundary instead of allowing
unobserved updates beyond a rejected checkpoint.

After resource release, PPO's exact command is:

```text
uv run --no-project vendor/env_isaaclab5/bin/python \
  scripts/campaign_plant_morph.py \
  --checkpoint checkpoints/q2_aigp_transfer_best.pt \
  --num-envs 2048 --eval-attempts 64 --start-alpha 0.125
```

Do not run this while the runtime/GPU coordination lock is active. The current
alpha-0.25 model 25 remains rejected and is not the checkpoint argument.
