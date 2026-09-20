# Local policy checkpoints (optional)

Put downloaded or self-trained weight files here if you like a stable path, for example:

- `checkpoints/my_run/agent_50000.pt`

Then run play or resume training with an absolute or repo-relative path:

```bash
python drone_racer/training/skrl/play.py \
  --task Isaac-Drone-Racer-A2RL-full-Play-v5 \
  --checkpoint checkpoints/my_run/agent_50000.pt \
  --num_envs 1
```

Or use `make play CHECKPOINT=checkpoints/my_run/agent_50000.pt` from the repository root.

Training runs still write under `logs/skrl/drone_racer/...` by default (see `drone_racer/envs/agents/skrl_cfg.yaml`). Copy or symlink a `best_agent.pt` / `agent_*.pt` into this folder if you want it separate from dated log trees.

## Pretrained (Nucleus / Isaac Lab)

For tasks that publish a pretrained skrl checkpoint, use `--use_pretrained_checkpoint` on `drone_racer/training/skrl/play.py` instead of `--checkpoint`. If none is published for that task ID, the script prints a short message and exits.

Large files in this directory are ignored by git (see `.gitignore` next to this file).

## Ported 106B / Q1 policy

- `q1_policy.npz` — the successful AI-GP Qualifier 1 PPO actor exported from
  the 106B project (`106B-Final-Project`, branch `aigrand`,
  `scripts/export_policy_npz.py` in that repo): 27-dim obs → 2×256 LayerNorm ReLU → 4
  CTBR actions, with plant metadata (`meta_rate_poles`, `meta_rate_acc_caps`,
  `meta_clip_actions`, `meta_spawn_z_down`).
- Convert to a skrl checkpoint with `drone_racer/training/skrl/import_q1_npz.py`; play or
  warm-start on the `Isaac-Drone-Racer-Q1-106B-*-v7` tasks.
