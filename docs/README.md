# Documentation

- [Q2 AIGP dynamics fine-tuning](q2_aigp_finetuning.md)
- [Isaac-to-AIGP zero-shot policy training](isaac_aigp_training.md)

Project guides (moved from the repository root for a cleaner tree). The main entrypoint remains **[`../README.md`](../README.md)**.

| Doc | Purpose |
|-----|---------|
| [`architecture.md`](architecture.md) | Package layout, MDP, Gym IDs, design notes |
| [`infrastructure.md`](infrastructure.md) | Setup, PYTHONPATH, assets, ROS package, CI |
| [`agents.md`](agents.md) | Contributor / agent workflow and conventions |
| [`training_pipeline.md`](training_pipeline.md) | End-to-end training runbook (post-reboot → system-id → Q1 → DR → A2RL → Q2) |
| [`q2_vision_plan.md`](q2_vision_plan.md) | Q2 vision-policy design plan |
| [`q2_fast8_campaign.md`](q2_fast8_campaign.md) | Full Fast8 training campaign, failures, fixes, and stage results |
| [`q2_models_inventory.md`](q2_models_inventory.md) | Every Q2 model lineage, architecture, checkpoint, and measured score |
| [`q2_policy_runs_22s.md`](q2_policy_runs_22s.md) | Validated 22.85 s policy baseline and dense speed-campaign runbook |
| [`isaac_aigp_training.md`](isaac_aigp_training.md) | Zero-shot transfer contract, evidence, curriculum, promotion gates, and AIGP validation runbook |
| [`repo_audit_2026-07-21.md`](repo_audit_2026-07-21.md) | Full repo audit (2026-07-21) |
| [`TODO.md`](TODO.md) | Backlog and audit follow-ups |

Module-specific READMEs stay next to code: [`../drone_racer/rl/README.md`](../drone_racer/rl/README.md), [`../drone_racer/ros/README.md`](../drone_racer/ros/README.md), [`../drone_racer/envs/README.md`](../drone_racer/envs/README.md).
