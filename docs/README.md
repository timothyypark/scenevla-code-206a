# Documentation

Project guides (moved from the repository root for a cleaner tree). The main entrypoint remains **[`../README.md`](../README.md)**.

| Doc | Purpose |
|-----|---------|
| [`architecture.md`](architecture.md) | Package layout, MDP, Gym IDs, design notes |
| [`infrastructure.md`](infrastructure.md) | Setup, PYTHONPATH, assets, ROS package, CI |
| [`agents.md`](agents.md) | Contributor / agent workflow and conventions |
| [`training_pipeline.md`](training_pipeline.md) | End-to-end training runbook (post-reboot → system-id → Q1 → DR → A2RL → Q2) |
| [`q2_vision_plan.md`](q2_vision_plan.md) | Q2 vision-policy design plan |
| [`repo_audit_2026-07-21.md`](repo_audit_2026-07-21.md) | Full repo audit (2026-07-21) |
| [`TODO.md`](TODO.md) | Backlog and audit follow-ups |

Module-specific READMEs stay next to code: [`../drone_racer/rl/README.md`](../drone_racer/rl/README.md), [`../drone_racer/ros/README.md`](../drone_racer/ros/README.md), [`../drone_racer/envs/README.md`](../drone_racer/envs/README.md).
