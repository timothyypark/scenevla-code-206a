# Training and evaluation

From the repository root, use `uv run --no-project --python "$PYTHON" python -m train --help`.
Each command accepts its own arguments, for example `python -m train betaflight --help`,
`python -m train rsl-rl --task <task> --headless`, or `python -m train skrl --task <task> --headless`.
These commands do not depend on the shell scripts in `scripts/`.

All commands run through the pinned Isaac runtime; see the root README for the
`uv run --no-project --python "$PYTHON"` prefix and `make help` for the short
forms. Trainers write under gitignored `logs/` and `outputs/`.

| Module | Purpose |
| --- | --- |
| `train_betaflight_policy.py` | Episodic PPO on the Costa Mesa course with actual Betaflight in every rollout (`make train`). |
| `evaluate_betaflight_training.py` | Prospective paired evaluation of fixed-budget Betaflight learning. |
| `audit_betaflight_learning.py` | Independently rescore recorded Betaflight transitions and replay actors. |
| `rewards.py` | Per-transition race reward for the Betaflight collector. |
| `eval_pilot.py` | Learning-free pilot: plan a path through every gate, track it, score it (`make pilot`, [runbook](../docs/pilot_costa_mesa.md)). |
| `export_fast8_onnx.py` | Export a trained actor to ONNX for the deployment sim. |
| `bc_relpose.py` | Behavior-clone the flying policy into a relative-pose actor. |
| `rsl_rl/train.py`, `rsl_rl/play.py` | Recurrent (GRU) RSL-RL training and evaluation for the Isaac surrogate tasks (`make sim` plays). |
| `skrl/train.py`, `skrl/play.py` | skrl PPO training and evaluation; `decoupled_ppo.py`, `models_106b.py` and `runner_106b.py` reproduce the 106B actor/critic. |
| `skrl/export_policy_npz.py`, `skrl/import_q1_npz.py` | Convert between skrl checkpoints and the torch-free `.npz` the AI-GP pilot expects. |

Inputs the Betaflight trainer requires (actor, firmware, EEPROM, plant) are
listed in [Betaflight training](../docs/betaflight_policy_training.md).
Detector training lives in the sibling `perception-model-training` repository.
