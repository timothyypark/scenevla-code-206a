# Checkpoints

Checkpoint files are local runtime artifacts. Git ignores every file here except
README files and `.gitignore`, including NPZ actor exports. Existing local weights
are retained; new clones must supply their own checkpoint paths. Calibration NPZ
arrays under `hardware/calibrations/` remain versioned. No Hugging Face upload or
credential setup is required or enabled by this organization.

| File | Use |
| --- | --- |
| `gatenet/gatenet_pilot.onnx` | GateNet used by the learning-free pilot (`scripts/run_pilot_costa_mesa.sh`, [runbook](../docs/pilot_costa_mesa.md)). |
| `q1_policy.npz` | Qualifier 1 PPO actor exported from the 106B project (27-dim obs, 2x256 LayerNorm ReLU, 4 CTBR actions, with plant metadata). Convert with `train/skrl/import_q1_npz.py`; trained on the `dronerace_13gate` loop. |
| `q2_aigp_transfer_best.pt` | Q2 transfer actor referenced by the rsl_rl runner configs and the transfer-contract test. |
| `q2_policies/` | Q2 model_3645 and H7 policies with their own [README](q2_policies/README.md). |

The Isaac players take a checkpoint path directly, for example
`python -m train.skrl.play --task <id> --checkpoint checkpoints/q2_policies/h7_official.pt`.
`make play` is the Betaflight evaluator and takes an exported actor instead.
