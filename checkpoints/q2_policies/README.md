# Q2 policies: model_3645 (19 s) and H7 (15 s)

Two PPO policies (rsl_rl) for the AI Grand Prix Qualifier 2 course (17 gates), with the live-perception code needed
to evaluate them. Both map the same 33 inputs to 4 outputs at 100 Hz: gravity direction, body rates and body velocity
(9), the target gate's four image corners with visibility (12), and the next gate's corners (12) -> collective thrust
and three body rates. Actor 4x512 ReLU; the critic observes privileged state and is not needed to fly.

| file | policy | evaluation task | result, 128 pad starts |
|---|---|---|---|
| `model_3645_4x512.pt` | model_3645, the Q2 foundation policy (3x512 actor widened to 4x512) | `Isaac-Drone-Racer-Q2-LivePerception-Play-v1` (85c5605 plant) | 100% completion, best lap 19.27 s |
| `h7_official.pt` | H7, fine-tuned from model_3645 | `Isaac-Drone-Racer-Q2-LiveCompOfficial-Play-v1` (competition plant, official gate livery) | 83.6% completion, 15.4 of 17 gates, best lap 15.16 s |

## What "live perception" means in these tasks

- The simulator renders the FPV camera (640x360, 20 deg tilt) and the YOLO gate detector (`yolo26n-pose-gate.pt`) runs
  on it at 30 Hz. Detections are associated to gates as the deploy stack does (global assignment over unpassed gates,
  ratio gate 0.35, 0.1 s hold). The associated corners are the TARGET gate input.
- When the target is not detected, and always for the NEXT gate, corners are projected from the course map through
  the drone's pose estimate. In the results above that pose is exact (`vio_vel_sigma_mps=0.0`).
- Gravity, body rates and velocity are simulator values. Training adds Gaussian noise (0.05 / 0.3 / 0.8); the
  evaluations above ran with it off (`eval_pad_start.py` default; pass `--noise` to keep it).
- The detector weights are not in this branch: `MODEL_PATH` in `drone_racer/envs/q2_live_perception.py` points at
  `aigp-q2-grantdev/models/yolo26n-pose-gate.pt`.

## Reproduce the numbers

```bash
python scripts/eval_pad_start.py --task Isaac-Drone-Racer-Q2-LivePerception-Play-v1 \
  --checkpoint checkpoints/q2_policies/model_3645_4x512.pt --enable_cameras --num_envs 128 --seed 1 --headless \
  env.observations.policy.gate_uv.params.vio_vel_sigma_mps=0.0
python scripts/eval_pad_start.py --task Isaac-Drone-Racer-Q2-LiveCompOfficial-Play-v1 \
  --checkpoint checkpoints/q2_policies/h7_official.pt --enable_cameras --num_envs 128 --seed 1 --headless \
  env.observations.policy.gate_uv.params.vio_vel_sigma_mps=0.0
```

## How H7 was trained (all PPO, warm-started with `--weights-only`)

Fine-tuning recipe throughout: learning rate 3e-4 with KL-adaptive schedule (desired KL 0.008), clip 0.15, entropy 0,
action std scaled to about 0.03 (`scripts/scale_action_std.py`), 2048 envs headless or 48 envs with cameras.

1. `model_3645_4x512` -> std x0.25.
2. H2 / H3: competition-plant blend curriculum on `Isaac-Drone-Racer-Q2-Plant-Morph-Play-v1`, airspeed-thrust w_max
   0.3 / 0.2 / 0.1 with drag 0.0375 / 0.035 / 0.033 (500 iterations each), then the full competition plant.
3. H4: the competition plant, 2000 more iterations.
4. H5: live camera + detector in the loop on the competition plant (`Isaac-Drone-Racer-Q2-LiveComp-v1`, mined gate skin).
5. H7: 800 iterations live on the official gate livery (`Isaac-Drone-Racer-Q2-LiveCompOfficial-Play-v1`, replay
   buffer 0.5, exact pose).

## Known limits

- With the measured visual-inertial velocity drift applied to the map projections (`vio_vel_sigma_mps=0.26`), H7 falls
  to about 3% completion. The policies have not been trained or evaluated with estimated velocity in their own input.
- Not yet flown through the deploy stack or the competition simulator.
