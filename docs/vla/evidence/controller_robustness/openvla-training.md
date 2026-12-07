# What to change in the next OpenVLA-Mini training run

**First test whether sampling more gate crossings, phase changes and recoveries improves closed-loop completion.** Faster expert transits are worth a separate experiment. On 122 held-out images where the expert moved more than 10 cm in 1.5 s, OpenVLA’s mean endpoint error was 1.57 cm. Holding still would have missed by 20.39 cm. Yet the checkpoint completed only 12 of the 40 full flights. That gap makes recovery after an imperfect action a higher priority than increasing speed across every task. [Matched benchmark](matched-models.md)

## What the checkpoint learned from

The released training split has 40 controller demonstrations for each of the 20 task families. Their lengths differ, so sampling frames gives long tasks more weight. The audit measures net 3D displacement from each training observation to its 1.5 s target. Speed is the magnitude of the instantaneous 3D velocity at the observation. Turning in place counts as zero translation. [Per-family measurements and counts](training-motion.csv)

| Across 800 training flights | Measured value |
| --- | ---: |
| Supervised observations | 127,206 |
| Median / 90th percentile displacement in 1.5 s | 5.25 / 24.27 cm |
| Median / 90th percentile instantaneous speed | 0.033 / 0.165 m/s |
| Windows moving at most 10 cm | 82,897 (65.2%) |
| Windows moving at most 1 cm and turning at most 2° | 29,277 (23.0%) |
| Windows moving more than 20 cm | 18,832 (14.8%) |
| Windows containing a verified gate-plane crossing | 1,446 (1.14%) |
| Windows containing a verified gate exit | 1,438 (1.13%) |

A crossing or exit can appear in several overlapping windows. A window can also contain both events. To reproduce the counts from the release manifest and its original simulator recordings, run:

```bash
scripts/run_vla_cpu.sh docs/vla/evidence/controller_robustness/training_motion.py /tmp/training-motion.csv
```

## Where to spend the next demonstrations

| Priority | Evidence from the existing runs | Proposed change in simulation |
| --- | --- | --- |
| Gate approach, passage and exit | OpenVLA finished 0/12 gate-containing missions. On the two standalone passages the executor accepted all 55 plans, yet neither flight fully cleared the opening. Only 181 of 4,788 standalone gate training windows contain a plane crossing. | Sample the approach, crossing, full exit, and first action toward the next goal separately. Collect expert corrections from lateral, height and heading offsets seen in training-scene rollouts. Include recovery on either side of the gate. |
| Reaching and holding a view | Seven failed flights acquired their final view and then lost it. On both inspect-then-side starts, the model acquired both views in order. | Add examples of braking on approach, correcting overshoot, recentering the target and holding the final heading. Preserve quiet holds and pure yaw. The facing-away dog search passed 2/2 and its demonstrations use rotation in place. |
| Orbit | Orbit supplies 16,912 frames, the most of any family. The policy acquired the initial view on both starts but swept only 8° and 22° within the required radius. | Collect expert corrections from inside and outside the radius and from partial arcs with the target off-center. Sample the entry, ongoing sweep and completion across varied starts. |
| Changes of target and return trips | OpenVLA missed the first dog dwell on both dog-then-dinosaur starts. Only 88 of 5,057 training windows in this family move over 20 cm. For leave-and-return the count is 79 of 9,300. | Sample arrival, dwell, departure, transit and second arrival separately. Test short observation/action history as a separate change if the same location needs different actions before and after a visit. |

Before collecting at scale, compare the training renderer and inference camera at identical simulated poses, including pitch, crop and resize. In a 12-start input-swap check, replacing the training image with the first live image at the same **pose input** changed the predicted 1.5 s offset by a median of 13.25 cm. The images included a viewpoint change during initial hover, so the experiment cannot isolate rendering as the cause. Use the actual inference camera pipeline for new recovery demonstrations. An expert can label corrective actions at states the learned policy visits in training scenes. [Input-swap measurements](README.md#sensitivity-to-the-first-camera-observation) · [Ross et al., dataset aggregation for imitation learning](https://proceedings.mlr.press/v15/ross11a.html)

## How to test faster motion

Keep the current checkpoint as a reference. First retrain with samples balanced by mission phase using the existing demonstrations. Next add expert recovery demonstrations. Then vary only transit speed in a matched training run, with genuine controller flights at several speeds. Compute targets from achieved future poses at the existing 0.5, 1.0 and 1.5 s horizons. Preserve dwell duration, braking examples, camera cadence and the executor settings so a change in timing has an interpretable result.

Hold the number of training samples, optimization steps, model inputs and evaluation criteria fixed across runs. Report full mission success per family alongside gate exits, completed phases, lost final views, contact and offline error on moving frames. Use the current 40 starts for regression checks, then confirm the selected change on fresh held-out starts. With two starts per family on one layout, the observed failures guide what to test and leave the size of any improvement open.
