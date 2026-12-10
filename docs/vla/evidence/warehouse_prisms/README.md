# Warehouse Night 2 prism course

[Watch the matched runs](videos-30fps/README.md) · [DroneVLN report](dronevln.md) · [Astra report](astra.md) · [Per-flight results](results.csv) · [Overhead scene](verification/world-approach_dog.jpg) · [Tall gate from the cockpit](verification/first-person-gate_1_lower.jpg) · [Wide gate from the cockpit](verification/first-person-gate_2_left.jpg)

The warehouse uses the million-Gaussian step-29999 reconstruction from `warehouse_night_2_3dgut_mcmc_1m`. The dog and dinosaur retain 45,398 and 47,603 Gaussians. Each copy of the supplied prism USD has 32 frame colliders. Gate 1 stands on its narrow end and gate 2 rests on its long side. Each opening is 1.169 m square with a 1.310 m deep frame. The gates share the original PVC material and gate-only light setup. The frame has a visible rear edge, so flying past the front face alone does not complete a passage.

The world origin is the center of the fitted net floor. The reconstruction and three archived camera paths agree on the coordinate transform. The fitted net perimeter has a 0.253 m RMS residual against the image measurements. [Scene configuration](../../../../configs/vla/warehouse_night_2.json) · [Coordinate and lighting checks](verification/scene-audit.json) · [Gate bounds, clearances and light links](verification/gates.json)

## Outcomes

| Measured in the simulator | DroneVLN | Astra |
|---|---:|---:|
| Completed missions | 0/11 | 11/11 |
| Verified passages on the eight gate missions | 0/8 | 8/8 |
| Accepted waypoint sets | 97/134 | 133/139 |
| Median inference latency | 0.22 s | 8.23 s |
| Median per-flight RMS tracking error | 2.01 cm | 1.88 cm |
| Flights stopped for contact or clearance | 2 | 0 |

DroneVLN approached the dog and kept it in view on the approach task, but reached 0.25 m/s during the last second. On the standalone left-opening task it reached the front of the wide prism and stopped before the center plane. The controller rejected 35 obstructed DroneVLN waypoint sets and two that exceeded its motion limit. Both models had centimeter-scale tracking error on the references they flew. The trajectories point to waypoint choice and terminal behavior as the immediate failure modes. This experiment changes the scenery, gate geometry, names and placements together, so it cannot isolate which change caused the difference.

Astra passed all four standalone openings and all four gate-to-landmark starts, including the offset approach and the right opening of the wide gate followed by the dinosaur. Six obstructed waypoint sets occurred on that last mission. Its measured trajectory still satisfied the full gate-exit and final-view criteria. Each start has one rollout per policy.

## Scene verification

One motor-driven reference flight cleared each opening in the requested direction with the full aircraft envelope. The initial reference path through the right opening coasted toward the dog after exiting. Shortening its stopping point by 0.14 m allowed a clean disarm. The final measured crossings and exit times are saved along with the starting views for all eleven missions. [Verified reference passages](verification/control_passages.json) · [Inspection stills and reference paths](verification/)

## Matched flights

The eleven starts cover four single openings, three dog observation tasks, and four gate-to-landmark tasks, including an offset start. The instructions use “gate 1” and “gate 2”. Both backends receive the same instruction, first-person RGB, measured global pose and metric graph. Gate extents follow the training map convention of depth, width and height in the gate frame. The first gate has lower and upper portals, the second has left and right portals from the approach side. [Start poses and time budgets](protocol.json) · [Model input map](scene_graph.json)

DroneVLN uses the Ben 3-epoch checkpoint at step 2,208. Astra uses the Codex backend with model `gpt-6.2-astra` and the calibrated single-frame prompt. Simulation time pauses during inference. The minimum interval between queries is 3.2 simulated seconds for both policies, including after a rejected waypoint. The controller uses the prior comparison's 2× waypoint time scale, 1.2 cm configured hover drift and zero applied wind. These new courses, poses and request timing differ from the earlier nine-start comparison.

A passage requires entering, crossing and clearing the specified opening in order and direction with full-body clearance. A landmark must stay centered, with at least half of its visibility proxy points in view, throughout the last second. Approach also requires closing at least 0.15 m, and an overhead view requires at least 20° elevation. All tasks require a clean end to the duration and a terminal speed at or below 0.12 m/s. The overhead dog start already offers a view of the dog, so it also tests whether the policy maintains that view.

## Video format

Each flight produces two separately reusable feeds. The cockpit shows the full warehouse and the fixed downward-diagonal camera shows the two gates, landmarks, aircraft and floor grid. Both models use the same world camera for each matched start. The right-gate-to-dinosaur pair uses a slightly wider field of view to keep the full aircraft visible when it drifts toward the front edge. Each feed replays the measured 50 Hz pose trace at 30 fps and real simulation speed. Each mission combines its four source files in three ways.

| Video | Left | Right |
|---|---|---|
| 1 | DroneVLN cockpit | DroneVLN world |
| 2 | DroneVLN world | Astra world |
| 3 | Astra cockpit | Astra world |

The encoder verifies the decoded frame count, rate, dimensions and panel order. A shorter flight holds its last frame with a “Flight ended” label in the world comparison. The results file records the lowest image correlation across the first, middle and final inference captures checked for each flight.

## Reproduce from the repository root

Use the project's installed Isaac Sim 5.1 and Isaac Lab 2.3.1 environment, Betaflight SITL and FFmpeg. For fresh model inference, restore the Ben checkpoint, set up its inference runtime and use a signed-in Codex CLI with access to the selected model. [Restore the checkpoint](../../../../checkpoints/ben-3ep/README.md) · [Simulator and inference setup](../../../../README.md)

```bash
git lfs pull --include='assets/gates/pvc/**,assets/splats/**'
study=docs/vla/evidence/warehouse_prisms
"$study/run.sh" setup
"$study/run.sh" stills first-person
"$study/run.sh" stills world
"$study/run.sh" controls
"$study/run.sh" fly codex
"$study/run.sh" fly openvla
"$study/run.sh" render first-person
"$study/run.sh" render world
"$study/run.sh" combine
scripts/run_vla_cpu.sh "$study/results.py"
```

To rebuild the videos from the included measurements, restore the course assets above, then run the following in a fresh checkout. The ZIP includes the measured poses, model camera frames, waypoint replies, controller decisions and run metadata. Complete source videos are reused on subsequent runs.

```bash
study=docs/vla/evidence/warehouse_prisms
git lfs pull --include="$study/flight-evidence.zip"
unzip -q "$study/flight-evidence.zip" -d outputs/waypoint_validation/warehouse_prisms
"$study/run.sh" render first-person
"$study/run.sh" render world
"$study/run.sh" combine
scripts/run_vla_cpu.sh "$study/results.py"
```

The distributed NuRec packages can also be rebuilt from the included Gaussian inputs.

```bash
config=configs/vla/warehouse_night_2.json
scripts/prepare_vla.sh --scene "$config"
scripts/prepare_vla.sh --scene "$config" --objects-only --output assets/splats/warehouse_night_2/runtime/landmarks.usdz
```
