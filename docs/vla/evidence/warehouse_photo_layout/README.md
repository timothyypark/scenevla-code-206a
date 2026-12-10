# Warehouse Night 2 photographic layout

[All 30 fps videos and individual feeds](videos-30fps/README.md) · [DroneVLN results](dronevln.md) · [Astra results](astra.md) · [Per-flight measurements](results.csv) · [Overhead inspection](verification/world-approach_dog.jpg)

## Matched flight results

Each backend flew once from each of eleven starts. Eight missions required a directed passage through both ends of a specified gate opening. Four of those also required framing an animal after exiting.

| Backend | Dog observation | Gate only | Gate then animal | All missions | Full gate exits |
|---|---:|---:|---:|---:|---:|
| Astra | 3/3 | 4/4 | 3/4 | 10/11 | 8/8 |
| DroneVLN | 1/3 | 0/4 | 0/4 | 1/11 | 0/8 |

Astra cleared the upper tall gate on the way to the dinosaur, then triggered a contact or clearance stop 26.44 seconds into the mission before settling into the requested view. DroneVLN succeeded at observing the dog from above. Six of its eight gate runs reached the time limit without completing the passage, and two ended at a contact or clearance stop. The controller accepted 130 of 131 Astra waypoint sets and 116 of 126 DroneVLN sets. Median position-tracking RMS across flights was 1.7 cm and 1.9 cm respectively. The small tracking errors and the incomplete crossings point to waypoint selection as the first place to investigate. Median response times were 8.48 s and 0.22 s respectively, with simulation time paused during inference.

## Placement

From the photographed approach direction, the wide gate lies on the left and the tall gate on the right. The dinosaur is behind the wide gate and the dog is behind the tall gate. Both face the approach side. The configuration reuses the previous warehouse Gaussian data, world transform, net, gate USD, materials, lighting, object scales, dog and dinosaur reconstructions. Only the four assets’ positions and headings change. The [configuration audit](verification/placement_audit.json) checks the source hashes, Gaussian counts, shared environment transform and scene parameters. Presentation cameras and mission starting poses are selected independently of the model inputs.

[Overhead placement comparison](verification/placement-plan.png)

The reference folder contains 31 photos. Three wide views, IMG_4387, IMG_4391 and IMG_4396, supplied the floor measurements. SuperPoint and LightGlue matched background details against every fourth registered source frame in the warehouse reconstruction. A radial-camera pose fit used 135, 180 and 349 inlier correspondences respectively, with median reprojection errors of 1.7–1.9 pixels at 1,000-pixel image width. The saved [camera fits and annotated floor pixels](verification/reference_views.json) let the placement check run without the original photos. The photographs include other objects, such as shelving atop the gate frames. The simulator uses the two supplied open prisms for the gate geometry.

| Asset | Photo estimate (x, y), m | Simulator (x, y), m | Simulator heading |
|---|---:|---:|---:|
| Tall gate | (1.45, 0.39) | (1.40, −0.65) | −3° |
| Wide gate | (−1.21, 0.85) | (−1.15, −0.51) | 21° |
| Dog | (1.64, 2.94) | (1.60, 1.79) | −53° |
| Dinosaur | (−0.35, 2.72) | (−0.40, 1.73) | 215° |

The simulated rear boundary is at y = 2.48 m. Placing the animal centers at their estimated photo coordinates would put them outside it. Moving the arrangement 0.99–1.36 m toward the approach side leaves flight and stopping room. The wide gate needs the largest adjustment for clearance at the fixed default spawn. All four lateral positions agree with the photo estimates within 7 cm. The gate angles measured in the images are −2.6° and 20.6°. The animal headings are visual estimates. The original warehouse floor calibration has a perimeter-fit RMS error of 0.25 m.

## Flight and video verification

Each model flies the same eleven starts with the same scene graph. The gate starts follow the measured passage normals. One start is offset sideways, and the dog tasks use a near-level approach, an elevated viewpoint and a turn from an initially hidden target. The [protocol](protocol.json) records every instruction, position, camera pitch, seed and time limit. The [scene graph](scene_graph.json) contains oriented gate dimensions and portal centers in the warehouse world frame.

The preflight checks use swept full-airframe clearance, directed passages through both ends of each prism, and line-of-sight checks for observation targets. Four motor-driven reference flights test the actual gates. Each of the eleven tasks also has a clear geometric route to its required exit or viewing pose. These reference routes are separate from policy inference. [Measured passages](verification/control_passages.json) · [Geometric routes](verification/task_routes.json) · [Preflight camera views](verification/)

Every flight has a full-warehouse first-person feed and a fixed downward-diagonal view with a floor grid, both gates, the dog, dinosaur and aircraft. Each matched start has three composites: DroneVLN cockpit/world, DroneVLN world/Astra world, and Astra cockpit/world. The four source feeds are reused for those composites. The checks decode every movie, verify its frame count and 30 fps rate, compare the panel contents, and compare three cockpit frames per flight with the actual model exposures. The shorter run holds its final frame with an end label. [Measured flight archive](flight-evidence.zip)

## Reproduction

From the repository root, use the existing [simulator and model setup](../warehouse_prisms/README.md#reproduce-from-the-repository-root), a signed-in Codex CLI with access to GPT-6.2 Astra, and the [Ben-3ep checkpoint](../../../../checkpoints/ben-3ep/README.md).

```bash
git lfs pull --include='assets/gates/pvc/**,assets/splats/**'
study=docs/vla/evidence/warehouse_photo_layout
"$study/run.sh" setup
scripts/run_vla_cpu.sh "$study/check_placement.py"
"$study/run.sh" stills first-person
"$study/run.sh" stills world
"$study/run.sh" controls
"$study/batch.sh"
```

The batch verifies the routes, runs two independent Astra processes on separate firmware ports, then runs DroneVLN. It checks the measured trajectories before rendering. On a smaller workstation, run `"$study/run.sh" fly codex` followed by `"$study/run.sh" fly openvla` serially before invoking the batch to finish the remaining stages.

To replay the published measurements without rerunning inference, restore the course assets above and then use:

```bash
study=docs/vla/evidence/warehouse_photo_layout
git lfs pull --include="$study/flight-evidence.zip"
unzip -q "$study/flight-evidence.zip" -d outputs/waypoint_validation/warehouse_photo_layout
"$study/run.sh" render first-person
"$study/run.sh" render world
"$study/run.sh" combine
"$study/run.sh" results
```

To rebuild the two NuRec packages from the same Gaussian sources:

```bash
config=configs/vla/warehouse_night_2_photo.json
scripts/prepare_vla.sh --scene "$config"
scripts/prepare_vla.sh --scene "$config" --objects-only --output assets/splats/warehouse_night_2/runtime/photo_layout/landmarks.usdz
```
