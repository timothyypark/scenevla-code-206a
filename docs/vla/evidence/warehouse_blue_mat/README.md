# Warehouse Night 2 blue-mat starts

[All 77 videos](videos-30fps/README.md) · [Launch map](verification/launch-map.png) · [Overhead launch view](verification/world-approach_dog.jpg) · [First-person gate approach](verification/first-person-gate_1_lower.jpg)

[DroneVLN report](dronevln.md) · [Astra report](astra.md) · [Per-flight results](results.csv) · [Raw flight evidence](flight-evidence.zip) · [Previous starts](../warehouse_photo_layout/README.md)

## Results from the mat

| Backend | Dog observation | Gate only | Gate then animal | All missions | Requested gate exits | Previous starts, missions / exits |
|---|---:|---:|---:|---:|---:|---:|
| Astra | 2/3 | 2/4 | 1/4 | 5/11 | 3/8 | 10/11 · 8/8 |
| DroneVLN | 1/3 | 0/4 | 0/4 | 1/11 | 0/8 | 1/11 · 0/8 |

Astra completed the dog approach and turn-to-find, both single wide-gate openings, and the wide-right passage followed by a dinosaur view. It missed all five tall-gate missions. On the standalone lower-opening flight the controller rejected all eleven proposed paths as obstructed. The reference aircraft cleared that opening from the same start in 28.8 simulated seconds. Across all missions the controller accepted 56 of Astra's 139 waypoint sets. Its median wall-clock response time was 7.48 s.

DroneVLN completed the dog approach. Its single success from the previous starts had been the elevated dog observation. It recorded zero full gate passages from either set of starts. The controller accepted 115 of 125 DroneVLN waypoint sets from the mat, with a median response time of 0.218 s. Three flights triggered a contact or clearance stop. Each backend flew once per start and simulation time froze during every model request.

## Launch positions

Ten missions start above warehouse XY **(−0.06, −1.54) m**. The offset lower-gate-to-dog mission starts above **(−0.42, −1.50) m**. Both aircraft start hovering. The initial altitude, heading, camera pitch, seed, instruction and time budget are inherited per mission from the preceding photographic layout. Both backends use the same scene and controller. The scene graph and its release hashes match the previous benchmark. The mat footprint is an annotation on the launch map. The camera feeds render the existing scene assets.

IMG_4394 shows the mat in front of the gates. Its near edge is cropped. Eight corresponding gate-floor points across IMG_4387, IMG_4391 and IMG_4396 register IMG_4394 to warehouse coordinates with a fitted RMS residual of 4.1 cm. The independent registered side view IMG_4406 shows the near edge. Three frontal views locate the distinctive mark on the mat near (−0.06, −0.99) m. The standard launch sits 55 cm toward the camera from this mark to give a straight, clear approach to each gate staging point. The standard and offset launch centers sit about 20 and 22 cm inside the visible side-view polygon. These are estimates from photos. [Image coordinates and side camera](verification/mat-observations.json) · [Registration and time budgets](verification/launch-audit.json)

## Feasibility and video checks

The preflight checks verify a swept airframe route for each gate and a reachable final camera view for animal tasks. A recorded reference follows each of the four gate approaches from the mat using the same simulated aircraft and firmware. The eleven offline reference tracks also fit the original budgets with a one-second settle. Each backend receives the camera image, scene graph, pose and instruction at inference time. The preflight tracks are used only for verification. [Route geometry](verification/task_routes.json) · [Measured reference gate exits](verification/control_passages.json) · [Mission starts and settings](protocol.json)

Each task has four individually labeled 30 fps source feeds and three side-by-side videos assembled from those feeds. The world camera shows both gates, the dog, dinosaur and aircraft above a gridded floor. The first-person camera shows the full warehouse. The comparison holds and labels the shorter flight's final frame. Automated checks verify initial positions from the measured traces, frozen simulation timestamps during inference, full airframe visibility in the overhead view, video frame counts, panel contents and agreement between first-person replay frames and the original model images. [Flight checks](verification/flight_checks.json)

## Reproduction

Use the existing [simulator and checkpoint setup](../warehouse_prisms/README.md#reproduce-from-the-repository-root) from the repository root. The reference measurements in this directory are sufficient to reproduce the two launch coordinates without the private photo folder.

```bash
export WAREHOUSE_COURSE=warehouse_blue_mat
study=docs/vla/evidence/$WAREHOUSE_COURSE
shared=docs/vla/evidence/warehouse_photo_layout
git lfs pull --include='assets/gates/pvc/**,assets/splats/**'
"$study/run.sh" setup
scripts/run_vla_cpu.sh "$shared/check_routes.py"
scripts/run_vla_cpu.sh "$study/check_starts.py"
"$study/run.sh" stills first-person
"$study/run.sh" stills world
"$study/run.sh" controls
"$shared/batch.sh"
```

To replay archived flights, restore the scene assets, extract the evidence, and render into a checkout without the published MP4s. The source renderer reuses existing files.

```bash
export WAREHOUSE_COURSE=warehouse_blue_mat
study=docs/vla/evidence/$WAREHOUSE_COURSE
git lfs pull --include="$study/flight-evidence.zip"
unzip -q "$study/flight-evidence.zip" -d "outputs/waypoint_validation/$WAREHOUSE_COURSE"
"$study/run.sh" render first-person
"$study/run.sh" render world
"$study/run.sh" combine
"$study/run.sh" results
```
