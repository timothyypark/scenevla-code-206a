# DroneVLN technical dossier

[Editorial plan](README.md) · [Media plan](media.md) · [Paired score and video index](matched-runs.csv)

This document is a source bank for the report and a subsequent course mapping. It follows the chain from a photographed space to a scored flight. It includes discarded approaches, partial results and negative controls because they explain the design. Evidence is drawn from the project at `4bae68b`. Workstation-only sources are labeled. Short IDs identify passages the next author can cite without copying this whole document into the website.

| Question | Units |
|---|---|
| What is the project and whose work does it use? | [T01](#t01-purpose-and-criteria), [T02](#t02-the-physical-and-software-boundaries) |
| How does a scene become an action? | [T03](#t03-scene-construction), [T04](#t04-observations-and-the-scene-graph), [T05](#t05-from-a-sentence-to-a-world-reference) |
| How does the aircraft follow a plan? | [T06](#t06-control-and-trajectory-checking), [T07](#t07-two-clocks-and-realistic-hover) |
| How were the demonstrations and models made? | [T08](#t08-from-camera-paths-to-flown-demonstrations), [T09](#t09-what-the-pilot-changed), [T10](#t10-training-data-and-checkpoint-lineage) |
| How were the comparisons designed and scored? | [T11](#t11-early-tests-and-prompt-experiments), [T12](#t12-the-warehouse-experiments), [T13](#t13-what-the-matched-flights-show) |
| What should be claimed, tested next and released? | [T14](#t14-interpretation-and-next-tests), [T15](#t15-evidence-and-reproduction-guide) |

## T01 Purpose and criteria

Imagine asking an indoor drone to fly through the upper opening, then stop where you can see a particular object. The word “upper” chooses a route. “Through” requires the whole aircraft to exit. “Look at” specifies a camera viewpoint rather than a point of contact. The final image alone cannot tell you whether the drone followed the route. This motivates a system that records what happened before, during and after the photograph.

**Project question.** Given an onboard camera, an instruction, a known metric scene and the current global pose, can a learned policy produce short waypoint sequences that a flight controller can execute repeatedly to finish the instruction? How do a task-specific model and a general multimodal model differ on the same starts?

**Engineering contribution to explain.** The repository connects scene preparation, human input, synthetic demonstration generation, labeling, dataset export, model adapters, a shared flight loop, task scoring and evidence replay. That connection makes it possible to trace a miss in a video back to an exposure, a proposed motion, a rejection or an executed trajectory. Confirm which subsystems were developed for the class and which already existed.

| Criterion | Operational check | What the evidence supports |
|---|---|---|
| Ground a command in a map | Named gates and portals, consistent units and frames, appropriate starting view | Both adapters accept common semantic inputs. Wrong gate selections still occur. |
| Execute feasible motion | Validate the interpolated path and track it through a motor-driven simulation | Typical tracking errors are centimeters on the active references. A rejected plan can preserve a safe but unproductive hold. |
| Complete the entire task | Score direction, full exit, ordered views, speed, clearance and duration | Success varies sharply by model, task and start. Detailed results appear in T13. |
| Produce useful demonstrations | Check actual future poses, frame timestamps, clearance, visibility, coverage and release splits | Faster transits and fewer pauses in recorded exemplars. Remaining gaps to human flight are measurable. |
| Compare policies fairly | Share course, start, controller, scene information and scorer within a pair | Matched inputs at the start, different backend encodings and different later observations. |
| Make results inspectable | Save policy evidence and replay achieved poses from two cameras | Four galleries allow a reviewer to compare 42 pairs. See [media](media.md). |
| Operate efficiently and robustly | Measure wall-time latency and test changes in starting geometry | Large latency gap and sensitivity to the launch position. Live onboard operation and physical endurance remain open. |

**Possible applications.** An operator could request a specific inspection view in a previously mapped warehouse, review an inventory aisle from two angles, or rehearse inspection routes in a digital model. These are motivations. Dynamic people, stale maps, onboard compute, localization failures, lighting shifts and safe field operation would require additional work. The task here is deliberately bounded to fixed objects and recorded simulator conditions.

## T02 The physical and software boundaries

### What is connected

| Layer | Concrete component | Role and attribution |
|---|---|---|
| Physical input | RadioMaster Zorro USB transmitter, calibrated sticks and switches | Ben flew the accepted simulator demonstrations using Betaflight Angle mode. Confirm publication credit and photographs. |
| Compute and display | Linux workstation, GPU rendering, camera display and local inference runtime | Identify the actual host, GPU, display and cabling from the team before adding a parts list or performance comparison across machines. |
| Plant reference | Neros Archer B2 measurements and calibration supplied by Alex | A source for simulator parameters. A CAD drawing, aircraft photograph or physical flight log must have separate provenance. |
| Simulator | Isaac Sim 5.1, Isaac Lab 2.3.1, PhysX, USD gates and a Gaussian-splat scene | Produces a rigid-body state, contacts and synthetic camera imagery. Some numeric tests omit the rendered scene. |
| Flight software | Upstream AI-GP geometric controller and RC mapping, Betaflight 4.4.3 SITL, private clocked build | In the policy trials the firmware runs on the host and drives the simulated plant. The synthetic recording pipeline has a different rate servo. |
| Model software | Scene-conditioned OpenVLA-Mini fork, Codex CLI, optional API adapter and recorded fixtures | Separate upstream models and accounts from integration work in this repository. |
| Evidence | Timestamped poses, instructions, RGB, requests, responses, decisions, validation and playback | Enables independent inspection of what was requested, executed and scored. |

### Three kinds of evidence that look similar on screen

1. **Human simulator flight.** A physical controller supplies input. The display shows the simulated camera. The [HID adapter](../../../drone_vla/hid_teleop.py) handles calibration, channel mapping and disconnect behavior. The [pilot guide](../pilot_compatibility.md) documents Mode 2 axes, firmware readback, HUD and switch handling. The HUD stays outside training RGB. Manual, keyboard and external RC sources must have clear ownership. Earlier [compatibility tests](../pilot_compatibility_validation.md) recorded performance and human-acceptance limitations. Later accepted pilot clips establish useful demonstrations but do not by themselves close every earlier acceptance item.
2. **Synthetic controller demonstration.** A scripted mission generates a reference. A controller, simulated rate servo and motor-driven body produce achieved positions under collection limits. Those measured positions and images supply labels. This is the source of the two main training releases.
3. **Autonomous simulator evaluation.** A model proposes the next waypoints from its own observations. A controller, RC mapping and clocked Betaflight SITL drive the simulation. Flights can miss, stop for clearance or time out. The scorer reads the flight that actually occurred. Free-camera films constitute a fourth, purely illustrative category.

### What the dynamics parameters mean

Use the physical section of [Alex's Archer B2 calibration](../../../hardware/archer_b2.yaml). The measured mass is 1.625 kg. The rectangular roll and pitch arms are 0.1413 and 0.1095 m. The principal inertias are 0.00829, 0.00966 and 0.01793 kg·m². Loaded thrust response uses 6 ms rising and 11 ms falling time constants. Delivered roll and pitch authority factors are 0.54 and 0.41. The planner also stores a one-arm equivalent and rescaled inertias for another representation. Keep those out of a table describing the PhysX body.

A useful teaching diagram places the net rotor force at the body, shows moment arms to the rotors and distinguishes requested from delivered torque. A schematic rigid-body balance is `m a_W = m g_W + R_WB f_B + f_other,W` and `J ω̇ + ω × (J ω) = τ_B`. A first-order actuator sketch, `ẋ = (u − x)/τ`, explains why rising and falling steps can differ. These are explanations of mechanisms, not a transcription of every term in the simulator. See [clocked firmware](../../../flightstack_sim/clocked_firmware.py), [numeric plant](../../../flightstack_sim/numeric.py) and [PhysX adapter](../../../flightstack_sim/physx.py). The inference model includes a reduced affine PWM-to-thrust approximation. Do not infer loaded motor response from an old props-off estimate.

The AI-GP simulator identification, physical aircraft calibration and surveyed course geometry answer different questions. The inherited racing actor, physical blackbox measurements and course map should be credited as background where relevant. The final comparison uses waypoint policies and a geometric controller. See [AI-GP background](../../aigp_baseline.md) and [plant retraining context](../../measured_plant_retraining.md). Simulated clearance, response time and sensor quality provide no zero-shot transfer guarantee.

## T03 Scene construction

A warehouse reconstruction gives the drone a visually detailed world. The controller and scorer need other representations of that same space. Show these layers aligned in a common frame.

| Representation | Purpose | Example of an error it helps avoid |
|---|---|---|
| Gaussian splats and rendered gate surfaces | Produce recognizable appearance and viewpoint changes | A sparse wireframe cannot reproduce the onboard image used in training. |
| Metric scene transforms | Put reconstructions, gates, landmarks and camera poses in the same coordinates | A scaled or rotated scene could look convincing but displace a portal. |
| Collision proxies and boundaries | Approximate occupied volume and clearance | A visually empty opening could contain an erroneous solid collider. |
| Semantic objects and portals | Address targets by name, position, size and passage direction | The center of the two-cell gate structure can be a solid crossbar. |
| Verification and display layers | Check target visibility and show the route to a human | Masks, map trails and overhead views must stay outside model RGB. |

### Original Warehouse Night

The repo calls the practice space `nighttime_net`. See the [scene configuration](../../../configs/vla/nighttime_net.json), [gate layout](../../../configs/vla/gate_layouts/nighttime_pvc_practice.yaml), [plan view](../pvc_layout.svg) and [asset guide](../../../assets/splats/nighttime_net/README.md). Two static PVC gate structures each have upper and lower apertures. The [gate source record](../../../assets/gates/pvc/SOURCE.json) traces the original asset. Each structure measures 1.2192 m wide, 0.600 m deep and 2.398 m tall. The openings have approximately 1.0788 m clear width and height, with centers at 0.6096 and 1.7884 m above the floor. Fifteen cylindrical and six connector colliders represent the frame. A single bounding box around the entire structure would close both holes.

The dog (corgi) and dinosaur (T. rex) are static landmarks. Their configured maximum spans are 5 ft and 3.5 ft. [Capped reconstructions](../capped_objects.md) reduced the cleaned dog from 486,070 to 45,398 Gaussian centers and the dinosaur from 685,297 to 47,603. With the million-center background this brought the composite from 2,171,367 to 1,093,001. “50k” describes the training cap per object. These counts alone say nothing about achieved frame rate. Rebuilding the combined NuRec asset is necessary when source placements or scales change. The isolated exports and the runtime composite are separate artifacts.

Gate-only lighting keeps white PVC visible without globally relighting the splat. The [gate documentation](../pvc_gates.md) describes a weak linked dome fill and one 1.5 m square overhead rectangular panel per gate, with self-shadow links and unchanged global exposure. The settings are artistic. Avoid quoting intensities as physical measurements. Warehouse Night 2 carries the gate finish and light treatment forward.

Directional language has physical consequences. [Object-facing reviews](../flight_missions.md) define dog and dinosaur front bearings from rendered views in the original configuration. The dog's head and torso do not point along precisely the same axis. Some low side views collide with the conservative object envelope or boundary. The collection uses elevated viewpoints where needed and a fixed camera pitch for each mission. A scripted abort-and-realign example supplies a recovery demonstration. It cannot establish that a policy detects hazards independently.

## T04 Observations and the scene graph

### What was provided to each model

| Field | Representation and timing | Implication |
|---|---|---|
| Language | Full instruction repeated at exposure | A compound request can demand both earlier and later actions. The current expert phase is withheld in the comparison. |
| Vision | Onboard 640 × 360 render prepared as 224 × 224 RGB | Uses the drone's perspective. A viewer's grid, map, path and labels are added only in presentation media. |
| Current state | World position in metres followed by Hamilton quaternion `[x, y, z, qw, qx, qy, qz]`, body FLU into world, sampled at exposure | Simulated motion-capture pose. The comparison does not require a model to estimate its global pose from pixels alone. |
| Static scene | `object_affordance_graph_v1` objects and portals in the same metric frame as the pose | Both policies have map information. It contains neither the answer trajectory nor a live visibility oracle. |
| Output | Three cumulative four-component waypoint rows in a heading-aligned frame | Shared physical meaning, different tokenization and prompt formatting. |

Read [scene export](../../../drone_vla/scene_waypoint_dataset.py), [training contract](../scene_waypoint_training.md), [policy adapters](../../../drone_vla/waypoint_policy.py) and [worker](../../../drone_vla/policy_worker.py). The local adapter formats geometry and pose as text, uses a visual encoder and decodes normalized action tokens. The Codex adapter sends an image and text with structured output constraints and additional control guidance. Matching available fields does not make the two prompts, learned priors or numerical encodings identical. After the first different motion, subsequent images and states naturally diverge.

### Where to find the maps

- Original course — `scene/scene_graph.json` inside [the archived evidence](../evidence/ben_checkpoint_comparison/flight-evidence.zip). The local released datasets also contain `outputs/datasets/controller_scene_waypoints_1000_v1/scene_graph.json` and `outputs/datasets/ben_continuous_256_scene/scene_graph.json`.
- Warehouse Night 2 — [initial prisms](../evidence/warehouse_prisms/scene_graph.json), [photo layout](../evidence/warehouse_photo_layout/scene_graph.json) and [blue-mat starts](../evidence/warehouse_blue_mat/scene_graph.json). The last two share the same map. See the [blue-mat protocol](../evidence/warehouse_blue_mat/protocol.json) for the changing vehicle state.
- The original builder uses gate identities such as `stacked_01` and attaches apertures and spatial relations. The Warehouse Night 2 files use `gate_1` and `gate_2` and contain an empty relations list. Coordinates still permit relative-position calculations. Do not draw stored relationship edges without checking that file. Mark any calculated edges as derived.

For example, the blue-mat graph places `gate_1.lower_opening` at approximately `(1.40, −0.65, 0.6548)` m and the upper opening at the same XY and `z = 1.924` m. Both are 1.1692 m square and have yaw about 1.5184 rad. The two openings of gate 2 sit side by side at the lower height. Their IDs refer to the approach-side convention. Landmark geometry uses the exported object bounds. An asset's placement pivot and the center of its exported bounding box can differ.

### Connecting the frames

Use `T_WB` to denote a transform from the body frame B into the world W. With a fixed camera mount `T_BC`, the camera pose is `T_WC = T_WB T_BC`. A world target is expressed in camera coordinates using the inverse. Projecting its visible portions also requires camera intrinsics and the optical-axis convention. The [warehouse scorer](../evidence/warehouse_prisms/results.py) composes the actual attitude and mount before testing the target. A wrong pitch can change a view score even if the vehicle reaches the right XY. The [semantic visibility pipeline](../../../drone_vla/semantic_visibility.py) provides a separate rendered check during data collection.

A physical replacement for the simulated pose would require map registration, a rigid transform from the tracked marker to the aircraft body, camera calibration and exposure synchronization. The ROS bridge can exchange state and sensor messages. That interface is only one piece of a demonstrated localization pipeline.

## T05 From a sentence to a world reference

Use M11 in the [matched index](matched-runs.csv) as the running example. The instruction specifies the right opening of the wide gate followed by the dinosaur. Its initial pose is approximately `(−0.06, −1.54, 0.6548)` m at yaw `1.9373` rad. The selected portal center is approximately `(−0.558, −0.283, 0.6548)` m. The 52-second simulation budget includes approach, crossing, exit, target acquisition and stopping.

A map lookup identifies the target. The policy still has to choose a route. The horizontal difference to this portal is approximately `(−0.498, 1.257)` m. At the initial heading that is about 1.35 m forward and 0.01 m left. This is a calculation from the protocol and graph, not a recorded policy prediction. Centering on the portal still leaves the rear of the gate to clear. The next target is a viewpoint from which the dinosaur is visible.

### Explicit command contract

At exposure time `t₀` let `p₀` be world position and `ψ₀` the heading extracted from the full orientation. For horizons `h = 0.5, 1.0, 1.5` seconds the policy produces rows `[f_h, l_h, u_h, Δψ_h]` in metres and radians. Each row is relative to the same exposure. Positive left is the vehicle's left. Vertical displacement uses world up. The yaw-only transform is

```text
x_h = x₀ + cos(ψ₀) f_h − sin(ψ₀) l_h
y_h = y₀ + sin(ψ₀) f_h + cos(ψ₀) l_h
z_h = z₀ + u_h
ψ_h = ψ₀ + Δψ_h
```

During training, use the inverse rotation `R_z(−ψ₀)(p(t₀+h) − p₀)` and the wrapped heading difference of the achieved poses. During execution, unwrap successive absolute headings for interpolation. The action frame depends on heading alone even when the camera is pitched. If the vehicle is facing world +Y, a row with 0.20 m forward and 0.10 m left changes world XY by `(−0.10, +0.20)` m. Adding the three rows as increments would overshoot. Rotating with the full tilted attitude would change altitude during an intended level move.

This representation separates high-level planning from motor control. It also limits the policy's view of time. The short horizon gives frequent opportunities to correct small errors, while a long gate transit requires remembering what has already happened. Near the center of an opening the correct next action can depend on which side the drone came from. See [label conversion](../../../drone_vla/waypoint_labels.py) and [world reconstruction](../../../drone_vla/waypoint_execution.py).

## T06 Control and trajectory checking

### One flight, step by step

1. **Select a course and protocol.** Load the asset configuration, graph, vehicle parameters, instruction, start pose, camera pitch, seed and time budget. Check release identities to avoid using a stale graph. Run geometric feasibility checks separately from policy evaluation.
2. **Establish the initial state.** The benchmark begins at a hovering pose. The first scheduled exposure follows one simulated second. These examples do not measure floor takeoff.
3. **Capture one synchronized observation.** Take the actual body pose at camera exposure, prepare the onboard image and attach the instruction. The policy worker has the course map. Only one request can be outstanding.
4. **Ask the selected policy.** The local checkpoint stays resident. The Codex backend invokes a separate signed-in session for each image. In pause mode the worker runs while simulation ticks are withheld. The episode ID and request index associate a reply with its originating snapshot.
5. **Decode and validate.** Require a finite 3 × 4 array. Transform surviving horizons to absolute targets. Reject superseded replies and trajectories violating motion or clearance constraints.
6. **Install a reference.** Join the accepted path to the current reference position and velocity. The commanded trajectory ends at rest. A rejected proposal leaves the running reference or hold active. A rejected command is a real event with consequences for task progress.
7. **Track and actuate.** The geometric controller uses feedback and the time-varying reference. RC mapping supplies commands to Betaflight. Firmware motor outputs drive a simulated rigid body. Repeated state feedback corrects tracking errors between policy observations.
8. **Reobserve from the achieved pose.** The model must correct its own deviations. It never receives a recorded expert's next waypoint during these evaluations.
9. **End and score.** Stop on the recorded termination condition, disarm and evaluate the achieved trace. Check the ordered instruction and terminal state as well as safety. Record error reasons separately.
10. **Render for inspection.** Recover the flight from its pose trace and original camera geometry. Align both viewpoints and both policies using simulated time. Disclose the distinction between a replay and a saved inference image.

Primary implementation — [simulation loop](../../../drone_vla/waypoint_sim.py), [request schedule](../../../drone_vla/inference_schedule.py), [executor](../../../drone_vla/waypoint_execution.py), [ROS bridge](../../../drone_vla/waypoint_ros.py), [launch script](../../../scripts/run_vla_inference.sh) and [runbook](../waypoint_inference.md).

### Why interpolation and body size matter

The executor uses shape-preserving piecewise cubic interpolation (PCHIP) to estimate intermediate slopes. It then builds a cubic Hermite curve through the intended times, with the current reference derivative at the beginning and zero terminal derivative. Yaw is unwrapped first. This gives continuity of position and velocity at a splice. Acceleration can jump at a cubic knot. The checker evaluates both sides of a knot because a smooth-looking render could hide such a jump.

The online executor checks translational speed up to 1.25 m/s, acceleration up to 4 m/s² and yaw rate up to 1.5 rad/s. These limits belong to this executor. The generator's qualification limits and the prompt's recommended per-step distances serve different purposes. It tests the path joining points using a bounding radius from half the diagonal of the `0.422 × 0.486 × 0.20` m collision envelope, approximately 0.337 m. The height is a clearance assumption. Between samples it adds the chord-deviation allowance `a_max Δt² / 8`. At 50 Hz and 4 m/s² this is 0.0002 m. That small correction addresses interpolation between checks, not all tracking or localization uncertainty.

**Worked geometric intuition.** A 1.1692 m square aperture leaves roughly `1.1692 / 2 − 0.337 = 0.248` m on either side of the centerline under a spherical approximation. That is before any additional margin. A center crossing at the correct height still leaves about half the frame depth plus the body radius to travel before the trailing envelope clears the prism. With a 1.31 m frame this is roughly 0.99 m along its normal. The calibrated Codex guidance asks for half-depth plus 0.40 m, approximately 1.055 m. Use the actual geometry validator for scoring. A drawing based on this estimate is a teaching aid.

### The nested control loops

The reported paused simulator runs use the embedded path so one clock owns the state updates. Inference supplies occasional position and yaw targets. The reference and controller operate at 50 Hz. The simulated body advances at 400 Hz and clocked firmware advances at 8 kHz. Faster inner loops can correct disturbances even when the policy is infrequently consulted during simulated flight. The body frame is forward-left-up. The firmware uses a forward-right-down convention and a specific motor order. The [calibration file](../../../hardware/archer_b2.yaml) records axis signs and mappings. A mismatch here could mimic a navigation failure.

The alternative ROS path exchanges `/desired_pose`, `/state/vehicle` and `/rc/override`. The bridge can publish simulated IMU and camera messages. ROS wall-clock watchdogs complicate full-system pauses, which motivates the embedded option. Avoid drawing a ROS estimator as active in the scored paused runs. The relevant entry points are shell and Python launchers. Include actual launch or URDF files only for subsystems that used them.

## T07 Two clocks and realistic hover

**Yes, simulation time froze for every model request in the final matched comparisons.** Wall time continued. The model could spend several seconds replying without the aircraft drifting during that wait. This isolates decisions at aligned states and removes a real deployment difficulty. The smooth movies cannot establish that either policy meets live deadlines.

| Mode | What happens while waiting | Consequence |
|---|---|---|
| Pause | Entire embedded loop waits, including firmware, controller, estimator, sensors and physics | Resume from the exposure instant. Used for the matched trials. |
| Hover | Controller, firmware and plant keep running under feedback | Reject a stale hover plan if position shifted more than 0.15 m or heading more than 15°. The general launcher defaults to hover. |
| Continuous | Continue executing the previous plan at original deadlines | Drop elapsed horizons. If all have expired, preserve the previous endpoint. Queries can occur up to three times per simulated second. |

The model predicts 0.5, 1.0 and 1.5 s offsets. The paused comparisons stretch the **execution** to 1, 2 and 3 s to ease motion. A 0.2 s wait after the reference and a speed check below 0.12 m/s precede another ordinary paused request. In Warehouse Night 2 a minimum of 3.2 simulated seconds between queries applies even after rejection. The earlier nine-start study could retry a rejected plan after 0.2 s. This difference affects rejection counts and recovery opportunities. Timeouts and worker errors have explicit failure handling. They are not silently counted as successful holds.

### Why the earlier video looked jerky

The [motion experiment](../evidence/calm_flights/README.md) replayed matched world targets on the numerical plant. The original disturbance was sinusoidal. Switching it off in isolation barely changed the high-end camera angular speed. Stretching execution and introducing gentle feedback drift reduced it substantially.

| Setting | Execution horizon | 95th-percentile angular speed | Peak |
|---|---:|---:|---:|
| Earlier disturbance, 0.075 m/s² | 1.5 s | 33.8°/s | 54.5°/s |
| Wind disabled alone | 1.5 s | 33.5°/s | 53.7°/s |
| No wind, slow drift and longer tracking | 3.0 s | 6.6°/s | 16.0°/s |

The smoother replay took 33.8 simulated seconds compared with 18.8. Acceleration and braking between commands were important. The last row changed two settings together, so the isolated contribution of drift is unknown. The later simulator adds a continuous measurement bias of up to 12 mm horizontally per axis and 4.2 mm vertically, with its derivative in the velocity measurement. The controller corrects the perceived motion. The camera follows the achieved body. This yields gentle hover motion without gusts.

There was also a separate **display sampling** problem. Recording only the image at each decision may give nine distinct frames during 28 simulated seconds. Encoding such frames at 12 fps does not create intervening observations. The later videos reconstruct intermediate views from 50 Hz measured poses and play at 30 fps. Increasing display smoothness, changing trajectory speed and decreasing inference latency are three distinct interventions.

## T08 From camera paths to flown demonstrations

### Why the first collection was replaced

The early [synthetic collection](../synthetic_collection.md) and [verification](../synthetic_verification.md) explored controlled camera motion, image capture and data integrity. The November 14 collection of 1,000 trajectories was kinematic. Its camera poses followed planned paths directly. A later [trajectory and language audit](../flight_language_review.md) checked saved states against their source references. It found 598 with insufficient envelope clearance and another 402 that passed that screen but exceeded the reference motion limits. **Zero were eligible unchanged** under that screen. Slower timing could help the second group. It would leave the first group's blocked geometry in place.

The screen used a conservative 0.417 m radius including clearance and tracking allowances. It tested more than endpoints, including motion extrema along straight-segment quintic references. This is a concrete example of why geometrically plausible animation should be evaluated separately from a vehicle's feasible trajectory.

### Controller selection and qualification

The team explored a geometric controller and perception-aware contouring approaches. The [controller audit](../flight_language_review.md) reports 10/18 passes for a bounded nonlinear acados v7 sweep, with no setting passing all cases. A separate earlier solver-free probe had 8/18. The nonlinear sweep used ground-truth state, three controller settings, two tasks and three plant cases. Tracking violations or solver problems rejected trials. These exploratory counts measure controller qualification. They do not score a VLA.

The replacement [controller dataset](../controller_dataset.md) uses geometric control and independent camera-attention verification. The [mission compiler](../../../drone_vla/missions.py) builds phases such as approach, observe, find, orbit, leave and return, gate, abort and stop. A flight must satisfy both motion and observation requirements. A camera pointed away from a requested object can invalidate a technically accurate trajectory.

| Stage | What happens | What is retained |
|---|---|---|
| Define | Choose a task, variation, starting pose, fixed camera mount and motion limits | Reproducible mission specification and expected phases |
| Qualify | Execute with nominal, +4% mass plus offset, and −5% roll/pitch authority plus offset cases | Attempt logs and rejections, including unsuccessful alternatives |
| Record | Fly nominal accepted trajectories through Isaac/PhysX with a body-mounted camera | 480 Hz physics, 120 Hz state, 15 Hz RGB in the collection workflow |
| Verify | Inspect achieved state, gate order, clearance, view requirements and terminal hover | Independent audit, contribution renders and frame checks |
| Label | Keep requested language, measured behavior and review status distinct | Whole-flight or interval labels, timestamps and review media |
| Export | Sample aligned observations and future poses, preserve splits and hashes | Training releases plus per-episode provenance |

The [collection configuration](../../../configs/vla/missions/collection_1000.yaml) expands 17 pilot families to 20, organized in 50 batches of 20. This yields 50 examples per family across splits. The campaign stores progress by batch. CPU attempts, GPU recording and completed-recording audit can be staged independently, with consumers taking completed evidence. This enables restart and avoids using partially recorded data. It does not imply simultaneous high-cost rendering on the same GPU is free.

### Task breadth

The [original mission catalog](../evidence/controller_robustness/all-tasks.md) spans nine approach or view families, five search, orbit or transition families, and six gate or mixed families.

- Object tasks include dog and dinosaur approaches, dog-relative front, rear and side positioning, overhead, rear and side observation and a dog approach with a visible dinosaur distractor.
- Search and sequencing include facing away then finding the dog, orbiting the dinosaur while maintaining view, inspecting then changing viewpoint, leaving and reacquiring the dog, and visiting both animals in order.
- Gate tasks include a lower passage, abort and realignment, two opposite gate sequences, a gate followed by dog observation, and dog observation followed by an upper passage and stop.

Language and captions need their own provenance. The [review workflow](../flight_language_review.md) distinguishes intended task from observed behavior, and [language generation](../../../drone_vla/language_drafts.py) and [video captions](../../../drone_vla/video_captions.py) support draft and review stages. The original scene release explicitly describes human language review as pending. Do not describe all labels as manually authored or approved. A review MP4 is a convenient viewing derivative. The training pixels come from the verified lossless recording or retained source frames. See [media reader](../../../drone_vla/flight_media.py) and [collection audit](../../../drone_vla/flight_audit.py).

## T09 What the pilot changed

### Evidence from an expert

[Ben's flight study](../evidence/ben_flights/README.md) analyzed 24 accepted simulator demonstrations totaling 483.22 simulated seconds. There were three repetitions of each of eight instructions. Six approaches covered the dog and dinosaur, twelve single passages covered four openings and six round trips went out through the lower and back through the upper opening of each gate. The categories took roughly 20%, 50% and 30% of recorded time. One pilot, one course and selected successful examples define the scope.

All 18 gate flights had the requested plane intersections in order and direction. There were 24 crossings including six returns. The operator provided the success labels. The pilot analysis interpolated body-center crossings. The later prism benchmark applies stricter full-exit rules.

| Measurement | Observed value | Design consequence |
|---|---|---|
| Median crossing speed | 0.444 m/s, middle 80% from 0.268 to 0.811 | The original generator covered a narrow portion of expert speeds. |
| Crossing offsets | Median absolute 12.4 cm lateral and 11.4 cm vertical | Preserve linked offsets, speed and heading while respecting clearance. |
| Incidence | Median 25.1° from the nearest normal | Explore oblique entries, with explicit clearance qualification. |
| Yaw persistence | Median autocorrelation 0.95 at 0.25 s and 0.72 at 1 s | Sample complete turns rather than independent stick values. |
| Roll, pitch, yaw | 90th-percentile absolute deflection 3.2%, 3.4%, 30.8% | Yaw is a strong maneuver cue here. Angle mode, stick mapping and task affect interpretation. |
| Throttle | Median 18.0% of stick travel | A stick percentage is not a direct measurement of thrust. |
| Final second | Median speed 0.115 m/s | Curated clips can still contain residual motion. Keep an explicit stop criterion in the generated missions. |

The [stick distributions](../evidence/ben_flights/controls.csv), [persistence](../evidence/ben_flights/control-persistence.csv) and [individual passage measurements](../evidence/ben_flights/passages.csv) support phase-specific modeling. On approach and between gates, Ben turned while translating. Yaw often centered after the final crossing. The dog and dinosaur approaches had different turn demands. All 18 outbound crossings also shared one lateral bias in this course. Randomizing independent stick histograms would erase these relationships. Acceleration matching was not the goal. Control timing, achieved speed, offsets, direction and stop behavior are the defensible comparisons.

### What “outside the decoding range” means

For the original checkpoint, 64.6% of 1,352 sampled pilot windows had at least one translation component at 1.5 s outside the stored training percentile interval. Forward, left and vertical rates were 33.9%, 18.9% and 39.1%, with overlap. Yaw exceeded its own range in 28.9%. See [component-by-phase results](../evidence/ben_flights/waypoint-ranges.csv). A physical movement can be valid while a bounded learned action representation cannot express its full displacement in a single prediction. The raw demonstration retains its measured value. The training normalization and finite action tokens limit what a decoder can return. This measurement says nothing about the airframe exceeding its dynamic capabilities.

The [original motion audit](../evidence/controller_robustness/openvla-training.md) found a median 1.5 s displacement of 5.25 cm and median observation speed of 0.033 m/s. Of 127,206 training observations, 65.2% moved at most 10 cm, 23.0% barely translated or turned, 1.14% included a verified crossing and 1.13% an exit. Overlapping windows can contain the same event. Equal numbers of episodes per mission do not give equal numbers of examples of every skill.

### From a pace pilot to a continuous generator

The [48-flight design](../evidence/expert_pilot/README.md) crossed eight gate-to-landmark instructions with three starts and two pace settings. The faster condition raised reference travel speed by 15%. The two settings shared the instruction. No language command for changing speed was learned from that design alone. Source templates were separated by split, with a held-back repetition for comparison. Ben demonstrated the component maneuvers. The compound gate-to-landmark routes were generated.

The [continuous campaign](../evidence/expert_transit/README.md) addressed excessive pauses at intermediate route knots. The revised polynomial reference shares position, velocity and acceleration at the knots, carries motion through monotonic portions and allows yaw changes while translating. Repeated positions preserve intentional dwells. Its reference targets were 0.38–0.44 m/s travel and 36–51°/s turns. The gate speed criterion was 0.50 m/s and the body-rate criterion 65°/s. These are simulator collection choices. Contrast these generator polynomials with the online cubic interpolation in T06.

The first 64 flights included 16 matched pairs. The prespecified tests required faster arrival, shorter duration, improved transit speed, less slow time and closer approaches to the held-back pilot pace. Subsequent alternatives explored more oblique passages while preserving pace and controller checks. Of 89 same-start alternatives, 57 improved both angle and offset relative to their templates while meeting the other requirements. The independent composition kept its reserved starts.

**Measured medians on the same 16 starts**

| Measure | Baseline | Revised |
|---|---:|---:|
| Time to gate plane | 27.138 s | 10.956 s |
| Whole flight | 85.600 s | 41.333 s |
| Transit speed | 0.069 m/s | 0.171 m/s |
| Near-stationary time in transit | 31.396 s | 1.883 s |
| Near-stationary intervals | 7 | 2 |

The slow intervals lasted at least 0.5 s below 0.05 m/s, excluding launch and final observation dwell. The revised median transit speed was about 2.48 times the baseline. These are medians of each condition, distinct from the median of paired ratios. Every one of the 256 admitted recordings passed the demonstration scorer. The selection process rejects failed candidates. This is dataset quality evidence, not 256 successful autonomous policy flights.

**Where the gap remained.** On gate 1 lower the revised median plane speed was 0.347 m/s versus 0.352 for a held-back pilot example. The median approach speeds were 0.147 versus 0.501 m/s. On gate 2 lower the revised crossing angle was 3.33° versus 53.83° for the held-back example. A close match at one instant does not reproduce an entire human maneuver. The strongest claim is that this generator produced faster, less interrupted transits while retaining its checks.

Source for these medians and the decoder comparison below is the workstation release `outputs/datasets/ben_continuous_256_scene.zip`, member ending `evidence/RESULTS.md`, SHA-256 `cb1248bc419371c6208907eb8df74624a7e2ccdaeb417e082ab829fe3339e692` from the sidecar. Read it with `unzip -p outputs/datasets/ben_continuous_256_scene.zip '*RESULTS.md'`. The [report code](../evidence/expert_transit/report.py) is versioned. Before publishing, make an approved small extract available so reviewers do not need the training archive.

## T10 Training data and checkpoint lineage

### Counts that belong on the site

Each cell below gives **trajectories / supervised observations** for the three-waypoint scene-conditioned representation. One observation has three horizons. It is one supervised example, not three flights. The union is a count of available data across releases.

| Release | Train | Validation | Test | Entire release |
|---|---:|---:|---:|---:|
| [Controller 1,000](../scene_waypoint_training.md) | 800 / 127,206 | 100 / 16,000 | 100 / 15,948 | 1,000 / 159,154 |
| [Continuous 256](../evidence/expert_transit/README.md) | 192 / 23,532 | 40 / 4,618 | 24 / 2,782 | 256 / 30,932 |
| Available across both | **992 / 150,738** | **140 / 20,618** | **124 / 18,730** | **1,256 / 190,086** |

The workstation manifests are `outputs/datasets/controller_scene_waypoints_1000_v1/release.json` and `outputs/datasets/ben_continuous_256_scene/release.json`. The newer roster has 168 gate-to-landmark flights across seven seen compositions, 32 single passages, 32 recovery cases and 24 independent Gate 1 upper → dinosaur flights reserved for composition testing. The held-out claim is scoped to this release's split. The gate and dinosaur themselves are familiar.

Avoid four counting errors.

1. The kinematic 1,000 is separate from the controller 1,000. The earlier 300-flight export and the one-horizon format are not additional demonstrations for this tally. The [single-waypoint release](../controller_dataset.md) had 162,154 examples including 129,606 training observations. More observations near each flight's end can supply a half-second label than a complete 1.5-second target.
2. The 48-flight pace pilot and the 24 pilot demonstrations inform the design. They are outside the 1,256 count. The first 64 continuous flights are already included in the 256.
3. The release reader retains one final masked observation per episode. In the continuous archive 160,014 native camera frames supplied 31,188 exported images, which equal 30,932 supervised windows plus 256 terminal images. Images, examples, optimizer steps and epochs have distinct meanings.
4. The available union is not evidence of a single mixed run. The [merge utility](../evidence/expert_transit/merge_training.py) supports one, but the supplied Ben-3ep checkpoint reports the new 192-flight training split as its fine-tuning data. Do not multiply the release count by epochs and call the result unique examples.

### How supervision was built

The exporter samples tick-aligned observations at 3 Hz from a 15 Hz camera. A 480 Hz physics clock gives 160 ticks between sampled observations and target offsets of 240, 480 and 720 ticks. The [label calculation](../../../drone_vla/waypoint_labels.py) searches for exact timestamps, checks unit quaternions and produces metric forward, left, up and wrapped heading change. The [scene exporter](../../../drone_vla/scene_waypoint_dataset.py) checks source hashes and that the nearest target agrees with the earlier action. It retains only complete windows plus a masked terminal observation. This design teaches what the aircraft achieved, including tracking residuals.

The scene-conditioned RLDS/TFDS dataset stores instruction, RGB, seven-float global pose and twelve action floats. A shared graph describes the layout. The trainer's visual pathway uses DINO/SigLIP features, with geometry and pose rendered as text at three decimal places. The action head is supervised through 12 action tokens with per-component training statistics. The underlying arrays retain float precision. The training pipeline and the evaluation decoder need the same ordering, units, statistics and horizon convention.

On the newer collection, 19.0% of training, 24.2% of validation and 10.6% of test **forward** targets at 1.5 s lay outside the original decoder's 1st-to-99th-percentile interval. A decoder fitted to the combined training data reduced those shares to 11.4%, 14.5% and 6.6%. This audit from T09 is a proposed calibration comparison. It measures one axis on synthetic windows. The 64.6% in the pilot study measures any translation axis on human windows. Neither statistic is a mission failure rate.

### Which model was which

| Name used here | Identity | Use |
|---|---|---|
| Parent OpenVLA-Mini | Earlier scene checkpoint, step 11,926, originally imported from `vla_12_5.zip` | Original 40-start catalog, fixed-image and matched checkpoint comparisons |
| Last-block diagnostic | Local 128-update experiment using the final Qwen decoder block and an early subset | Small development probe, separate from the delivered three-epoch checkpoint |
| **DroneVLN** | Local Ben-3ep scene-finetuned OpenVLA-Mini, step 2,208, initialized from step 11,926 | Label on the four final replay galleries |
| Codex / Sol | Earlier signed-in Codex CLI runs using `gpt-6.2-sol` where documented | Broad catalog and prompt development |
| **Astra** | `gpt-6.2-astra` through Codex with calibrated guidance for the final galleries | General-purpose comparator |
| Recorded fixture and GPT API | Alternative data sources behind the waypoint interface | Engineering and optional inference paths. Keep out of the scored model claims. |

The local diagnostic compared eight starts. Both variants completed zero missions. One diagnostic flight achieved a passage, versus zero for its parent. Each had two recorded collisions. Source is workstation-only `outputs/synthetic/ben_continuous_256_v1/checkpoint-comparison/comparison.json` and the [diagnostic method](../evidence/expert_transit/README.md). Label this an exploratory run or omit it from the short report.

The later supplied archive `drone-scene-ft-ben-3ep.zip` contained a full checkpoint and its own decoder statistics. It was a continuation of a scene-trained model. The [restoration notes](../../../checkpoints/ben-3ep/README.md), [configuration](../../../checkpoints/ben-3ep/config.json) and [statistics](../../../checkpoints/ben-3ep/dataset_statistics.json) matter as much as the weight file. The simulator checkout provides data, adapters, import and evaluation. Training also depends on the external OpenVLA-Mini fork and scene tooling. Do not imply the entire foundation model was trained here or that the comparison alone proves continuation is superior to training from scratch.

### Checkpoint result, measured two ways

On 24 identical expert exposures from six held-out composition episodes, four per episode, the metric was the mean Euclidean distance from predicted endpoint to **achieved expert position**. The [per-frame data](../evidence/ben_checkpoint_comparison/frame-errors.csv) support the following comparison.

| Predictor | 0.5 s | 1.0 s | 1.5 s | Heading at 1.5 s |
|---|---:|---:|---:|---:|
| Parent | 8.82 cm | 17.86 cm | 26.96 cm | 13.35° |
| DroneVLN | 6.87 cm | 13.41 cm | 19.68 cm | 10.26° |
| Astra | 7.53 cm | 14.22 cm | 20.59 cm | 10.97° |

Holding position gave 30.10 cm at 1.5 s. DroneVLN reduced its parent's mean endpoint error by 7.28 cm, roughly 27%. In the 12 larger movements the expert traveled 48.3 cm on average. The parent predicted 17.0 cm, DroneVLN 30.5 cm and Astra 44.7 cm. On the smaller movements the parent's endpoint error was slightly lower than DroneVLN's. Direction and distance both affect endpoint error.

On the [same nine closed-loop starts](../evidence/ben_checkpoint_comparison/checkpoint-flights.csv) the parent finished **3/9** and DroneVLN **2/9**. Both passed turn-and-find. DroneVLN gained the lower gate but lost two dog-view holds. It reached the required views and departed. Both checkpoints failed all five newer starts. See the [model report](../evidence/ben_checkpoint_comparison/openvla.md). Better motion on fixed images coexisted with one fewer complete mission. Nine starts cannot isolate the effect of training speed, normalization, data composition or forgetting. One of the offline episodes also supplied the one live held-out start.

## T11 Early tests and prompt experiments

### Why there are several incompatible success rates

A model can look good on a simple command and fail on an ordered mission. A dataset with many still images can reward small endpoint errors. A controller can reject poor commands and keep the aircraft within a scoring region. The following studies ask different questions. Keep them out of the final 42-pair total.

| Study | Result | What changed next |
|---|---|---|
| [Early Codex task trials](../evidence/codex_task_eval/README.md) | 9/10 single-goal starts, 0/2 added outbound-return starts | An upper opening was crossed without sufficient exit distance. Returning required progress beyond per-frame targeting. |
| [Calm four-task comparison](../evidence/calm_flights/README.md) | Codex 4/4, earlier OpenVLA 0/4 | Simple hold, sidestep, descending turn and gate-then-stop did not represent the whole curriculum. |
| [Initial controller robustness](../evidence/controller_robustness/README.md) | Parent 6/12 over six families | Tested view retention, gates, target switching and first-image sensitivity. This was a precursor to broader coverage. |
| [Matched catalog](../evidence/controller_robustness/matched-models.md) | Parent 12/40, baseline Sol 2/40 | Established the need to separate landmark acquisition from holding, passage from route validity and planning from execution. |
| [Prompt study](../evidence/codex_prompt_study/README.md) and [Astra repeat](../evidence/codex_prompt_study/astra/README.md) | Calibrated prompt gave Sol 3/4 and Astra 4/4 on confirmation starts | Selected calibrated single-frame guidance. Four Astra flights were reused in the later nine-start comparison. |

### The 40-start catalog

Each of 20 families had two starts, seeds 43 and 79. The recorded demonstration passed all 40 and the stationary control passed none. These checks guard against trivial starts and grossly incompatible scoring. The [original controller scorer](../evidence/controller_robustness/score.py) uses authored task constraints that can be more specific than a spoken request.

| Instruction group | Starts | Parent completions | Baseline Sol completions |
|---|---:|---:|---:|
| Object approaches and viewpoints | 18 | 10 | 0 |
| Search, orbit and viewpoint or target changes | 10 | 2 | 2 |
| Gates and mixed sequences | 12 | 0 | 0 |

Both completed at least one phase on 27/40 starts. Sol cleared the first requested opening on all eight immediate-gate starts, but sometimes recrossed or reversed through the same gate when the next gate was required. The parent cleared the first on three of eight. Sol reached and subsequently lost the final observation condition 13 times, the parent seven times. Contact or clearance ended 15 Sol and nine parent flights. Both failed the orbit. The early result explains why prompt changes focused on settling and progress rather than simply asking for larger steps.

A separate 400-frame test took four observations from each of 100 test episodes. At 1.5 s the parent averaged 0.75 cm position error, Sol 30.35 cm and stationary prediction 7.78 cm. On 122 frames with more than 10 cm motion the parent averaged 1.57 cm versus holding at 20.39 cm. A model that accurately predicts actions on expert states still has to handle different states once its own errors accumulate. Avoid comparing these numbers directly with the newer 24-frame challenge set.

The [first-observation swap](../evidence/controller_robustness/sensitivity.json) compared recorded initial images and poses with the first live observation after a second of hover on 12 starts. Replacing the image alone changed the predicted far offset by a median 13.25 cm. Replacing the pose alone changed it by a median 0.00 cm, with a 0.36 cm maximum. This is sensitivity on those inputs. It combines viewpoint and rendering effects and does not demonstrate that the model universally ignores state or the map.

### What the prompt experiments actually changed

The project supplies a signed-in Codex CLI adapter and a separate API path. In the recorded Codex design each call had a fresh session, an image and a constrained output schema. The model ID and command-line version belong in the worker logs. A subscription session is not an API key. Keep authentication, private prompts and account details outside published assets.

The [guidance implementation](../../../drone_vla/waypoint_policy.py) describes the short horizon, cumulative rows, braking, suggested step sizes of up to 0.15 m and 0.15 rad per half second, and the need to clear the rear frame. The experiments varied what the policy was told about completion.

- **Baseline** gave the shared waypoint instructions.
- **Settle** explained terminal framing, returning zero offsets once positioned, avoiding extra crossings and progressing to the next clause.
- **Calibrated** added typical training-split viewpoints, about 1.10 m horizontal range for the dog and 1.00 m for the dinosaur, world height near 0.65 m for ordinary views and 35° elevation for above. These hints convey task-specific prior knowledge. They do not equal the entire scoring rule.
- **Gate history** additionally exposed up to twelve earlier XYZ positions for a standalone gate study. Keep it separate from the single-frame comparisons.

| Same four seed-79 confirmation tasks | Baseline | Settle | Calibrated |
|---|---:|---:|---:|
| Sol | 1/4 | 2/4 | 3/4 |
| Astra | 2/4 | 1/4 | 4/4 |

On two development views both models went from 0/2 with stopping guidance to 2/2 with calibration. Across all 18 paired flight/prompt combinations Astra passed 11 and Sol 10. All three disagreements were on variants of the same gate start. Both passed the two gate-history starts. These small development comparisons justify testing the revised prompt further. They do not establish a general model ranking.

A separate [active-clause diagnostic](../evidence/ben_checkpoint_comparison/clauses.csv) used expert timing to select just the current clause in six validation images. Mean endpoint error increased from 21.90 to 25.79 cm for Astra and from 11.39 to 12.67 cm for DroneVLN. The final flights kept the complete instruction. A future experiment could retain the full goal and supply progress estimated from the actual trace, avoiding oracle phase information.

## T12 The warehouse experiments

### Four cohorts, two backgrounds

Use the short keys O, P, F and M from [matched-runs.csv](matched-runs.csv) only as internal production IDs. Use descriptive labels on screen.

| Cohort | What changes | Evidence |
|---|---|---|
| O · Original Warehouse Night | Two stacked PVC gates. Four original starts, four newer validation starts and one held-out composition | [Nine-start report](../evidence/ben_checkpoint_comparison/README.md) · [scores](../evidence/ben_checkpoint_comparison/flights.csv) |
| P · Warehouse Night 2, initial prisms | New background, gate geometry, names, placements and starts. New minimum query interval after rejection | [Prism report](../evidence/warehouse_prisms/README.md) · [protocol](../evidence/warehouse_prisms/protocol.json) · [scores](../evidence/warehouse_prisms/results.csv) |
| F · Warehouse Night 2, photo layout | Move and rotate the two gates and two landmarks to approximate reference photographs. Select starts for that layout | [Photo report](../evidence/warehouse_photo_layout/README.md) · [protocol](../evidence/warehouse_photo_layout/protocol.json) · [scores](../evidence/warehouse_photo_layout/results.csv) |
| M · Warehouse Night 2, blue mat | Retain the photo layout, change each mission's starting XY to the photographed launch region | [Mat report](../evidence/warehouse_blue_mat/README.md) · [protocol](../evidence/warehouse_blue_mat/protocol.json) · [scores](../evidence/warehouse_blue_mat/results.csv) |

These four evaluation conditions are not four independently reconstructed warehouses. The three Warehouse Night 2 cohorts repeat the same eleven task definitions. The original nine include a different selection, including four existing Astra prompt-confirmation recordings reused with the matching starts. The 84 scored policy flights in the gallery therefore include previously recorded material.

### Rebuilding the test geometry

The [second warehouse](../../../configs/vla/warehouse_night_2.json) uses the step-29999 million-Gaussian reconstruction with the cleaned landmark assets. The origin is the center of the fitted net floor. The [alignment audit](../evidence/warehouse_prisms/verification/scene-audit.json) compares archived camera trajectories and coordinate transforms. The estimated perimeter fit has roughly 0.253 m RMS residual against reference measurements. Internal transform agreement and absolute room registration have different uncertainty.

Two copies of the supplied [prism asset](../../../assets/gates/pvc/prism_gate/) each have two connected cells. Gate 1 stands tall with upper and lower openings. Gate 2 rests horizontally with left and right openings. Each opening is about 1.169 m square through a 1.310 m deep frame with 32 colliders per gate. The language retains “gate”. The controller must keep the body clear of side rails and the dividing member until the back is clear. [Gate verification](../evidence/warehouse_prisms/verification/gates.json) and [reference passages](../evidence/warehouse_prisms/verification/control_passages.json) support the geometry. One initial right-opening reference coasted toward the dog. Moving the intended stop 0.14 m earlier produced a clean reference ending. The reference is a feasibility check, not a policy input.

### How photographs changed the scene

The [photo configuration](../../../configs/vla/warehouse_night_2_photo.json) preserves the background, world transform, net, asset types, scales, materials and lighting. Wide gate and dinosaur sit to the approacher's left, tall gate and dog to the right. Only asset positions and headings change within the scene. Trial starts and display cameras are separate choices.

The reference folder had 31 photos. Three wide views supplied the placement measurements. SuperPoint and LightGlue matched features against registered reconstruction views. A radial-camera fit used 135, 180 and 349 inliers with 1.7–1.9 px median reprojection errors at 1,000 px width. These are image residuals. They should not be converted directly to a floor-distance accuracy claim. See [reference views](../evidence/warehouse_photo_layout/verification/reference_views.json), [placement audit](../evidence/warehouse_photo_layout/verification/placement_audit.json) and [plan](../evidence/warehouse_photo_layout/verification/placement-plan.png).

| Asset | Photo XY estimate, m | Simulator placement XY, m | Placement heading |
|---|---|---|---:|
| Tall prism | (1.45, 0.39) | (1.40, −0.65) | −3° |
| Wide prism | (−1.21, 0.85) | (−1.15, −0.51) | 21° |
| Dog | (1.64, 2.94) | (1.60, 1.79) | −53° |
| Dinosaur | (−0.35, 2.72) | (−0.40, 1.73) | 215° |

The simulated rear boundary is at y = 2.48 m. Both estimated animal centers would lie outside. The arrangement was shifted approximately 0.99–1.36 m toward the camera to leave room for the drone and braking. Lateral differences were at most 7 cm. Animal headings were visual estimates. Do not describe this as an exact digital twin. The [route checks](../evidence/warehouse_photo_layout/verification/task_routes.json) and [measured reference flights](../evidence/warehouse_photo_layout/verification/control_passages.json) address feasibility after adjustment.

### Why move the launch point?

The initial start could put the drone between gates and animals. A pilot would normally approach from the foreground blue area. The team used eight gate-floor correspondences to register IMG_4394 to the other views. The fitted floor tie residual was about 4.1 cm RMS. The near edge is cropped in that image, so IMG_4406 provided a separate side view. This local fit does not erase the uncertainty in the warehouse's overall perimeter calibration.

The marker was estimated near `(−0.06, −0.99)` m. Ten launches sit 0.55 m toward the camera at `(−0.06, −1.54)` m. The offset lower-to-dog start is `(−0.42, −1.50)` m. The vehicles start hovering with the previous task-specific altitude and orientation. The mat polygon belongs to the [launch map](../evidence/warehouse_blue_mat/verification/launch-map.png). The benchmark does not add a new visual mat to the splat. See [mat observations](../evidence/warehouse_blue_mat/verification/mat-observations.json) and [budget audit](../evidence/warehouse_blue_mat/verification/launch-audit.json).

For this handoff the F and M graph and release files were compared byte for byte. All eleven protocol entries matched after replacing just the first two start coordinates. Instructions, altitude, yaw, pitch, seed, budgets and target definitions remained fixed. Changing position still changes pixels, relative geometry, path length and the difficulty of the first maneuver. The comparison cannot separate those mechanisms.

### Preflight, scoring and negative controls

The preflight used distinct evidence for distinct claims. Offline routes checked a swept envelope and feasible final viewpoints. Measured reference flights traversed all four gate openings using the simulator and controller. The mat reference for the lower tall opening crossed the plane at 21.28 s and cleared at 28.8 s within 36 s. See [references](../evidence/warehouse_blue_mat/verification/control_passages.json). Geometric checks for all eleven tasks and motor-driven checks for four openings do not imply eleven separate full controller demonstrations. The earlier nine-start study separately scored nine accepted expert and nine stationary trajectories, yielding 9/9 and 0/9.

The [warehouse scorer](../evidence/warehouse_prisms/results.py) operates on the executed pose trace. A compact description for the public report follows.

- A gate requires the specified opening, direction and order with full clearance. An incomplete passage fails. On a compound mission the exit must precede the final viewing interval.
- Through the last second, a requested landmark must remain centered with at least half of its visibility proxy points in view. This is a geometric proxy. It is different from the pixel-contribution check used to qualify training data.
- An approach must reduce horizontal range by at least 0.15 m. The overhead task requires at least 20° elevation. Search begins outside the view. On some elevated starts the target can already be visible, making maintenance important.
- Peak speed during the final second must stay at or below 0.12 m/s. A clean end at the assigned budget is required. A contact or clearance stop is a failure even if an earlier phase succeeded.

## T13 What the matched flights show

### Public results table

Use **DroneVLN** for Ben-3ep and **Astra** for the calibrated Codex backend in this table. Each cell reports successful missions over scored starts. Counts are descriptive. Each backend flew once per start. Request latencies below are medians over that backend's individual requests within the cohort, including worker overhead.

| Setup | DroneVLN missions | Astra missions | Median request, DroneVLN / Astra | Accepted plans, DroneVLN / Astra |
|---|---:|---:|---:|---:|
| Original Warehouse Night | 2/9 (22.2%) | 6/9 (66.7%) | 0.204 / 7.981 s | 147/411 · 154/176 |
| Warehouse Night 2, initial prisms | 0/11 (0%) | 11/11 (100%) | 0.219 / 8.227 s | 97/134 · 133/139 |
| Warehouse Night 2, photo layout | 1/11 (9.1%) | 10/11 (90.9%) | 0.221 / 8.480 s | 116/126 · 130/131 |
| Warehouse Night 2, blue mat | 1/11 (9.1%) | 5/11 (45.5%) | 0.218 / 7.481 s | 115/125 · 56/139 |

For orientation, the three Warehouse Night 2 conditions together produced 2/33 for DroneVLN and 26/33 for Astra. Across all galleries the arithmetic is 4/42 (9.5%) and 32/42 (76.2%). Both succeeded on four pairs, Astra alone on 28, DroneVLN alone on zero and neither on ten. The 42 are selected pairs with repeated task types, differing protocols and a few reused recordings. Prefer the per-condition table over a single aggregate percentage. The earlier 40-start study is a separate experiment.

**Timing audit.** Matching the [run index](matched-runs.csv) to each study's archived `decisions.json` gave 796 DroneVLN and 585 Astra requests, 1,381 total. Every logged capture timestamp equaled its reply application timestamp in simulated time. The recorded `wall_latency_s` values produce the medians above. Count each decision once, including rejected proposals. This is not the median of per-flight medians. The measured latencies reflect local hardware, model, service, worker and transport differences. No processing delay is visible in simulated-time playback. The policies' real-time flight viability was not tested by these paused comparisons.

### Where the difference comes from

The same eleven Warehouse Night 2 starts by task identity are grouped below. The final column counts full requested exits on the eight gate-bearing tasks, including a passage that might still fail a subsequent view.

| Setup and policy | Dog views / 3 | Gate only / 4 | Gate then animal / 4 | Full exits / 8 |
|---|---:|---:|---:|---:|
| Initial prisms · DroneVLN | 0 | 0 | 0 | 0 |
| Initial prisms · Astra | 3 | 4 | 4 | 8 |
| Photo layout · DroneVLN | 1 | 0 | 0 | 0 |
| Photo layout · Astra | 3 | 4 | 3 | 8 |
| Blue mat · DroneVLN | 1 | 0 | 0 | 0 |
| Blue mat · Astra | 2 | 2 | 1 | 3 |

The three dog tasks are approach, elevated observation and turn-to-find. The four single openings are lower and upper on the tall gate and left and right on the wide gate. The four compounds are lower-to-dog, an offset lower-to-dog, upper-to-dinosaur and wide-right-to-dinosaur. These are 11 starts, including two variants of one instruction.

**What tracked well.** On the original nine, median per-flight positional RMS error relative to the active reference was 1.76 cm for DroneVLN and 1.77 cm for Astra. On the first prism layout it was 2.01 and 1.88 cm. On the photo layout it was 1.9 and 1.7 cm. A controller accurately holding an unsuitable reference can still post a small error. A useful definition is `RMS = sqrt(mean(||p_measured − p_reference||²))` over one flight, followed by a median across flights. This quantity differs from expert action error, object distance and mission completion.

**What broke.** The new local checkpoint struggled with target selection, motion magnitude and final holds. The general model did well on many gate missions with explicit geometric guidance, yet proposed repeated obstructed references from some mat starts. All three of its mat passages were at the wide gate. It missed the five tall-gate missions. The mat changed how the drone had to approach the gate. The logs identify failed proposals and outcomes. They do not prove a particular internal reasoning error.

### Case files for the website

| Pair | Observed behavior | What the reader can infer |
|---|---|---|
| O03 · [lower opening](../evidence/ben_checkpoint_comparison/replays-30fps/gate_pass/2-worlds.mp4) | Both passed. Astra crossed at about 5.98 s and cleared at 10 s. DroneVLN crossed at 32.71 s and cleared around 40.4 s. | The same binary success can conceal a large transit-time difference. |
| O04 · [find the dog](../evidence/ben_checkpoint_comparison/replays-30fps/find_dog/2-worlds.mp4) | Both passed. DroneVLN had only 12/226 plans accepted. | Retaining an earlier hold can preserve a valid terminal viewpoint. |
| O05 · [gate identity](../evidence/ben_checkpoint_comparison/replays-30fps/single_g2_upper_gate_val_00/2-worlds.mp4) | DroneVLN selected Gate 1 upper when asked for Gate 2 upper. The offset lower-to-dog trial made the opposite gate-number error. | Score gate identity separately from selecting a height. |
| O08 · [extra crossing](../evidence/ben_checkpoint_comparison/replays-30fps/transit_g2_upper_dino_val_00/2-worlds.mp4) | Astra reached the gate and dinosaur phases but added an invalid crossing. DroneVLN ended on clearance. | A good-looking final frame is insufficient to prove route validity. |
| O09 · [held-out composition](../evidence/ben_checkpoint_comparison/replays-30fps/composition_g1_upper_dino_test_00/2-worlds.mp4) | Astra cleared at 14.74 s and satisfied the dinosaur view by 43.9 s. DroneVLN stopped at 36.26 s without a verified crossing. | One live example from a 24-episode split. It is not a 24-start evaluation. |
| P01 · [dog approach](../evidence/warehouse_prisms/videos-30fps/approach_dog/1-DroneVLN.mp4) | The dog stayed in view, but final-second speed reached 0.25 m/s. | A robot asked to observe must also stop. |
| F08 · [upper to dinosaur](../evidence/warehouse_photo_layout/videos-30fps/gate_1_upper_to_dinosaur/3-Astra.mp4) | Astra exited correctly, then hit a contact or clearance stop at 26.44 s. | Eight full exits in the photo layout produced seven completed gate missions. |
| F04 → M04 · [earlier](../evidence/warehouse_photo_layout/videos-30fps/gate_1_lower/3-Astra.mp4) and [mat](../evidence/warehouse_blue_mat/videos-30fps/gate_1_lower/3-Astra.mp4) | Astra went from 11/11 proposals accepted and a pass to 0/11 and a miss. DroneVLN accepted 9/11 on the mat and stopped for clearance. | The new start exposed a failure despite a verified feasible reference. Both mat flights failed, for different reasons. |
| M01 · [dog approach](../evidence/warehouse_blue_mat/videos-30fps/approach_dog/2-worlds.mp4) | Both passed. DroneVLN accepted 9/9 proposals, Astra 1/9. | The same task result need not imply similar use of the executor. |
| M11 · [wide right to dinosaur](../evidence/warehouse_blue_mat/videos-30fps/gate_2_right_to_dinosaur/2-worlds.mp4) | Both had 16/16 plans accepted. Only Astra completed the mission. | Correctly formatted, feasible commands may make insufficient progress. |

### One flight examined numerically

For M11, inspect `{openvla,codex}/gate_2_right_to_dinosaur/{decisions,trace}.json` inside the [blue-mat archive](../evidence/warehouse_blue_mat/flight-evidence.zip). The far row of the first request had about 0.041 m forward for DroneVLN and 0.450 m forward for Astra. These are exposure-relative predictions. To measure actual progress, project each logged position onto the portal normal.

```text
n = [cos(portal_yaw), sin(portal_yaw), 0]
signed_depth(t) = dot(position(t) − portal_center, n)
```

DroneVLN's largest signed depth was about −0.971 m. Its body center stayed on the approach side throughout. Astra's first nonnegative trace sample was about 9.86 s and its largest depth was +1.178 m. This derived diagnostic uses 50 Hz samples and the [published portal](../evidence/warehouse_blue_mat/scene_graph.json). It does not replace the full-body passage or final view scorer. It gives the viewer a physical explanation for the side-by-side video without guessing about model internals.

## T14 Interpretation and next tests

### Answer to the original question

The simulator shows that a short-horizon waypoint interface can connect image-and-language policies to a motor-driven aircraft model. It supports controlled comparisons, produces auditable data and reveals failures that endpoint prediction alone misses. On the selected final starts, Astra completed many more full missions. DroneVLN returned plans much faster and improved over its parent on a fixed-image transit diagnostic. The strongest local-policy weakness in the new warehouse was completing gate passages. Astra's largest controlled decline occurred when the start moved to the blue mat. A fast reply, a smooth flight, an accepted path and a successful mission should each have their own measure.

| Design issue | Supported conclusion | Remaining uncertainty |
|---|---|---|
| Robustness | Same geometry with different XY changed the strong policy from 10 to 5 completions out of 11 | How often the result recurs over fresh starts, paraphrases and repeated requests |
| Efficiency | Local inference used much less wall time per request. Revised demonstrations reached gates sooner | End-to-end live throughput, GPU memory and power on deployment hardware |
| Durability and recovery | Reusable scene assets, hashes, resumable collection and preserved rejection logs support repeatability | Mechanical durability, battery endurance, wear and fail-safe performance are unmeasured |
| Safety | Screened references, explicit clearance stops and terminal tests reveal unsafe or incomplete trials | Simulated envelopes simplify actual propeller geometry, contacts and sensing uncertainty |
| Generalization | One held-out composition and distinct warehouse layouts challenge familiar policies | A few selected starts cannot establish generalization to unseen buildings or dynamic environments |
| Fairness | Pairs share scene information and execution settings | Different model architecture, prompts, training and server conditions remain coupled |

### Prioritized experiments for future work

These are proposals. Keep them out of the completed-work timeline.

1. **Separate gate identity from motion.** Hold image, map and starting pose fixed while changing only the named gate or opening in feasible counterfactual instructions. Measure correct first approach, portal ID, height or side, full exit, safety and final success. Measure response to swapped labels with the accompanying map updated consistently. Include conditions that make both alternatives reachable.
2. **Preserve progress and stopping.** Compare the full instruction against full instruction plus measured crossing state or a short history of recent positions. Derive that history from the current flight. Compare extra crossings, reversals, time spent stalled, retention after the first valid view and terminal speed. The clause-only fixed-image experiment is insufficient to select a winner.
3. **Change data balance with controls.** Compare the parent, continuous-only continuation, mixed old and new examples, and phase-balanced sampling at a fixed training budget. Preserve viewpoint, braking and hold examples while increasing gate entry, transit, exit, wrong-approach correction and transition coverage. Keep related source demonstrations and near-duplicate starts in one split. Fit decoder statistics on training data alone. Record the fraction of targets outside each component range and monitor quantization near zero.
4. **Separate geometry from appearance.** Vary launch XY over a feasible grid while holding scene, camera and timing fixed. Then change only visual appearance, then portal geometry, and then map or pose precision. Evaluate each axis on the same paired starts. The initial warehouse change varied too many factors to assign it to splat appearance alone.
5. **Test information dependence.** Compare full input with controlled removal or perturbation of vision, pose, object identities and portal locations, validating the intended adapter behavior each time. Track changes in the first proposal and the closed-loop score. Shared map access does not prove map use.
6. **Test the clock.** Use recorded service delays to compare pause, active hover and continuous execution under controlled conditions. Report stale or rejected responses, time to completion on both clocks, motion smoothness, true energy measurements if available and results under bounded localization error. Treat a physics-paused benchmark as the reference condition.
7. **Improve inference about success.** Predefine new evaluation starts, repeat relevant runs, publish paired outcome counts and uncertainty with the correct unit of analysis. Group by mission and start. Do not count frames, alternative camera angles or repeated model requests as independent missions. Keep development trials separate from a fresh final suite.

**Draft conclusion for the site**

> We could follow short motion commands to within a few centimeters and still fail an instruction. The failures often appeared at transitions. A drone could find the right height at the wrong gate, see the dog and keep moving, or cross an opening twice. The next training and evaluation cycle should measure these decisions explicitly. The blue-mat launches also showed why a plausible start matters. Moving the drone changed the approaches it had to plan even when every landmark stayed fixed.

## T15 Evidence and reproduction guide

### Where the work lives

| Subject | Repository entry points | What to cite or extract |
|---|---|---|
| Scene, preparation and gates | [setup](../../../scripts/prepare_vla.sh), [scene](../../../drone_vla/scene.py), [gates](../../../drone_vla/gates.py), [layouts](../../../configs/vla/gate_layouts/) | Versioned asset sources, placements, light and collision configuration |
| Pilot interaction | [HID launch](../../../scripts/run_vla_hid.sh), [calibration](../../../drone_vla/hid_calibration.py), [recording](../../../drone_vla/recording.py) | Device paths and privacy-safe setup diagram, input semantics and synchronized logging |
| Mission engineering | [mission guide](../flight_missions.md), [collection](../../../drone_vla/flight_collection.py), [validation](../../../drone_vla/flight_validation.py), [geometry](../../../drone_vla/trajectory_validation.py) | Task compiler, motion, ordered passages, rendering and admission |
| Releases | [single-target export](../../../drone_vla/waypoint_dataset.py), [achieved motion labels](../../../drone_vla/waypoint_labels.py), [three-target export](../../../drone_vla/scene_waypoint_dataset.py), [migration](../../../drone_vla/migrate_vln_waypoints.py) | Observation schema, transforms, split manifests and label invariants |
| Expert-informed collection | [pilot analysis](../evidence/ben_flights/analyze.py), [generator](../evidence/expert_transit/campaign.py), [evaluation](../evidence/expert_transit/evaluate.py), [reader](../evidence/expert_transit/read_dataset.py), [training launcher](../evidence/expert_transit/train.sh) | Pilot-derived design vs measured generator results |
| Inference | [environment](../../../scripts/setup_openvla_inference.sh), [import](../../../scripts/import_openvla_checkpoint.py), [launch](../../../scripts/run_vla_inference.sh), [evaluation](../../../drone_vla/waypoint_eval.py) | How local, recorded, Codex and optional API adapters share the contract |
| Closed loop | [scheduler](../../../drone_vla/inference_schedule.py), [reference executor](../../../drone_vla/waypoint_execution.py), [simulator](../../../drone_vla/waypoint_sim.py), [firmware](../../../flightstack_sim/clocked_firmware.py) | Timing, identity checks, accepted and rejected plans, simulation vs live paths |
| Analysis and replay | [original scorer](../evidence/controller_robustness/score.py), [warehouse scorer](../evidence/warehouse_prisms/results.py), [replay renderer](../evidence/ben_checkpoint_comparison/render_views.py), [pairing](../evidence/ben_checkpoint_comparison/combine_views.py) | Metric definitions, data lineage, camera placement and panel order |
| Test coverage | [clocked integration](../../../tests/vla/test_clocked_waypoints.py), [executor](../../../tests/vla/test_waypoint_execution.py), [scene data](../../../tests/vla/test_scene_waypoint_release.py), [HID](../../../tests/vla/test_hid_sdl.py), [other VLA tests](../../../tests/vla/) | Cite a test for the condition it exercises. A file's presence is not a fresh test pass. |

### Verification routes for an independent reader

**Level 1 · Scores and figures.** Read the linked summary tables and CSVs without running Isaac. Group each source by task within its cohort, match its two policies and compare the success fields. Use the [matched index](matched-runs.csv) to find supporting clips. A study's own source CSV and scorer are authoritative if an editorial extract changes.

**Level 2 · Inspect an actual decision.** With Git LFS media present locally, these read-only commands show the M11 graph, the first proposals and the path to the matching camera image. Run from the repository root. The saved bytes are the original evidence. Inspect the ZIP locally for private fields before redistributing anything.

```bash
study=docs/vla/evidence/warehouse_blue_mat
cat "$study/scene_graph.json"
unzip -p "$study/flight-evidence.zip" codex/gate_2_right_to_dinosaur/decisions.json | head -n 26
unzip -p "$study/flight-evidence.zip" openvla/gate_2_right_to_dinosaur/decisions.json | head -n 26
unzip -Z1 "$study/flight-evidence.zip" | grep 'gate_2_right_to_dinosaur/requests/000000.png'
```

For timing, match each backend and task to its `decisions.json`, count `status == accepted`, compare `capture` to `stamp` and take the median of the pooled `wall_latency_s` values. In the original archive the key is backend, cohort and episode hash from [flights.csv](../evidence/ben_checkpoint_comparison/flights.csv). In the other archives the key is backend and task. The four evidence bundles are [original](../evidence/ben_checkpoint_comparison/flight-evidence.zip), [initial prisms](../evidence/warehouse_prisms/flight-evidence.zip), [photo layout](../evidence/warehouse_photo_layout/flight-evidence.zip) and [blue mat](../evidence/warehouse_blue_mat/flight-evidence.zip).

**Level 3 · Re-render or rescore.** The cohort READMEs in T12 give the commands and separate output directories. Restore versioned LFS assets. Inspect recorded traces and scores first. Rendering from stored poses does not require a new policy rollout. Replaying a stored answer and requesting a fresh model prediction are different experiments.

**Level 4 · Reproduce new simulation or training.** Use the [inference guide](../waypoint_inference.md), [original training guide](../scene_waypoint_training.md), [continuous release guide](../evidence/expert_transit/README.md) and [checkpoint guide](../../../checkpoints/ben-3ep/README.md). Fresh runs can require Isaac, CUDA, matching Python environments, FFmpeg, private upstream flightstack sources, external scene and training forks, model weights or authenticated model access. A test fixture exercises the integration without a service call. Use distinct run directories and record software revisions. Private dependencies should be disclosed without exposing any credentials or promising turnkey reproduction.

### Publication and credit inventory

- **Team-supplied information needed** — team number and designation, name and bio for each student, specific contributions with a supporting artifact, names to credit, campus access decisions, source licenses and a dated boundary around Showcase. Ask each contributor to review the wording.
- **Hardware evidence needed** — photos of the physical transmitter and actual demo setup, component identifiers and data sheets, confirmed build work, and the approved hardware demonstration description. If an aircraft was used separately, request the exact task, flight logs, photos and safety context. Keep those results in their own section.
- **Attribution** — credit Ben for expert simulator piloting and Alex for the trusted physical calibration. Confirm how to acknowledge the reconstruction work, gate asset designers, flightstack maintainers, training contributors, OpenVLA-Mini and upstream libraries. Identify inherited infrastructure and any additional authorizations needed.
- **Material available locally** — the original scene release, `ben_continuous_256_scene.zip`, corresponding recordings and reproduction kit under `outputs/datasets/`. The latter can contain source, telemetry, weights and other restricted materials. Do not link the entire kit from a public page by default. Use small approved extracts with provenance.
- **Material to make later** — a purpose-and-action narration, annotated architecture and frame diagrams, team and hardware content, accessible captions, a reviewed public artifact manifest and a course crosswalk. The [media brief](media.md) provides the edit plan.
