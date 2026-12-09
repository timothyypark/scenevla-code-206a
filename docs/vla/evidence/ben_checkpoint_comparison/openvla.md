# OpenVLA-Mini Ben 3ep flight report

[Solo reel](openvla.mp4) · [Paired reel](paired.mp4) · [Study and protocol](README.md)

OpenVLA-Mini Ben 3ep completed **2/9** missions. It passed 2/4 original starts, 0/4 newer validation starts, 0/1 held-out composition starts.

| Task · solo clip | Outcome | Ordered phases reached | End time (sim s) | Terminal peak speed (m/s) |
|---|---|---|---:|---:|
| [Approach and observe the dog](clips/openvla/approach_dog.mp4) | Miss | approach (13.5 s) | 28.0 | 0.138 |
| [Observe the dog from above](clips/openvla/observe_above.mp4) | Miss | above (3.6 s) | 26.0 | 0.083 |
| [Gate 1 lower](clips/openvla/gate_pass.mp4) | Pass | gate (40.4 s) | 90.0 | 0.007 |
| [Turn and find the dog](clips/openvla/find_dog.mp4) | Pass | Search away (1.0 s), observe (20.8 s) | 82.0 | 0.004 |
| [Gate 2 upper](clips/openvla/single_g2_upper_gate_val_00.mp4) | Miss | None | 47.0 | 0.167 |
| [Gate 1 lower → dog, offset start](clips/openvla/recovery_g1_lower_dog_val_00.mp4) | Miss | None | 89.0 | 0.052 |
| [Gate 1 lower → dog](clips/openvla/transit_g1_lower_dog_val_00.mp4) | Miss | None | 91.0 | 0.021 |
| [Gate 2 upper → dinosaur](clips/openvla/transit_g2_upper_dino_val_00.mp4) | Clearance stop | None | 32.7 | 0.071 |
| [Gate 1 upper → dinosaur](clips/openvla/composition_g1_upper_dino_test_00.mp4) | Clearance stop | None | 36.3 | 0.035 |

## Where Ben 3ep succeeded and failed

On the four original starts, Ben 3ep passed the lower gate and the turn-to-find-the-dog mission. Its lower-gate crossing came at 32.71 simulated seconds, compared with Astra's 5.98 s from the identical start. In both failed dog-view missions the scorer credited the observation phase before the drone left the final viewing pose. On the approach mission it also exceeded the 0.12 m/s terminal speed limit.

The turn-to-find mission deserves a closer look despite the pass. OpenVLA submitted 226 plans. The executor accepted 12 and rejected 214 as obstructed. It could remain within the viewing and stopping criteria while the executor retained the previous reference. Counting a mission pass alone hides those rejected proposals.

On the four newer validation starts, two misses identify a gate-selection problem. Asked for Gate 2 upper, Ben 3ep flew through Gate 1 upper. From the offset start, asked for Gate 1 lower, it flew through Gate 2 lower. Both flights used the requested opening height and every proposed plan was accepted. On the ordinary Gate 1 lower → dog start, it never completed the passage and 42 of 68 proposals were rejected. On Gate 2 upper → dinosaur, it ended at a clearance stop before completing the passage.

For a training iteration, pair the same start and camera with demonstrations for different named gates and score correct gate identity separately from opening height. Include post-arrival holds for the dog views. A uniform increase in waypoint size would leave both observed errors unaddressed. Test these changes on unused start seeds before drawing a broader conclusion.

On the reserved Gate 1 upper → dinosaur start, the simulator stopped Ben 3ep at 36.26 s without a verified gate crossing. The executor accepted 11 of its 19 proposals. Astra completed both phases from this start. This split contains 24 possible starts and the live comparison used one.

## Flight execution

The executor accepted 147/411 waypoint sets. Across all 411 requests the median wall latency was 0.20 s. The median of the nine per-flight RMS tracking errors was 1.76 cm. Two flights ended at the simulator’s contact or clearance check. The flight CSV records plan acceptance, achieved distance, average speed including holds and tracking error for each start.

## Expert-frame replay

On 24 expert camera frames, mean position error was 6.87, 13.41 and 19.68 cm at the three horizons. Mean absolute heading error at 1.5 s was 10.26°. Holding the exposure position would have averaged 30.10 cm at that horizon.

## Validation prompt diagnostic

On three compound validation trajectories, an oracle picked the current instruction clause from the expert’s gate-crossing time. Each backend saw the same image and state under each wording. Values are mean 1.5-second position errors over three images per phase.

| Expert phase | Full instruction | Active clause |
|---|---:|---:|
| Before the gate | 2.72 cm | 5.72 cm |
| After gate exit | 20.07 cm | 19.62 cm |

[Flight measurements](flights.csv) · [Individual waypoint errors](frame-errors.csv) · [Diagnostic predictions](clauses.csv)
