# GPT-6.2 Astra flight report

[Solo reel](astra.mp4) · [Paired reel](paired.mp4) · [Study and protocol](README.md)

GPT-6.2 Astra completed **6/9** missions. It passed 4/4 original starts, 1/4 newer validation starts, 1/1 held-out composition starts.

| Task · solo clip | Outcome | Ordered phases reached | End time (sim s) | Terminal peak speed (m/s) |
|---|---|---|---:|---:|
| [Approach and observe the dog](clips/astra/approach_dog.mp4) | Pass | approach (3.0 s) | 28.0 | 0.025 |
| [Observe the dog from above](clips/astra/observe_above.mp4) | Pass | above (3.4 s) | 26.0 | 0.005 |
| [Gate 1 lower](clips/astra/gate_pass.mp4) | Pass | gate (10.0 s) | 90.0 | 0.006 |
| [Turn and find the dog](clips/astra/find_dog.mp4) | Pass | find (1.0 s), find (22.6 s) | 82.0 | 0.025 |
| [Gate 2 upper](clips/astra/single_g2_upper_gate_val_00.mp4) | Pass | pass (18.8 s) | 47.0 | 0.022 |
| [Gate 1 lower → dog, offset start](clips/astra/recovery_g1_lower_dog_val_00.mp4) | Clearance stop | None | 23.2 | 0.202 |
| [Gate 1 lower → dog](clips/astra/transit_g1_lower_dog_val_00.mp4) | Clearance stop | pass (9.9 s) | 16.9 | 0.212 |
| [Gate 2 upper → dinosaur](clips/astra/transit_g2_upper_dino_val_00.mp4) | Miss | pass (18.8 s), view (76.9 s) | 94.0 | 0.008 |
| [Gate 1 upper → dinosaur](clips/astra/composition_g1_upper_dino_test_00.mp4) | Pass | pass (14.8 s), view (43.9 s) | 88.0 | 0.020 |

## Where Astra succeeded and failed

Astra passed all five single-goal starts. On the held-out Gate 1 upper → dinosaur start, it crossed at 10.33 simulated seconds, cleared the opening by 14.74 s and satisfied the viewing requirement by 43.9 s. All 28 plans were accepted.

Changing the start changed the lower-gate failure. From the offset start, Astra reached the clearance stop at 23.2 s without a verified crossing. From the ordinary start, it crossed at 5.67 s, then ended at 16.88 s before acquiring the required dog view. All 12 waypoint sets across those two flights had passed the planner's checks. A checked reference still leaves tracking error and motion between control updates. The logs combine contact and clearance violations in one flag.

Gate 2 upper → dinosaur was different. Astra crossed at 14.71 s and achieved the required dinosaur view at 76.9 s, with a terminal peak speed below 1 cm/s. An extra gate crossing violated the route. The executor also rejected 22 of its 50 plans on this start as obstructed. A prompt that remembers which opening has already been cleared is worth testing on a matched run with the full instruction. The active-clause replay below did worse on this route.

## Flight execution

The executor accepted 154/176 waypoint sets. Across all 176 requests the median wall latency was 7.98 s. The median of the nine per-flight RMS tracking errors was 1.77 cm. Two flights ended at the simulator’s contact or clearance check. The flight CSV records plan acceptance, achieved distance, average speed including holds and tracking error for each start.

## Expert-frame replay

On 24 expert camera frames, mean position error was 7.53, 14.22 and 20.59 cm at the three horizons. Mean absolute heading error at 1.5 s was 10.97°. Holding the exposure position would have averaged 30.10 cm at that horizon.

## Validation prompt diagnostic

On three compound validation trajectories, an oracle picked the current instruction clause from the expert’s gate-crossing time. Each backend saw the same image and state under each wording. Values are mean 1.5-second position errors over three images per phase.

| Expert phase | Full instruction | Active clause |
|---|---:|---:|
| Before the gate | 24.11 cm | 24.21 cm |
| After gate exit | 19.69 cm | 27.36 cm |

[Flight measurements](flights.csv) · [Individual waypoint errors](frame-errors.csv) · [Diagnostic predictions](clauses.csv)
