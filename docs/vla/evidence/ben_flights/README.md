# Ben’s expert simulator flights

Ben flew 24 accepted demonstrations totaling 483.22 simulated seconds on a calibrated RadioMaster Zorro in Betaflight Angle mode. The strongest cue for the synthetic generator is **when he turns**. He used sustained yaw on approach and between openings, carried translation through the gate, then largely centered the yaw stick after the final crossing. The accepted batch includes three repetitions per instruction, one pilot and one layout. It describes successful examples on this course. [Phase and task measurements](controls.csv)

![Stick deflections by maneuver phase and individual crossing speeds for the pilot and synthetic controller](flight-controls.png)

## Mission distribution

The six object approaches account for 20% of flight time, the twelve single passages for 50%, and the six round trips for 30%. Dog and dinosaur approaches share one group in the source manifest but have different instructions and motion profiles. Each row below shows the median of three flights. Path length is distance traveled in 3D. [Individual flights](flights.csv)

| Instruction | Flights | Duration (s) | Path (m) | Median flight speed (m/s) |
| --- | ---: | ---: | ---: | ---: |
| Approach dinosaur | 3 | 19.5 | 4.99 | 0.227 |
| Approach dog | 3 | 12.0 | 1.74 | 0.127 |
| Gate 1 lower, forward | 3 | 18.8 | 5.29 | 0.219 |
| Gate 1 upper, forward | 3 | 17.0 | 7.40 | 0.476 |
| Gate 2 lower, forward | 3 | 20.2 | 5.85 | 0.360 |
| Gate 2 upper, forward | 3 | 24.4 | 6.77 | 0.281 |
| Gate 1 lower out, upper back | 3 | 28.5 | 11.13 | 0.359 |
| Gate 2 lower out, upper back | 3 | 22.5 | 9.44 | 0.443 |

## How Ben flew the gates

Interpolating the body center through both recorded gate planes recovered precisely the requested gate, opening, order and direction on all 18 gate flights. The 24 crossings include 18 outbound passages and six upper-opening returns. The measurement describes passage through the opening at its plane. The operator supplied the success labels. [All crossings with position, speed and direction](passages.csv)

- **Speed and direction.** Median speed at the plane was 0.444 m/s, with the middle 80% spanning 0.268–0.811 m/s. On the six round trips alone, the median outbound speed was 0.416 m/s and median return speed was 0.725 m/s. Time between the two crossings ranged from 5.76 to 11.79 s. Direction, height, goal phase and starting pose vary together in these examples.
- **Placement.** The median absolute displacement from opening center was 12.4 cm laterally and 11.4 cm vertically. The median angle between travel velocity and the nearest gate normal was 25.1°. All 18 forward crossings passed on the negative side of the local gate X axis. This course-specific bias is a reason to test both lateral offsets on new starts before adopting a general side preference.
- **Settling.** Median 3D speed was 0.461 m/s in crossing windows, 0.288 m/s after the last crossing and 0.115 m/s in the final second across all tasks. The final second is a time window chosen from a curated clip. It can contain residual travel as well as hover. Use these examples for braking and recentering while scoring the benchmark’s actual terminal dwell and speed requirements separately.

## Controls and timing

Roll, pitch and yaw are signed percentages of full deflection from center (−100 to +100). Throttle is a percentage from low to high (0 to 100). These are measured RC inputs before firmware response. Throttle stick position is distinct from motor thrust. Percentiles weight each simulated second equally and include holds. [Full signed and absolute distributions](controls.csv)

| Input | 10th percentile | Median | 90th percentile | 90th percentile of absolute deflection |
| --- | ---: | ---: | ---: | ---: |
| Roll | −1.2% | 0.0% | +1.6% | 3.2% |
| Pitch | −0.8% | +0.4% | +3.0% | 3.4% |
| Yaw | −28.6% | 0.0% | +0.6% | 30.8% |
| Throttle | 16.2% | 18.0% | 20.1% | — |

| Flight phase | Time (s) | Median 3D speed (m/s) | 90th percentile absolute yaw stick | 90th percentile absolute heading rate |
| --- | ---: | ---: | ---: | ---: |
| Object approach, before final second | 90.67 | 0.161 | 27.6% | 37.6°/s |
| Gate approach, before crossing window | 228.40 | 0.326 | 33.8% | 51.2°/s |
| Within 0.75 s of a gate crossing | 36.00 | 0.461 | 10.6% | 10.8°/s |
| Between crossing windows on a round trip | 44.07 | 0.424 | 35.0% | 53.2°/s |
| After last crossing window, before final second | 60.07 | 0.288 | 0.4% | 0.5°/s |
| Final second of all 24 flights | 24.00 | 0.115 | 0.4% | 0.5°/s |

Dog and dinosaur approaches illustrate why a single yaw distribution would mislead. The 90th percentile of absolute yaw input was **2.0% for the dog** and **31.4% for the dinosaur**. Across all flights, roll, pitch and yaw exceeded 5% deflection for 4.4%, 3.8% and 28.2% of recorded time, respectively. Pitch and yaw simultaneously exceeded that threshold for 0.7%.

Controls persisted over time. At a lag of 0.25 s, median within-flight autocorrelation was 0.95 for yaw, 0.69 for pitch, 0.55 for roll and 0.24 for throttle. Yaw was still at 0.72 after one second. For generation, an entire turn with its speed and height profile is a better sampling unit than independent draws from four stick histograms. [Per-flight control persistence](control-persistence.csv)

## Comparison with the existing synthetic release

These are comparisons by **mission**, with three human demonstrations and 40 synthetic training flights per row. Starts, trimming and endpoint conditions differ. The gate-plane speed is the most directly comparable measurement. Each duration and speed column gives a median across flights. [Synthetic flight measurements](synthetic-comparison.csv)

| Mission | Ben / synthetic duration (s) | Ben / synthetic median flight speed (m/s) | Ben / synthetic crossing speed (m/s) |
| --- | ---: | ---: | ---: |
| Dog approach | 12.0 / 10.2 | 0.127 / <0.001 | — |
| Dinosaur approach | 19.5 / 36.6 | 0.227 / 0.009 | — |
| Gate 1 lower, forward | 18.8 / 41.0 | 0.219 / 0.015 | 0.352 / 0.232 |

All 40 synthetic Gate 1 lower crossing speeds fell between **0.214 and 0.250 m/s**. Ben’s three were **0.202, 0.352 and 0.446 m/s**. He flew one below the synthetic band and two above it. The existing collection profile sets a 0.25 m/s reference speed, 0.30 m/s gate qualification limit, 12°/s reference yaw rate and 1 cm of start XY variation. These are choices for the demonstration generator. [Collection profile](../../../../configs/vla/missions/collection_1000.yaml)

At the checkpoint’s 1.5 s horizon, 64.6% of 1,352 human observation windows exceeded the stored training percentiles on at least one translation axis. By axis the rates were 33.9% forward, 18.9% left and 39.1% up. Yaw exceeded its own range in 28.9%. Translation exceeded range for 74.8% of windows beginning near a crossing and 90.2% of those beginning between crossings. A window can exceed several axes. The action encoder and decoder need calibration in vertical motion and turns as well as forward speed. [All three horizons by task, phase and component](waypoint-ranges.csv)

## Transfer into the next generator

1. **Model whole maneuvers.** Fit gate-relative paths from approach through exit. Preserve each example’s linked speed, lateral and vertical offsets, and heading evolution. Apply the same idea to object-relative approach and braking. Use the calibrated sticks to check that the resulting controller behavior has the observed timing. Keep achieved future poses as the VLA labels. Continue using existing demonstrations for tasks outside Ben’s eight instructions, such as orbit.
2. **Start with a measurable, modest pace change.** For Gate 1 lower, target approximately **0.27 m/s median achieved speed at the plane** in the first faster condition, about 15% above the measured 0.232 m/s baseline and within the current 0.30 m/s gate criterion. Retain slower passages. Measure achieved transit speed separately for each maneuver. Test higher expert speeds as a separate simulator collection condition that explicitly accounts for the existing qualification settings. Preserve braking authority, clearance checks and terminal dwell. Leave wind and hover disturbance independent of pilot style.
3. **Run a paired collection pilot.** For each of the eight instructions, use three fresh starts and two pace settings (48 flights). Use the same start for each pair. Reserve one of Ben’s three runs per instruction from template fitting and keep all variants of a source trajectory in one split. The descriptive summaries above include all 24, so reserve fresh starts for final evaluation. Verify the pilot and synthetic gate transforms and camera mounts before replaying an absolute pose. Render new images with the inference camera and the original action horizons.
4. **Qualify before training.** Check ordered gate crossings and full exits, contact, final view and dwell, and achieved speed per phase. Compare the distributions of crossing offsets, approach angles, turnaround duration and heading rate with the reserved expert runs. Log decoder clipping per component and horizon. Fit new action statistics on the combined training split and encode old and new labels consistently. Promote on closed-loop mission completion and contact rate alongside the increase in transit speed. Full-speed copying or RC noise alone would leave the measured phase and decoder issues unresolved.

## Reproduce the analysis

Use the corrected `batch_01_v1` from `vla_bendata_batch_02.zip`. The inner archive SHA-256 is `7c41d654cd79e1104121240fd0666db0eff136bfd9e6f941a54987f78f57ab4b`. The audit checks each telemetry hash and the calibrated channel order against armed HID packets. It uses the applied RC at each 400 Hz physics interval, which accounts for held inputs between asynchronous packets. Gate events are interpolated from adjacent 3D positions using each recording’s aperture dimensions and transform. Phase windows are exclusive. Heading rate is the derivative of unwrapped world yaw. The 3 Hz waypoint audit uses only observations with a full 1.5 s future, so the final second contributes to controls only.

With the archived source extracted and the original synthetic recordings and checkpoint statistics available locally, run from the repository root:

```bash
audit=docs/vla/evidence/ben_flights
scripts/run_vla_cpu.sh "$audit/analyze.py" /path/to/batch_01_v1 /tmp/ben-flight-analysis
MPLBACKEND=Agg scripts/run_vla_cpu.sh "$audit/plot.py" /tmp/ben-flight-analysis
```
