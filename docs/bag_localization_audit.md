# Real-bag gate observations and the localization gap

The bags do not currently provide a validated world trajectory or body
velocity. Logged position xyz is identically zero in the complete sysID bags;
the separate pose orientation varies, while raw-IMU orientation is identity.
These fields must not become trajectory or imitation-learning labels. Current
Costa Mesa policy training uses ideal simulated state and projected map gates.

The existing simulated GateNet/pilot evaluation uses simulated VIO drift,
attitude and map association. Its simulated success rate does not establish
localization on the recorded camera/IMU stream. The first real-image audit
runs the existing, unchanged `gatenet_pilot.onnx` through OpenCV DNN CPU on
120 uniformly spaced images per complete bag, covering 8–92% of its duration.
It keeps the existing 384-square RGB input, 0.5 mask threshold and opening
contour extraction. It applies no brightness enhancement or manual selection.

| Bag | Images with opening candidates / 120 | Candidates | Recorded calibration supports PnP | Best reprojection median / p90 |
| --- | ---: | ---: | --- | --- |
| 20260917 204052 flight | 46 | 48 | No: CameraInfo has zero K, no distortion and zero image dimensions | unavailable |
| 20260920 004257 flight | 85 | 135 | Yes | 2.30 / 28.10 px |
| 20260918 172311 sysID | 92 | 120 | Yes | 1.35 / 3.70 px |

These are availability and geometric-consistency measurements, not detector
recall, localization accuracy or a controlled illumination comparison. All
three overlay panels were inspected. False or distorted openings, occlusion,
partial frames and missing detections remain visible. The September 17 bag
is retained as detector evidence without inventing metric calibration.

For calibrated bags, `solvePnPGeneric(IPPE_SQUARE)` uses the documented square
corner order and a 1.5 m opening. Both positive-depth hypotheses are saved,
with their rotation, camera-relative center and pixel residual. The square
orientation remains subject to corner-order symmetry and gate identity is
unknown. In the September 20 flight, 39 candidates have **both** hypotheses
below 3 px; the sysID bag has 51. A low reprojection error does not resolve
that ambiguity. Recorded intrinsics differ between bags and from the current
Kalibr calibration; their accuracy and extrinsic/time alignment still need
independent validation. See the [OpenCV PnP documentation](https://docs.opencv.org/4.13.0/d5/d1f/calib3d_solvePnP.html).

The [full reports and overlays](validation_20260920/gate_observations/summary.json)
retain compressed-image hashes, timestamps, original bag hashes from the full
integrity audit, calibration, model hash, all candidates and both hypotheses.
The OpenCV 5.0 implementation passes three integration cases using the actual
recorded distortion, independent projection and known poses. That checks
solver wiring and units, not real-image accuracy. The CPU timings measured
during this audit are not a deployment benchmark.

Reproduce with the numeric analysis environment containing OpenCV, Torch,
Pillow, `mcap` and `mcap_ros2`:

```bash
PYTHONPATH="$PWD" uv run --no-project --python "$ANALYSIS_PYTHON" \
  python scripts/validation/audit_mcap_gate_observations.py \
  --audit-json logs/validation_20260920_090830/bag_audit/flight_20260917_204052.json \
    logs/validation_20260920_090830/bag_audit/flight_20260920_004257.json \
    logs/validation_20260920_090830/bag_audit/sysid_20260918_172311.json \
  --model checkpoints/gatenet/gatenet_pilot.onnx \
  --output /absolute/path/to/new-gate-audit --frames 120
```

The user confirms that all bags were flown on the real Costa Mesa course.
This supplies a common surveyed-map constraint for offline reconstruction.
The current repository survey represents 12 stations per lap: 11 physical
openings plus the painted timing line. Virtual timing planes are excluded
from visual matching; duplicated second-lap gates are deduplicated.

`scripts/validation/localize_gate_map.py` now performs offline global camera
relocalization from the saved real observations. It enumerates gate identity,
viewing side and square symmetry, jointly fits the two largest openings, and
retains distinct pose alternatives. Third and later detections are withheld
from fitting and ranking. A real OpenCV integration test projects three
surveyed gates with recorded distortion, recovers the camera to below 1 mm
in that noiseless case and predicts the withheld third opening below 0.001 px.

The [real map-fit reports](validation_20260920/offline_gate_map/flight_20260920_004257.json)
contain 38 multi-opening flight frames and 27 sysID frames. Both fitted gates
are below 10 px in 14 and 20 frames respectively. These fits remain ambiguous:
flight sample27 has mirror locations approximately `(−5.60, −10.11, 2.20)`
and `(5.61, 10.11, 2.20)` metres, both at 1.83 px mean residual. Additional
withheld openings reject many apparently good two-gate fits. No best-fit
single frame is promoted to a trusted world position.

The first own serial OpenVINS replay on flight004257 uses a frozen copy of
the existing flightstack x10-noise baseline and the self-consistent remounted
Kalibr chain, with two CPU threads. The shared raw-image conversion was
completed before reuse; original inputs and other running experiments were
not modified. The replay fails its 30 m/s trajectory-jump check 20.38 s after
initialization. Its full state archive also shows substantial vertical drift.
[Configuration provenance and failed status](validation_20260920/offline_vio_01/manifest.json)
are retained. Mount applicability, initialization and timing remain hypotheses
to examine; the failure does not by itself identify a wrong camera mount.

An offline [COLMAP reconstruction](https://colmap.github.io/tutorial) is also
running on 2 Hz camera samples plus every original gate-audit frame. It uses
fixed recorded intrinsics, lossless half-resolution images, RootSIFT and
sequential geometric matching. Joint scene/camera optimization can supply a
second motion estimate without depending on VIO initialization. Its scale and
survey alignment will still require gate constraints, and image registration
coverage and withheld residuals must be reported before using its trajectory.

The reconstruction command uses PyCOLMAP 4.2.0 and preserves the exact source,
sampled image timestamps/hashes, database and all reconstructed components:

```bash
PYTHONPATH="$PWD" uv run --no-project --with pycolmap==4.2.0 \
  --python "$ANALYSIS_PYTHON" python scripts/validation/reconstruct_mcap_camera.py \
  --observations docs/validation_20260920/gate_observations/flight_20260920_004257.json \
  --output /absolute/path/to/new-reconstruction
```

Survey alignment selects the largest component by registered-image count,
then fits one rotation, translation and positive scale. Even gate-audit frames
provide map anchors and select among alternative alignments; odd frames are
withheld from map fitting. Both halves still contribute image features to
SfM, so this is a correlated map-consistency check, not independent trajectory
ground truth. The declared 10-degree anchor consistency, 15 px inlier threshold,
60 px assignment threshold and 5 px robust loss are saved in each report.
All eight refined alternatives remain visible. A known-transform integration
case recovers scale, translation and withheld reprojection using actual map
geometry and recorded camera distortion; it does not validate real-bag accuracy.

```bash
PYTHONPATH="$PWD" uv run --no-project --python "$ANALYSIS_PYTHON" \
  python scripts/validation/align_reconstruction_gate_map.py \
  --reconstruction /absolute/path/to/reconstruction/report.json \
  --images /absolute/path/to/reconstruction/images.json \
  --observations docs/validation_20260920/gate_observations/flight_20260920_004257.json \
  --map-hypotheses docs/validation_20260920/offline_gate_map/flight_20260920_004257.json \
  --output /absolute/path/to/new-map-alignment
```

The first completed metric reconstruction, sysID172311, registers 280/350
images in its largest component across 151.04 s. The surveyed gate scale is
0.47857 m per arbitrary SfM unit. Its 47 withheld opening observations have
5.67 px median and 37.83 px p90 corner RMS; 41 are below 15 px. The best two
distinct map placements score 12.894 and 12.920 px on fitting frames. Their
near equality leaves absolute gate identity unresolved. Camera height spans
−0.027 to 3.935 m; the unsmoothed adjacent-frame speed peaks at 2.118 m/s.
Registration gaps remain visible, rather than being filled with fabricated poses.
The [trajectory and alternatives](validation_20260920/offline_reconstruction/sysid_172311/trajectory.svg)
and [fixed withheld overlays](validation_20260920/offline_reconstruction/sysid_172311/withheld_overlays.jpg)
were visually inspected. Full reconstruction, map alternatives, timestamps and
hashes are preserved alongside them.

`check_reconstruction_gyro.py` independently integrates recorded body rates
and compares camera-relative rotations. It fits extrinsic rotation, a constant
gyro bias and timestamp offset on even five-second blocks, withholding odd
blocks. On sysID172311, the fitted offset is −17.354 ms; extrinsic rotation
moves 2.51 degrees from the historical near-level mount prior. Withheld
rotational disagreement falls from 0.307 to 0.231 degrees RMS over 130
intervals, whose observed increments include substantial motion. These are
stream-consistency estimates, not a replacement calibration or independent
position accuracy. `--frozen-fit` evaluates another complete bag without
refitting any parameter. The newer 22-degree remount is not substituted for
the historical mount on this bag.

`check_reconstruction_accel.py` integrates recorded specific force with
triangular weights, predicting changes in interval-average velocity. This
cancels constant velocity without differentiating or smoothing position twice.
It includes the historical camera/IMU lever arm, reconstructed orientation,
fitted gyro timing and surveyed vertical gravity. It retains contiguous triples
with adjacent camera intervals of 0.45–0.75 s. On 98 withheld windows, the
gate-scale result has 0.118 m/s vector RMS residual after fitting a constant
accelerometer bias on separate blocks, against 0.515 m/s RMS visual velocity
change. A free scale fit favors a ratio of 0.9484 relative to the gate scale
and only slightly reduces withheld residual to 0.117 m/s. This roughly 5%
scale disagreement and the possible confounding between bias and map tilt
remain explicit; no plant calibration is changed from these estimates.

Independent synthetic integration tests verify camera-frame/time-offset/bias
recovery and metric-scale/bias recovery with a rotating lever arm. Each passes
in 0.28 s; these verify the calculation, while the real-bag reports supply the
empirical checks. Scoped Ruff and ty pass. Reproduce the checks with:

```bash
uv run --no-project --python "$ANALYSIS_PYTHON" \
  python scripts/validation/check_reconstruction_gyro.py \
  --reconstruction /absolute/path/to/reconstruction/report.json \
  --images /absolute/path/to/reconstruction/images.json \
  --audit /absolute/path/to/bag-audit.json \
  --calibration /absolute/path/to/historical-camchain.yaml \
  --output /absolute/path/to/new-gyro-check
uv run --no-project --python "$ANALYSIS_PYTHON" \
  python scripts/validation/check_reconstruction_accel.py \
  --alignment /absolute/path/to/map-alignment/report.json \
  --gyro-check /absolute/path/to/gyro-check/report.json \
  --audit /absolute/path/to/bag-audit.json \
  --calibration /absolute/path/to/historical-camchain.yaml \
  --output /absolute/path/to/new-accel-check
```

The remaining localization work needs continuous calibrated image/IMU
segments, temporal gate tracks, multiple pose hypotheses and surveyed-map
association. Association must not use true simulated pose as if it were
available in the bags. A useful evaluation must separately measure corner
error on independently annotated frames, false gate association, consistency
across repeated gate views and error against an independent position reference.
Without that reference, temporal consistency can reject failures but cannot
certify absolute accuracy. Detector appearance adaptation, estimator noise and
dropout models remain separate from measured recorder timing.
