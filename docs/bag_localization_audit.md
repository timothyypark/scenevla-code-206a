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

The next localization experiment needs continuous calibrated image/IMU
segments, temporal gate tracks, multiple pose hypotheses and surveyed-map
association. Association must not use true simulated pose as if it were
available in the bags. A useful evaluation must separately measure corner
error on independently annotated frames, false gate association, consistency
across repeated gate views and error against an independent position reference.
Without that reference, temporal consistency can reject failures but cannot
certify absolute accuracy. Detector appearance adaptation, estimator noise and
dropout models remain separate from measured recorder timing.
