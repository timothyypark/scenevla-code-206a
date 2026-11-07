# Pilot compatibility implementation verification — 2026-11-07

**Verdict: NO-GO for expert trajectory collection: sustained performance remains
below the agreed threshold, and physical transmitter, display-latency and human
acceptance checks remain outstanding.** The compatibility implementation
and automated checks are available for pilot evaluation. No physical aircraft was
operated. The pilot confirmed that no existing calibration is currently available;
the reference-style guided setup is therefore the supported starting workflow.

## Revisions and protected resources

- Implementation branch: `feature/vla-open-drone-pilot-compatibility`.
- Base: `feature/splat_sim_setup`, `080cbaae297b97627c8367e1ea90ed171b36c53b`.
- Reference: [benjfinc/open-drone-practice-sim at 270ddd4d](https://github.com/benjfinc/open-drone-practice-sim/tree/270ddd4d636ed6405b1add01f5f041015d7f89d0).
- Private flightstack pin: `ecbb2fbafef81b77d2a97181a1086f71267ffbb9`.
- Existing Betaflight 4.4.3 binary, simulator patches and packaged EEPROM retained.
- Alex's `hardware/archer_b2.yaml`, rectangular inertia, loaded motor lag and
  delivered authority factors are unchanged. This work makes no physical-transfer
  claim and does not replace firmware with the reference's Python controller.
- Isaac Sim 5.1 / Isaac Lab source 2.3.1 / Python 3.11 retained. The package metadata
  reports Isaac Lab extension version 0.48.0; that is not an incompatible runtime.

The implementation independently follows the reference YAML schema, axis
normalization, Mode 2 directions, switch thresholds, rate parameters and calibration
prompts. Its GPL PID/mixer/dynamics/renderer were not copied. The HID environment
contains pinned pygame-ce and PyYAML, isolated from Isaac and ROS.

## Automated evidence

Local raw evidence is under `outputs/vla_validation/pilot_compatibility/`; generated
images, firmware working directories and machine-specific traces remain outside Git.
The compact benchmark report beside this document is retained for review.

| Check | Result | Evidence / scope |
| --- | --- | --- |
| SDL virtual transmitter + UDP integration | 9 passed | Real SDL axes/buttons, hotplug, generated YAML import, inverted pitch, preset positions, ownership, latest sample, persistent stop/reset, expiry and malformed packets |
| Flightstack regressions + new firmware integration | 15 passed; 3 USD cases initially skipped | `final_cpu/`; actual firmware profile readback, RC routing, independent watchdog, SIGINT/SIGTERM shutdown, numeric plant/controller regressions |
| The three USD cases with Isaac library paths | 3 passed | `asset_tests.xml`; original dual-camera hardware mount/calibration at 0°, 10°, 25° |
| Asset relocation and checksums | 1 passed | `relocation_test.xml`; all 14 files (over 1 GB), relocated USD dependencies and composite provenance |
| Optional splat rebuild | Not run | Exporter/assets unchanged; distributed bundle checks and actual render/contact tests passed |
| Real GPU scene, repeated flight and pilot camera | 3 passed | `final_gpu/`, `gpu_tests.xml`; splat visual insertion, eight raycasts, contact drops, measured mass, collision/reset, input timeout, all three body-rate signs, RGB/state/pose consistency |
| Ruff format/check, ty, whitespace | Passed | Changed simulator scope checked against Isaac; HID scope checked against its isolated environment |
| Native desktop launch | Passed startup and clean shutdown | `desktop/`; this is not manual hotkey or pilot usability signoff |
| Physical transmitter / USB unplug | Not run | No physical SDL joystick was detected; virtual SDL is not a substitute |
| Pilot's old calibration file | Not available | User has no calibration yet; generated reference-format YAML is imported unchanged |
| Input-to-display latency / human flight | Not run | Requires a transmitter, external measurement and a human pilot |

That is **31 passing integration cases** across the separate environments. The
three initial USD skips were subsequently executed and passed; they are not counted
as passes in the first suite. Opt-in real SITL and GPU checks were enabled.

The real firmware test verifies all four example profiles and confirms the packaged
EEPROM hash is unchanged. Baseline readback was Betaflight rates, RC rates
`[55,55,57]`, super rates `[75,75,70]`, throttle mid/expo `54/68`, zero deadbands,
`midrc=1500`, `mincheck=1050`, and automatic RC smoothing factor 30. Reference
matching is explicit and RAM-only; it is not silently enabled for existing users.

| Example profile | Type | Encoded RC rate/center | Encoded super/max | Full roll target |
| --- | --- | --- | --- | --- |
| default | Actual | 7 / 7 / 7 | 67 / 67 / 67 | 670 deg/s |
| pro | Actual | 20 / 20 / 15 | 67 / 67 / 50 | 670 deg/s |
| max | Actual | 25 / 25 / 20 | 100 / 100 / 80 | 1000 deg/s |
| bf_classic | Betaflight | 100 / 100 / 100 | 70 / 70 / 70 | 666.667 deg/s |

The 27 signed static comparison points per profile differ by at most floating-point
roundoff for these representable examples. These are configuration-derived targets,
not measured firmware setpoints. Actual rate quantization is 10 deg/s, expo/mid use
1% units, and smoothing, throttle mincheck and the calibrated airframe remain
different from the reference. Live preset switching is intentionally locked and
warned; select the profile before flight. Raw sticks reach firmware without a
second rate/expo transformation.

## Performance and remaining limits

Hardware: AMD Ryzen 9 7945HX, NVIDIA RTX 4090 Laptop GPU with 16 GiB VRAM,
driver 580.159.04. One rigid body uses CPU PhysX; NuRec/RTX rendering uses the GPU.
The fixed physics step remains 2.5 ms, display target 25 Hz, and image recording
budget 15 Hz. Absolute deadlines replace accumulated per-step sleeps.

A measured 272 ms Python cyclic-GC pause interrupted RC delivery. Collection now
runs at disarmed boundaries and the original GC setting is restored on exit.
Reference counting still releases ordinary objects in flight. Warmup happens before
RC readiness. A render-skipping experiment reduced the FPV cadence to about 7 FPS
and was removed. No further speculative tuning is included.

The user's final allowance is modest slowdown on this machine and a slightly more
capable deployment device. The working timing minimum is therefore 0.90× real time,
with the original 1.0× target retained in the report. Commands must still remain
fresh. Repeated two-second automated flights do not qualify the required uninterrupted
human demonstration or the continuous-flight timing/memory gate.

Earlier automated measurements reached approximately 0.99×, but the final extended
run did not reproduce them. Do not select the earlier result as release evidence.
Reasonable local changes were exercised: CPU versus GPU physics, absolute pacing,
separate display/recording cadence, selective RGB readback, asynchronous encoding,
physics/Fabric warmup and collection outside flight. A render-skipping attempt
failed the FPV frame-rate requirement. Further performance tuning was stopped at
the user's request after the final benchmark. A slightly faster machine is not
assumed to resolve a roughly twofold throughput deficit.

Final evidence: [machine-readable benchmark](pilot_compatibility_benchmark.json),
from `handoff_benchmark/`. All 68 automated episodes passed recording inspection;
2,117 frames were written with zero encoder-queue drops. Powered intervals accumulated
135.42 wall seconds at **0.479× real time**. The complete session rendered at
20.20 FPS (active-flight HUD samples were typically around 24 FPS). The longest
flight was only about two wall seconds.

| Measurement | p50 | p95 | p99 | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Physics step | 1.22 ms | 2.30 ms | 3.50 ms | 8.54 ms |
| Render | 18.28 ms | 20.01 ms | 21.25 ms | 34.40 ms |
| Powered input age | 8.02 ms | 30.77 ms | 39.08 ms | 58.42 ms |
| Powered motor age | 1.08 ms | 2.69 ms | 3.87 ms | 11.39 ms |
| Physics schedule lag | 538.43 ms | 1008.17 ms | 1092.73 ms | 1331.32 ms |
| PNG encoding/write | 12.46 ms | 13.94 ms | 16.98 ms | 26.19 ms |

Peak simulator RSS was 5,665 MiB. The whole-session RC sender's maximum gap was
531 ms, including disarmed collection/closing; powered input age is reported
separately above. No cyclic collection occurred in powered intervals. These
figures do not establish uninterrupted-flight memory stability or display latency.

**P1 unresolved:** repeatable sustained physics/display performance on the intended
device. Automated correctness tests pass even when wall-time performance fails;
they are deliberately not presented as a readiness certificate. Long uninterrupted
memory behavior and physical-device/human acceptance are also unverified. Baseline
scene/collider limitations and omitted custom chase/fullscreen features are recorded
below rather than silently claimed as parity.

Outstanding acceptance items:

1. Connect the actual radio and run the guided calibration and live verification.
2. Confirm manual ARM/RESET, focus changes, unplug/reconnect behavior, HUD/hotkeys,
   and the selected rates with that radio.
3. Record an uninterrupted human flight, then a 3–5 minute session to check timing,
   memory and familiar handling. Inspect the generated episode.
4. Measure physical input-to-display latency externally (initial p95 target 150 ms)
   and obtain pilot signoff. No capture-time proxy is presented as display latency.

Custom chase-camera behavior and a duplicate fullscreen/menu system are not included;
the implementation uses Isaac's native FPV/external inspection viewport and window
management. Scene net alignment remains approximate (~0.21 m RMS / 0.55 m maximum),
and its collider overlay remains available. These limits are also in the
[pilot workflow](pilot_compatibility.md).

## Reproduction

The [pilot workflow](pilot_compatibility.md#verification-and-acceptance) contains the
HID, firmware and GPU commands. On this checkout the interpreter was
`../isaac_drone_racer_private/vendor/env_isaaclab5/bin/python`.

```bash
RUN_VLA_SITL=1 RUN_FLIGHTSTACK_SITL=1 UV_CACHE_DIR=/tmp/uv-cache \
  uv run --no-project --python ../isaac_drone_racer_private/vendor/env_isaaclab5/bin/python \
  python -m pytest tests/flightstack tests/vla/test_pilot_firmware.py -q

CUDA_VISIBLE_DEVICES=0 UV_CACHE_DIR=/tmp/uv-cache \
  uv run --no-project --python ../isaac_drone_racer_private/vendor/env_isaaclab5/bin/python \
  python -m drone_vla.benchmark --powered-seconds 65 --output outputs/vla_validation/NEW_RUN
```

USD-only checks need the existing Isaac `omni.usd.libs-*` directory on `PYTHONPATH`
and its `bin`, Kit's `kernel/bin` and `lib`, and the interpreter's base `lib` on
`LD_LIBRARY_PATH`; alternatively run them inside an initialized Isaac application.
Type checks use the separate HID interpreter for pygame modules and the Isaac
interpreter plus its generated extension search paths for simulator modules.
