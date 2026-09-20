# Recorded-flight controller profile

This is a separate historical profile reconstructed from the four complete
blackbox flights. Their control settings agree. It does not assert that the
current aircraft still uses this profile. No aircraft was queried or changed.

`airframe_recorded.bf.txt` starts with the current exported configuration and
overrides settings supported by the blackbox headers. `derivation.json` records
source hashes, differences, and unresolved fields. Unsupported fields remain
explicit; absence from the comparison is not evidence of equality.

The largest differences from the baseline SITL export are the fixed 15 Hz
setpoint/feedforward and 10 Hz throttle RC smoothing, D-term filtering, TPA,
anti-gravity, and PID loop period. The blackbox header `acc_lpf_hz:1000` is in
hundredths of Hz: upstream `blackbox.c` writes the setting multiplied by 100.
The actual accelerometer low-pass cutoff is **10 Hz**, with a PT2 response.

`sitl_overlay.bf.txt` is strictly for simulation. The virtual analog output
uses ONESHOT42 so upstream configuration validation permits the recorded
4 kHz PID loop (`looptime=125 us`, denominator 2). Standard PWM forced the
denominator to 16. SITL's `motorPwmDevInit` ignores the analog protocol and
transports the same unscaled 1000–2000 motor values over UDP. This does not
emulate DSHOT, bidirectional RPM telemetry, dynamic idle, or hardware notches.
The recorded custom firmware revision is `8034950b5`; its RPM logging changes
are not present in the pinned official 4.4.3 source.

The actual patched firmware passed [33 configuration and protocol checks](../../../docs/validation_20260920/sitl_recorded_firmware_checks.json),
including 127 settings read back after reboot, motor routing, arming/disarming,
and RC-loss behavior. This establishes configuration behavior, not equivalence
of the closed-loop dynamics. The 2 ms physics step escaped the flight envelope
under a chirp despite passing a short hover test. Finer-step qualification is
tracked in the [campaign log](../../../docs/overnight_validation_20260920.md).

Reconstruct and validate with the analysis interpreter and the separately
frozen `bf_sitl` dependency:

```bash
uv run --no-project --python /path/to/analysis/python python \
  drone_racer/interfaces/build_recorded_profile.py \
  --baseline /path/to/original/airframe.bf.txt \
  --dump /path/to/baseline-sitl-dump.txt \
  --recording /path/to/clean_lap.bbl --output logs/recorded-profile

uv run --no-project --python /path/to/analysis/python python \
  drone_racer/interfaces/audit_sitl_configuration.py \
  --flightstack-sitl /path/to/frozen/sitl \
  --source /path/to/patched/betaflight \
  --eeprom /path/to/recorded-profile/eeprom.bin \
  --blackbox /path/to/blackbox --port-offset 400 \
  --full-validation --output logs/recorded-profile-check
```

The full validator stops FDM after confirming disarm. Packet time then pauses;
start a new private process for a later standalone CLI audit. The audit script
does this on each invocation and refuses to use an occupied MSP port.
