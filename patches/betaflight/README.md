# Betaflight 4.4.3 SITL patch

`sitl-clock-coherence.patch` applies to upstream commit
`738127e7e11da587f63b9531ec732a37bdb436b0`. It is a complete patch against that
commit: do not also apply the flightstack's TCP or port-offset patches.
The upstream changes remain under Betaflight's GPL license.

The patch includes the flightstack's TCP handling and loopback port-offset
support, plus clock and thread-ownership corrections from this campaign.
`BF_SITL_PORT_OFFSET=400` selects MSP 6161/6162 and simulator UDP 9403/9402,
allowing this campaign to run separately from the default-port SITL.

```bash
git worktree add --detach /tmp/aigp-bf-443 738127e7e11da587f63b9531ec732a37bdb436b0
git -C /tmp/aigp-bf-443 apply /absolute/path/to/sitl-clock-coherence.patch
make -C /tmp/aigp-bf-443 TARGET=SITL ARM_SDK_DIR=/usr -j4 obj/betaflight_4.4.3_SITL.hex
```

Both time units now derive from one mutex-protected clock. Simulator packet
timestamps advance that clock; between packets it extrapolates at real time
for at most one incoming physics interval. A queued burst no longer turns the
inverse packet-arrival spacing into a hundreds-fold clock acceleration.
Before the first simulator packet, ordinary wall-clock progression supports
configuration and boot. A connection reset preserves monotonic clock time.

If physics packets stop, simulated time stops after the prediction interval.
The simulator owner must therefore enforce a **wall-clock transport watchdog**;
`run_sitl_stability.py` expires motor outputs after 50 ms. Firmware RC-loss
behavior is tested with physics continuing. Asynchronous closed-loop fidelity is limited by measured scheduler jitter.
Use the explicit lockstep experiment below for a resolved gyro/PID time grid.

Motor publication now uses an atomic notification from the UDP receiver.
The prior code unlocked a mutex from a non-owning thread, which has undefined
behavior for the default mutex type ([POSIX reference](https://man7.org/linux/man-pages/man3/pthread_mutex_lock.3p.html)).
The TCP worker owns transmission after stream creation: the control thread
queues UART bytes without acquiring the lock held across `dyad_update()` and
its socket wait. Previously each MSP reply byte could wait on that lock.
These are source-level concurrency corrections; a causal attribution of every
observed output gap to either defect has not been established.

The compiled C integration check reproduces the original 11,000 us versus
2 ms disagreement, verifies the corrected units, tests queued packet arrivals,
and checks the bounded clock during a physics pause:

```bash
uv run --no-project --python /path/to/analysis/python python \
  drone_racer/interfaces/check_sitl_clock.py \
  --original /path/to/unpatched-or-tcp-only-betaflight \
  --patched /tmp/aigp-bf-443 --output logs/fresh-clock-check
```

The actual patched firmware passed all 33 flightstack configuration/protocol
and RC-loss checks. Sustained flight qualification and limitations are recorded
in [the campaign log](../../docs/overnight_validation_20260920.md).

## Packet lockstep and internal telemetry

`SITL_LOCKSTEP=1` queues each FDM sample for the firmware's main thread. That
thread owns fake-sensor updates and advances simulated time exactly to the
sample timestamp. It executes the gyro/PID scheduler pass and the ordinary
background-task pass before acknowledging the sample. Between samples the
clock is frozen. No PID gains, filtering equations, or physical-target scheduler
behavior are changed. Boot uses wall time until the first FDM sample.
On that transition, the gyro schedule is aligned to the first sample. Retaining
the arbitrary wall-clock boot phase can leave too little remaining time in
every fixed packet interval for background tasks, reproducing persistent
RXLOSS/ANGLE/BOOTGRACE or MSP starvation. The simulator-only alignment retains
the normal task priorities and scheduling equations. An initial cold-boot sweep
improved from 17/20 ready-and-arm/disarm passes to 20/20; a larger sweep and the
fresh-build regression checks are recorded in the campaign log.

The loopback acknowledgement port is **9005 + BF_SITL_PORT_OFFSET**. Each
24-byte native-endian response contains a float64 FDM timestamp followed by
four float32 motor outputs in the existing SITL wire order **FR, RL, FL, RR**.
Motor outputs are held on gyro ticks between the 4 kHz PID updates. The owner
must send one sample at a time, require the matching timestamp, and enforce
its wall-clock timeout. This protocol is local Linux/x86 diagnostics, not an
aircraft transport or cross-platform wire standard.

The harness flag `--lockstep --physics-dt .000125` resolves the recorded 8 kHz
gyro. Its unchanged 50 ms limits cover missing acknowledgements, round-trip
time, old motor packets, and stalled physics exchange. Pausing physics freezes
firmware time; the external watchdog must handle that pause. RC-loss firmware
behavior is separately exercised with physics continuing.

`SITL_RATE_TELEMETRY=1` publishes 14 native float64 values on loopback port
**9004 + offset** at each PID motor update: simulation timestamp, internal
setpoint XYZ in deg/s, filtered gyro XYZ in deg/s, PID sum XYZ, then four motor
outputs in **Betaflight hardware order RR, FR, RL, FL**. The harness flag
`--rate-telemetry` archives these values. This read-only diagnostic identifies
the same setpoint/gyro boundary as the hardware blackbox fit.

The fresh pinned build passed the 33 existing configuration/protocol checks,
a real lockstep RC-loss test (disarm after 5.011 simulated seconds), and an
intentional 71 ms physics-pause watchdog failure. Its successful 120 s chirp
contains uniformly spaced 250 us PID telemetry. The internal yaw discrepancy
persists despite that timing correction; see the campaign log for full outcomes
and the continuing endurance experiment.
