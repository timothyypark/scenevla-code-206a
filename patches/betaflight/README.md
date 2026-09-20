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
make -C /tmp/aigp-bf-443 TARGET=SITL ARM_SDK_DIR=/usr -j 4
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
behavior is tested with physics continuing. Faster-than-real-time closed-loop
fidelity is not qualified by this patch.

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
  scripts/validation/check_sitl_clock.py \
  --original /path/to/unpatched-or-tcp-only-betaflight \
  --patched /tmp/aigp-bf-443 --output logs/fresh-clock-check
```

The actual patched firmware passed all 33 flightstack configuration/protocol
and RC-loss checks. Sustained flight qualification and limitations are recorded
in [the campaign log](../../docs/overnight_validation_20260920.md).
