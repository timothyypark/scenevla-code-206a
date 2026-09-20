# AIGP branch baseline — 2026-09-20

> **2026-09-20 14:39 UTC direction supersedes earlier recommendations:** use
> Richik's Costa Mesa split-S two-lap track and Ben's physical gate asset.
> Train the learning policy with its commands passing through actual Betaflight.
> Earlier handoff-map and surrogate-controller results below are historical
> diagnostic evidence, not the current target or a zero-shot transfer claim.


`aigp` starts at `origin/richik-dev`, commit
`e8053899a867e151ec2e3a79a009b85594bfa911` (2026-09-19), the newest remote
branch tip fetched on 2026-09-20. It includes that commit's complete ancestry,
Q3 PPO work, Costa Mesa pilot, live perception, and Q2 policies.
The independent `rohan/dev`, `timothy/full-data-collection`, and
`timothy/modular-controller-collection` histories have not been merged.

## Map and entry point

**Superseded map recommendation (09:25 UTC):** the primary physical-course
handoff specifies the stacked openings as alternatives at one station. The
split-S route below reproduces the upstream pilot but contradicts that source.
Use the [ongoing validation log](overnight_validation_20260920.md) for the
corrected course and its validation status. The historical description below
is retained to make existing checkpoints reproducible.

Use [the Costa Mesa pilot](pilot_costa_mesa.md) and its existing launcher:

```bash
scripts/run_pilot_costa_mesa.sh exact
scripts/run_pilot_costa_mesa.sh live
scripts/run_pilot_costa_mesa.sh visdr
```

The launcher explicitly selects
[`aigp_costa_mesa_2lap_splits.yaml`](../maps/aigp_costa_mesa_2lap_splits.yaml).
This is the latest upstream pilot's race route: two laps, 11 physical passes
and one virtual timing line per lap; the upper stacked opening is crossed
southbound and the lower opening northbound. Opening centres are 1.35 m above
the gate base, or 4.05 m for the upper opening. The aperture is 1.5 m square.
G6's eastbound direction remains an on-site confirmation item in the pilot notes.

The single-lap
[`aigp_costa_mesa.yaml`](../maps/aigp_costa_mesa.yaml) is the survey
source, with provenance in
[`aigp_costa_mesa_SOURCE.json`](../maps/aigp_costa_mesa_SOURCE.json).
It matches the current flightstack track, but retains the older same-direction
double-gate route. Do not substitute it for the split-S race route solely because
the positions match. No flightstack files were changed by this branch setup.

For direct Q3 task invocation, set `Q3_TRACK_YAML` explicitly before importing
the environments: their historical default is `aigp_physical_2lap.yaml`.
For rail-based training, also set `Q3_RAIL_JSON` to a rail whose `meta.track`
matches the selected track. The supplied `splits_rail_*` files use the
`_splits_crumb` track and include virtual training waypoints; their target
indices cannot be used with the plain 24-pass race route.

## Current hardware system identification

**Updated authority:** use [Alex’s measured Archer B2 profile](../hardware/README.md).
The unloaded experiment below remains provenance, not the nominal simulator plant.
Loaded motor lag is 6/11 ms; physical geometry and inertia, yaw reaction, drag and
delivered roll/pitch authority come from `hardware/archer_b2.yaml`.

The byte-for-byte
[`sysid_20260920_030910.json`](../hardware/calibrations/aigp_drone691460/sysid_20260920_030910.json)
snapshot comes from the physical drone's flightstack. Its revision and hash
are recorded in [`SOURCE.json`](../hardware/calibrations/aigp_drone691460/SOURCE.json).

| Quantity | Evidence and scope |
| --- | --- |
| Motor response up / down | 0.132258 / 0.135984 s, props off, commands 1040–1100 us |
| Rotor speed at test cap | 38.910869 rad/s at normalized command 0.10; conversion assumes 14 motor poles |
| Full-range speed | 389.108690 rad/s is an unvalidated linear extrapolation; 5145 rad/s is an existing assumption |
| Thrust, reaction torque, inertia | Not measured by this experiment |

These data are retained as evidence, without silently replacing the simulator
plant. The inherited `Comp` tasks use a Q2 **competition-simulator** calibration;
the older [measured-plant campaign](measured_plant_retraining.md) is a separate
identification dataset. Neither establishes this physical airframe's dynamics.

`RateControlActionCfg.dr_tau_up/down` are interpolation factors referenced to a
2 ms physics step, **not seconds**. A first-order time constant converts as
`alpha_2ms = 1 - exp(-0.002 / tau_seconds)`; the action implementation rescales
this factor to the actual physics timestep. Furthermore, CTBR applies its lag
to rotor **thrust**, whereas this hardware experiment measures rotor **speed**.
The conversion alone does not validate substituting the unloaded motor fit.

## Domain-randomization approach

Keep plant uncertainty, estimator error, and scene appearance separate so each
can be evaluated against a fixed reference course and plant.

- The existing pilot's `exact`, `live`, and `visdr` modes successively exercise
  clean state, live gate fixes with VIO drift and sensor noise, then visual DR.
  `exact` describes state estimation; it is not a promise that all plant DR is off.
- CTBR plant parameters are sampled per episode by `randomize_ctbr_dynamics`.
  Transport delay and rate-loop gain are separate parameters; do not use one
  to absorb both effects or reinterpret the lag factors as seconds.
- The inherited Q3 `Robust` configurations broaden mass, inertia, thrust,
  drag, latency, wind, and correlated gate-observation error. Those widths are
  training assumptions, not confidence intervals from the hardware sys-ID.
- Keep survey geometry as the evaluation reference. Gate-pose training jitter
  changes the simulated course; correlated gate-observation error models VIO
  uncertainty. Virtual timing lines and training waypoints are not physical gates.

The pilot launcher retains its validated simulation camera at 75° HFOV and
0° tilt. The current flightstack's 2026-09-20 Kalibr chain reports 22.3° uptilt;
hardware camera parity and loaded plant validation remain transfer work.

## Validation scope

Branch ancestry, snapshot hash, survey-map equality, split-S directions, virtual
finish planes, and rail-to-track gate sequences are checked offline. No new
training run or Isaac simulation result is claimed by this baseline commit.
