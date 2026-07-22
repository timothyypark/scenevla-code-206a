# Warp wind / aerodynamic disturbance model

`tasks/drone_racer/mdp/warp_dynamics.py` replaces the uniform-random
`wind_push` body wrench (audit §4.1: dead code, and physically structureless
when enabled) with a spatially- and temporally-coherent gust field, evaluated
per step at each drone's world position by a NVIDIA Warp JIT kernel.

## What it models

Per env: a horizontal **mean wind** plus 3 transverse sinusoidal **gust
octaves** (random propagation direction, oscillation direction orthogonal to it
— divergence-free, curl-noise-lite; each octave halves amplitude and doubles
spatial/temporal frequency). The wind at the drone position becomes a force via
flat-plate drag `F = 0.5*rho*Cd*A*|v_rel|*v_rel` with `v_rel = wind −
body_vel` and `A = (2*arm_xy)²` from the `DroneSpec` (`drag_area`), applied as
the persistent world-frame external wrench on the body link. Unlike
`wind_push`, force scales with airspeed, opposes fast flight, and is coherent
across a gate approach instead of i.i.d. per push.

## Wiring

Callers own the env cfgs; from an env cfg `__post_init__`:

```python
from tasks.drone_racer.mdp.warp_dynamics import wire_warp_wind

wire_warp_wind(cfg, interval_range_s=(0.05, 0.1), mean_speed=(0.0, 4.0),
               gust_amp=(0.5, 2.5), spec_name="seven_in")  # A2RL 7"; use the
               # AIGP/Neros spec once it lands in DRONE_SPECS
```

This swaps `cfg.events.wind_push` for an interval `EventTerm` running
`apply_warp_wind`: it lazily builds one `WindField`, resamples field params
for any env that reset since the last call, and refreshes the wrench (held by
PhysX between calls, so the 0.05–0.1 s interval gives a piecewise-fresh gust;
`interval_range_s=(step_dt, step_dt)` approximates per-step).

## Parameters (per-env, resampled each episode)

| param | meaning | suggested DR range |
|---|---|---|
| `mean_speed` (m/s) | steady horizontal wind magnitude | (0, 4) train, up to (0, 8) late curriculum |
| `gust_amp` (m/s) | base-octave gust velocity amplitude | (0.5, 2.5) |
| `wavelength` (m) | base spatial gust scale | (2, 12) — gate-spacing scale |
| `frequency` (Hz) | base temporal gust scale | (0.1, 1.5) |
| `rho`, `cd` | air density, flat-plate drag coefficient | fixed 1.204 / 0.9 |
| `seed` | field determinism for eval | fixed per run |

## Coexistence with Layer-A CTBR DR

Layer A (`randomize_ctbr_dynamics`) perturbs the *plant*: drag/thrust/inertia
scales, rotor lag, rate-loop gains, latency — how the drone responds to its
own commands. This model is the missing half of Layer B: an *external*,
state-dependent disturbance the policy must reject through the same randomized
plant. Keep both on in training; disable this term (like the other Layer-B
terms) in play/eval-noDR variants, or pin `seed` for reproducible windy evals.
