# AIGP Physical Qualifier — track + gate for Isaac

Drop-in for `isaac_drone_racer`. Two directories, mirroring the repo layout:

    assets/gate/gate_aigp.usda            the gate
    assets/gate/textures/aigp_gate_atlas.png
    tracks/aigp_physical_qualifier.yaml   the course

## Install

Copy `assets/` and `tracks/` over the repo's, then load the track as usual.
The YAML already points at the asset:

    gate_usd_path: assets/gate/gate_aigp.usda

**Keep `textures/` beside the .usda.** The USD's only external reference is the
relative path `@textures/aigp_gate_atlas.png@`; there are no absolute paths, so
it is machine-independent — but copying the .usda alone renders the gate flat
orange with no livery, which looks like a texture bug rather than a missing file.

## It imports at the correct size

The loader spawns with `scale=(1.0, 1.0, 1.0)` and does not rescale. The USD
declares `metersPerUnit = 1` with the gate at 2.700 units, and Isaac's stage is
metres, so it lands at exactly 2.700 m. Nothing to configure.

## Gate geometry — VADR-TS-004 section 3.5

    outer   2.700 x 2.700 m        opening  1.500 x 1.500 m
    depth   0.260 m                band     0.600 m

**Not 2720 mm.** That figure came from the superseded VADR-TS-002 and gives a
610 mm band, which contradicts the dimensioned figure in 3.5. (2700-1500)/2 =
600 exactly.

This is a DIFFERENT gate from the A2RL one (3.0 m outer). The mismatch is
intentional — different competition.

## What is in the USD

16 vertices, 16 quads, watertight: 4 front + 4 back + 4 outer rim + 4 aperture
rim, so every face exists. Front and back both read the right way round. Four
`Cube` colliders carry `PhysicsCollisionAPI`; the visual mesh has none, which is
what keeps the aperture flyable.

Two things not to "tidy":
* `primvars:st` must stay **faceVarying**. Several renderers drop
  vertex-interpolated UVs entirely, and a dropped primvar samples one texel —
  the whole gate renders flat orange.
* Do not add a collider to the visual mesh, or the opening becomes solid.

## The course

11 gates plus a timing line, from the organisers' aerial. Positions are metres,
origin at gate 11, `pos` is the frame's **bottom-middle** (opening centre sits at
`pos_z + 1.350`), `yaw` is the fly-through heading.

    scale     0.083976 m/px  +/- 0.051%   (from the plot's own 5 m grid)
    accuracy  ~2 cm worst case at the far gate
    lap       7 -> 5 -> 2 -> 1 -> 3 -> 4 -> 6 -> 8 -> 10 -> 11 -> 9   103.77 m

**Element 7 is the TIMING LINE, not a gate** (spec 3.2 times a run from the
first timing-line cross). Its entry has `kind: start_line`. Spawning a gate for
every entry under `gates:` puts a solid 2.7 m frame across the start — check
`kind` before spawning.

**Element 11 is the double gate.** `11` is the lower frame and `11b` the upper,
stacked at z = 2.700. They are one station: a drone passes through one opening
or the other, never both.

The `obstacles:` block is 8 circular objects measured off the aerial. Spec 3.4
lists only gates, so they are venue furniture — kept as measurements, do not
spawn them as track elements.

## Known limits

* `label_unverified` (G0..G9) came from a third party's re-processing of the
  aerial, NOT the organisers. Advisory only; do not read them as race order.
* Element 11 being the double gate rests on a visual identification from the
  organisers' 3D render. The spec confirms a double gate exists, not which one.
* One measured on-site distance would let the scale be checked against
  something external. Nothing here has been validated against the real venue.

`preview_front_back.png` — both gate faces. `track_in_isaac.png` — the course
rendered in Isaac from this exact YAML and asset.
