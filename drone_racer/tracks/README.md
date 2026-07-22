# Drone-racer tracks

Each `*.yaml` in this folder is one race track: the gate positions, yaws, and
gate geometry. Three pieces turn a YAML into a runnable task:

1. the `*.yaml` track file (here),
2. an `envs/*.py` config that binds the track with `build_scene_cfg("<file>.yaml")`,
3. a `gym.register` entry in `drone_racer/envs/__init__.py` that gives it a
   task id you pass with `--task`.

## Importing a race track

The AI Grand Prix simulator broadcasts each gate's pose over MAVLink while a race runs. Three tools in `drone_racer/tools/` turn that broadcast into a track you can train on:

| Script | What it does |
| --- | --- |
| `export_track_config.py` | Connects to the live sim, captures the gate poses, writes a `*.source.yaml`. |
| `convert_track.py` | Rewrites that source file into a repo-schema track YAML. |
| `make_grand_prix_gate.py` | Builds the gate 3D asset (`grand_prix_gate.usda`) at the real dimensions. |

### Before you start

- `pip install pymavlink` (only `export_track_config.py` needs it).
- The official AI Grand Prix simulator running, with you on its network so you
  can reach its UDP port `:14550`. The other two scripts need neither the sim
  nor pymavlink, so you can run them anywhere.

### 1. Capture the live track

```bash
python drone_racer/tools/export_track_config.py > drone_racer/tracks/qualifierN.source.yaml
```

Run this while a qualifier session is live. It waits for the sim heartbeat,
reads the track broadcast, and writes the raw gate poses. Add `--send-reset` if
the race is already running and nothing arrives. The output is a `*.source.yaml`
in the simulator's own format. Keep it for provenance; you do not train on it
directly.

### 2. Convert to a repo track

```bash
python drone_racer/tools/convert_track.py drone_racer/tracks/qualifierN.source.yaml \
    -o drone_racer/tracks/qualifierN_Ngate.yaml --name "Qualifier N"
```

This rewrites the source into the schema the trainer reads. The defaults match
the repo convention, so most rounds need no flags. You might use:

- `--z-lift N` pins the vertical shift instead of the auto value. Q1 used
  `--z-lift 27`.
- `--gate-half-height 1.25` if you target the smaller bundled `gate_a2rl.usd`
  instead of the spec gate.

### 3. Build the gate asset (optional)

```bash
python drone_racer/tools/make_grand_prix_gate.py --out drone_racer/assets/gate/grand_prix_gate.usda
```

You only need this if the gate dimensions changed. It writes a 2.72 m gate with
a 1.5 m opening and per-bar collision, matching the official spec. Pass
`--outer-width`, `--outer-height`, `--opening-width`, or `--opening-height` for
other sizes.

### 4. Register the track

Copy `qualifier1_6gate.py` to a new file, point its
`build_scene_cfg(...)` at your new YAML, then add two `gym.register` blocks in
`drone_racer/envs/__init__.py` (one for training, one `-Play-`). After that,
`--task Isaac-Drone-Racer-...` selects your track.

## How the conversion works

`convert_track.py` applies three transforms and stamps them into the generated
file's header:

1. `track_config:` becomes `gates:`. The gate position stays at the frame
   bottom-middle. The env computes the opening centre from the gate's centre of
   mass, so the converter adds no `height/2` lift.
2. A uniform z lift raises the whole track so the lowest gate clears the ground
   plane (the real course drops ~26 m below z=0). Every gate shifts by the same
   amount, so the relative layout the policy sees does not change.
3. Yaw. The source yaws are in world ENU. The loader re-adds `gate_yaw_offset`
   (+pi/2), so the converter pre-subtracts pi/2 to keep the final heading
   identical to the live sim.

Verified in sim: gates spawn at the live-sim x/y, all facing -90°, with the
26 m descent preserved.

## Qualifier 1 files

| File | Role |
| --- | --- |
| `qualifier1_track.source.yaml` | The unmodified export from the live sim. Deployment schema (`track_config:`, NED-derived). Kept for provenance; not a live track. |
| `qualifier1_6gate.yaml` | The derived repo track trained on (`Isaac-Drone-Racer-Q1-v6`). |
