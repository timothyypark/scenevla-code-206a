# Drone-racer tracks

Each `*.yaml` here is a track layout consumed by
`track_generator.load_track_from_yaml` (gate positions/yaws + geometry). An
`env_cfgs/*.py` config binds one track via `build_scene_cfg("<file>.yaml")`,
and `__init__.py` registers it as a gym task id.

## AI Grand Prix Qualifier 1 (provenance)

| File | Role |
| --- | --- |
| `qualifier1_track.source.yaml` | **Source** — the unmodified export straight from the live A2RL simulator. Deployment schema (`track_config:`, NED-derived). Not a live track; kept for provenance/audit. |
| `qualifier1_6gate.yaml` | **Derived** — the repo-schema track actually trained on (`Isaac-Drone-Racer-Q1-v6`). |

### Source → derived conversion

The source uses the deployment schema; the derived file applies three
transforms (all documented in its header):

1. `track_config:` → `gates:`, and gate position is the frame **bottom-middle**
   (the env computes the opening centre from the gate mesh's centre-of-mass,
   so no `height/2` lift is added).
2. A uniform **+27 m z lift** — the real course descends ~26 m below z=0, which
   would put gates under the Isaac ground plane. Relative geometry is unchanged.
3. Yaw: source yaws are world-ENU; the repo adds `gate_yaw_offset (+pi/2)`, so
   each stored yaw is pre-subtracted by pi/2 to keep the final heading identical.

Verified in-sim: gates spawn at the live-sim x/y, all facing -90°, with the
26 m descent preserved.

### Regenerating for a future qualifier round

`scripts/export_track_config.py` listens to the live simulator over MAVLink and
prints a fresh `*.source.yaml`. Run it inside the sim container network:

```bash
python scripts/export_track_config.py > tasks/drone_racer/tracks/qualifierN_track.source.yaml
```

Then apply the three transforms above to produce the repo-schema track, add an
`env_cfgs/*.py` (copy `qualifier1_6gate.py`), and register it in `__init__.py`.
