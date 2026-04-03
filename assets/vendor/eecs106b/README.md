# Vendored assets from EECS106B (omni_drones)

These files were copied from **`EECS106B/omni_drones/robots/assets/`** (Tsinghua omni_drones, MIT License) so this repo can use them without depending on a sibling checkout.

## Contents

| Path | Description |
|------|-------------|
| `cf2x_isaac/` | Crazyflie **cf2x_isaac.usd** plus **Props/** mesh payloads (offline alternative to Isaac Nucleus `cf2x.usd`). |
| `gate/` | Gate **gate.usd**, **gate_a2rl.usd**, **gate.glb**, **textures/** (same layout as omni_drones `assets/gate/`). |
| `gates_usd/` | Extra Omniverse gate variants: **gate_omni_classic.usd** (from `usd/gate.usd`), **gate_fixed.usd**, **gate_sliding.usd**. |

## Using gates in track YAML

Set `gate_usd_path` in your track config to a path relative to the repo root, for example:

- `assets/vendor/eecs106b/gate/gate.usd`
- `assets/vendor/eecs106b/gate/gate_a2rl.usd`
- `assets/vendor/eecs106b/gates_usd/gate_sliding.usd`

## Crazyflie USD

`assets/cf2x.py` prefers **`cf2x_isaac/cf2x_isaac.usd`** here when present, otherwise **`ISAAC_NUCLEUS_DIR/Robots/Crazyflie/cf2x.usd`**.

**Note:** The CF2X articulation does **not** match the `Robot/body` + tiled-camera layout used by **A2RL Isaac Lab** envs (`drones/seven_in/7_in_drone.usd`). Use CF2X only for separate experiments or custom envs.

## License (MIT)

Copyright (c) 2023 Botian Xu, Tsinghua University. Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
