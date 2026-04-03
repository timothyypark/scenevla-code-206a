# Drone asset bundles

| Directory | Entry USD | URDF | Notes |
|-----------|-----------|------|--------|
| `five_in/` | `5_in_drone.usd` | `urdf/5_in_drone.urdf` | 5-inch reference; scale `(1,1,1)`. |
| `seven_in/` | `7_in_drone.usd` | `urdf/7_in_drone.urdf` | Same USD layers as `five_in` (root file renamed); sim uses uniform scale — see `assets/seven_in_drone.py` (`SEVEN_IN_UNIFORM_SCALE`). |

Shared: `configuration/*.usd`, `meshes/*.dae`. Import configs from `assets.five_in_drone` / `assets.seven_in_drone`.

Parameter YAML (documentation / cross-reference): `../drone_params/five_in_drone.yaml`, `../drone_params/seven_in_drone.yaml`.
