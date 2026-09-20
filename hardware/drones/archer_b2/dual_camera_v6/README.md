# Neros Archer B2 — dual-camera visual and simulation asset, revision 6

This revision replaces the primitive-box visual with a Blender mesh model:
rounded manufactured edges, thin shaped carbon plates, woven carbon/webbing
textures, vented motor bells and copper coils, smooth twisted three-blade
propellers, fitted battery straps, camera lens assemblies, ports, wiring, and
rear antennas. No landing legs are included. Geometry is reconstructed from
the supplied photographs and CAD screenshot, not manufacturer production CAD.

Revision 6 has exactly two front cameras with asymmetric, tapered eight-sided
housings, recessed lens barrels and small face fasteners. Both visual optical
centers share their poses with their USD cameras. Propeller swept diameters
are 203.2 mm, with at least 15 mm clearance between neighboring swept disks.

The old generator incorrectly authored `Cube.size` as a float. USD defines it
as a double; the local renderer used the default cube size and displayed parts
twice as large as intended. This build uses evaluated meshes and schema-typed
OpenUSD authoring. Previous files are retained in `revisions/before_rebuild_v5`.

## Files

- `Neros_Archer_B2.usd`: binary USD with mesh geometry, materials, physics and frames.
- `Neros_Archer_B2.usda`: readable version of the same asset.
- `Neros_Archer_B2.usdz`: packaged USD with its image textures.
- `textures/`: required alongside the loose USD/USDA files.
- `Archer_B2_detail.blend`: editable source with a lit presentation studio.
- `preview_iso.png`, `preview.png`: renders of the actual model.
- `preview_usd_verified.png`: a render after importing the delivered USD back into Blender, when present.
- `sensor_rig.json`: derived camera/IMU transforms and calibration status.
- `validation_report.json`: automated artifact, transform and dynamics checks.

## Isaac integration and limits

The rigid body is `/World/ArcherB2`, with meters, kilograms, seconds and Z-up.
The body convention is FLU: X forward, Y left, Z up. The stage default prim is
`/World`; when referencing it under another prim, the vehicle child remains
`ArcherB2`. Import it into a host stage with gravity `(0,0,-9.80665)`.

The root carries `PhysicsRigidBodyAPI`, `PhysicsMassAPI` and twelve invisible
compound collision shapes. The propeller meshes are visual only. The asset
does not create a competing physics scene. This is a single rigid body with
four independently addressable visual propeller transforms, not a jointed
articulation.

USD loading, material dependencies, dimensions and transforms are tested here.
**No Isaac Sim runtime test was possible on this Mac.** Opening the USD alone
does not generate thrust or publish IMU data. Attach the host IMU sensor to
`/World/ArcherB2/Sensors/IMU`, and drive the rigid body with the actuator model.
The model is not claimed to be a hardware-validated digital twin.

Rotor ordering is FL, FR, RL, RR. The visual rotor paths are
`/World/ArcherB2/Visuals/Propeller_0` through `Propeller_3`. Positive visual spin
is CCW from above. The assumed diagonal spin pairing must be checked against
the actual Betaflight mixer; body yaw reaction opposes rotor spin.

## Dynamics

`archer_b2_hw.yaml` is unchanged, including its original comments and hash.
Mass is 1.625 kg; motor spacing is 282.6 mm laterally by 219.1 mm longitudinally.
The planner inertia matrix `(0.00730,0.01097,0.01793)` was deliberately rescaled
for a single equivalent arm. Applying it to physical rotor positions is wrong.
The rigid body instead uses the documented measured bifilar tensor
`(0.00829,0.00966,0.01793)` kg m², while preserving the planner matrix as metadata.
The 6 mm COM height remains an explicitly marked assumption.

`archer_b2_dynamics.py` provides:

- `update_actuators(thrusts, commands, dt)` with exact first-order 6 ms up / 11 ms down thrust lag.
- `body_wrench(thrusts, omega_body, rotor_accelerations)` returning body-frame force and torque at the COM.
- `world_drag_force(velocity_world)` for the measured isotropic linear drag.
- `step(state, commands, dt)` as a standalone numerical reference.

Normalized commands represent **thrust fraction above idle**, not raw DShot or
Betaflight stick inputs. Idle is 0.183 N/rotor and the sagging-pack TWR limit is
3.6. The model includes reaction torque, rotor acceleration reaction and rotor
gyroscopic torque, and uses the observed 54%/41% roll/pitch hard-step factors as
a conservative empirical approximation. These factors have not been fitted
across the full flight envelope. Battery sag, blade aerodynamics, ground effect,
wind, sensor noise and controller behavior are not identified by these files.
The rate-profile limits are controller-command limits, not physical velocity clamps.

For a host adapter, at each physics substep update thrusts, calculate rotor
accelerations from `sqrt(thrust/KF)`, and call `body_wrench`. Rotate the body
force/torque if the host API expects world coordinates; add `world_drag_force`.
Apply the wrench once at the COM. Do not also apply per-rotor forces or gravity
from this reference, because that would double-count terms already handled by
the wrench or physics engine. Resolve the millisecond lag with a 1–2 ms substep
and confirm convergence for the competition's actual update rates.

## Camera and IMU mapping

`camera_calibration.yaml` is the input. `sensor_frames.py` derives all other
matrices. `T_A_B` maps column-vector coordinates in B into A, in meters.

The hierarchy is:

```
/World/ArcherB2
  /Sensors/IMU                         T_body_imu
    /CameraOptical                    inverse(T_body_imu) @ T_body_camera_optical
      /PrimaryCamera                  diag(1,-1,-1,1)
    /SecondaryCameraOptical           inverse(T_body_imu) @ T_body_secondary_camera_optical
      /SecondaryCamera                diag(1,-1,-1,1)
```

The optical frame is OpenCV: X right, Y down, Z forward. USD cameras use X
right, Y up, -Z forward. The final child transform performs that exact
conversion. The derived matrices and their inverses are checked numerically;
the primary visual lens and simulated optical center use the same source pose.

**Hardware calibration is still unavailable.** The input camera pose is the
photo estimate: `[0.093,-0.014,-0.015]` m, pitched upward 5 degrees. The secondary
camera is at `[0.093,+0.014,-0.015]` m with matching estimated tilt. This replaces
the former centered three-module nose. The 28 mm separation is a visual estimate,
not a measured stereo baseline; both cameras use placeholder intrinsics. No
measured IMU location/orientation was supplied, so the IMU is explicitly assumed
at the body origin and aligned with it. The 90-degree FOV is a placeholder;
distortion, camera/IMU time offset, IMU noise and biases are unmeasured.
Mathematically consistent transforms do not establish physical calibration.

To make the real camera–IMU mapping accurate, replace `T_body_imu` and
`T_body_camera_optical` with measurements or calibrated extrinsics, provide
camera intrinsics/distortion and temporal calibration, and update their status
fields. Rebuild so the visible lens assembly and USD sensor move together.

## Build and verify

Tested locally with Blender 3.6.2 and OpenUSD Python 26.8. On other machines set
`BLENDER_BIN` to the Blender executable. Install `usd-core`, `numpy`, and
`pyyaml` in your Python environment or in `.build_env`.

```bash
python3 generate_archer_b2_usd.py
# Geometry/render changes require the full build above.
# Physics/metadata-only rebuild:
python3 generate_archer_b2_usd.py --skip-visuals
.build_env/bin/python validate_archer.py
```

`Neros_Archer_B2_Dual_Camera_v6.zip` contains one top-level directory containing
only the current drone files. No backups, old versions, build environments or
reference photos are included. The bundle contains the editable scene, USDs, textures, scripts, calibration
inputs and reports. Keep the textures directory with loose USD files or use
the self-contained USDZ.

References: supplied flight photograph, Archer product diagram, CAD close-up,
bench photographs IMG_6698–IMG_6707, and the measured hardware YAML.
[OpenUSD camera convention](https://openusd.org/dev/api/class_usd_geom_camera.html)
and [cube schema](https://openusd.org/dev/api/class_usd_geom_cube.html) govern the
export. [Neros' announcement](https://www.neros.tech/articles/u-s-army-selects-neros-archer-fpv-for-pbas-program)
confirms an 8-inch Archer platform; public marketing performance claims are not
used to overwrite the measured B2 parameters.
