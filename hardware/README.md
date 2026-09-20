# Hardware

`archer_b2.yaml` is the trusted hardware profile, credited to **Alex**, copied
from `ROSBAGS/_supporting/archer_b2_hw.yaml` with its source SHA-256. It retains
all measured source fields and adds explicit physical geometry and conventions.
`archer_b2_profile.py` supplies the simulator adapters with those values.

| Quantity | Archer B2 |
| --- | --- |
| All-up mass | 1.625 kg |
| Physical inertia, x/y/z | 0.00829 / 0.00966 / 0.01793 kg m² |
| Roll / pitch moment arms | 0.1413 / 0.1095 m |
| Loaded motor rise / fall lag | 6 / 11 ms |
| Thrust coefficient / yaw reaction arm | 7.611e-6 N/(rad/s)² / 0.015 m |
| Rotor inertia | 2.4e-5 kg m² |
| Horizontal drag | 0.30 s⁻¹ |
| Hard-step roll / pitch authority factors | 0.54 / 0.41 |
| Sagging-pack thrust envelope | 3.6 × weight = 57.3885 N |
| Maximum roll/pitch, yaw rates | 7.68, 6.63 rad/s |
| Collision envelope, x/y/z | 0.422 / 0.486 / 0.20 m |

The 0.20 m height is a conservative clearance assumption. Vertical drag is
unidentified and is zero in the nominal model. World is ENU, body FLU, quaternion
is wxyz (body to world). Canonical motors are FL, FR, RR, RL; Betaflight motors
are RR, FR, RL, FL. The YAML records the complete signs and index mappings.

The source planner uses a single 0.1244 m arm with **adjusted** inertia
0.00730 / 0.01097 / 0.01793. PhysX and the numeric plant use the physical
rectangle and physical inertia, avoiding double application of that adjustment.
The 0.059 m planner arm is a conservative alternative, not the frame geometry.

`drones/` contains tracked USDs and meshes; `drone_params/` and the five/seven-inch
modules describe separate competition baselines. `calibrations/` contains
measured camera/IMU calibration, timing arrays and controller provenance.
`dynamics/` contains motor/body implementations and system-identification tools.
Gate USDs, floor materials and course layouts belong in `../maps/`.

The active Betaflight plant and the physical Isaac surrogate load this profile.
Domain randomization is an explicit training perturbation around the nominal
measurements. The surrogate retains its conservative actor command envelope;
the measured maximum rates do not automatically widen a trained actor's limits.
