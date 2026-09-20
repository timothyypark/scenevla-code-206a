# Environment configurations

Every task id is registered with `gym.register` in `__init__.py`; the physical
family is registered in a loop over its configuration variants. Grep that file
for the exact id strings. `agents/` holds the rsl_rl and skrl runner
configurations those registrations name.

| Module | Task family |
| --- | --- |
| `physical_training.py` | `Isaac-Archer-B2-Physical-*-v1`: Archer B2 training on the primary-source Costa Mesa course. The active training family. |
| `physical_handoff.py` | Primary-source physical course for geometry and scoring qualification (Isaac integration tests). |
| `q3_physical.py` | `Isaac-Drone-Racer-Q3Phys-*`: physical qualifier course with visual DR and the learning-free pilot; rail selected by `Q3_RAIL_JSON`. |
| `q3_106b_loop.py` | 106B 13-gate loop flown with the Q2 observation/plant. |
| `q2_16gate.py` | Qualifier 2 egocentric map-free task (v12 lineage). |
| `q2_competition.py` | Competition-calibrated continuation of Q2-v12. |
| `q2_live_perception.py` | Q2 with the real gate detector in the observation loop. |
| `q2_relpose.py` | Q2 with a relative-gate-pose observation instead of image corners. |
| `q2_fast8.py` | Q2 v14: 17 gates under 13 s on an 8:1 airframe under full DR. |
| `q2_deploy_obs.py` | Q2 v13 observed only through what the race sends. |
| `q2_gate_drill.py` | One random gate ahead and one past it. |
| `qualifier1_106b.py` | Qualifier 1 track on the 106B-ported MDP. |
| `dronerace_13gate.py` | 13-gate winding loop that `checkpoints/q1_policy.npz` was trained on. |
| `a2rl_13gate.py` | A2RL v6 13-gate track on the 106B-ported MDP. |
| `false_gates.py` | Non-scored, detector-visible decoy gate prims along the racing line. |

The Q1/Q2/A2RL surrogates stay for geometry, observation and dynamics
diagnostics; they are not the training target. Track files, scoring and scene
construction live in `../tracks/`; rewards, observations, actions and
terminations in `../mdp/`.
