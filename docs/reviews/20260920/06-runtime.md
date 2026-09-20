# Runtime architecture review — reviewer 06

Scope: Betaflight/SITL, ROS, numeric/Isaac boundaries and external runtime dependencies. Reviewed runtime sources are unchanged between requested commit `f18b361` and current `ca59250`. Static inspection only; the root reviewer reports 117 offline/native/SITL checks and five GPU integration tests passing. No runtime or hardware changes were made. Alex's hardware measurements remain authoritative.

## Strengths

- The qualified numeric SITL transport checks kernel receive timestamps, acknowledgement simulation time and stale output, with real loopback integration coverage (`drone_racer/interfaces/run_sitl_stability.py:149`, `tests/test_sitl_transport_integration.py:17`). These are useful contracts to preserve during extraction.
- CPU policy evaluation already shares physical command and observation implementations with the simulator (`drone_racer/interfaces/physical_policy_adapter.py:17`). `hardware/dynamics/native_motor_plant.py:19` explicitly adapts Alex's authoritative profile into the external numeric model.
- Endurance runs hash external inputs and detect changes during execution (`drone_racer/interfaces/run_sitl_stability.py:676`, `:939`), providing a strong basis for reproducible runtime packaging.

## Prioritized findings

1. **P1 — Two incompatible implementations claim the SITL bridge boundary.** `drone_racer/ros/sitl.py:49` decodes 16 float TCP packets; `:125` opens a TCP connection and `:153` forwards the first four outputs without the qualified transport's motor permutation. The exercised numeric path uses UDP (`drone_racer/interfaces/run_sitl_stability.py:79`) and the external motor decoder (`:165`), with lockstep timestamp handling (`:156`). The integration test establishes its different wire order (`tests/test_sitl_transport_integration.py:25`). ROS's implementation is therefore not an interchangeable front end for this validated path. It is also absent from ROS console entry points (`drone_racer/ros/setup.py:32`). Consolidate on the qualified transport and expose ROS only as a message adapter; remove the obsolete bridge or explicitly document a separate supported protocol with its own integration proof.

2. **P1 — Reusable runtime mechanisms belong to a diagnostic command.** The 1,061-line `run_sitl_stability.py` owns transport, recording allocation, RC streaming, physics execution, firmware startup, configuration and qualification reporting. Policy evaluation imports its implementation helpers (`drone_racer/interfaces/evaluate_sitl_policy.py:31`), so a production evaluator depends on an endurance CLI's internal structure. Extract mechanisms before adding another backend; retain experiment-specific acceptance and reporting in diagnostic commands.

3. **P2 — Dependency and configuration ownership remain process-global.** `drone_racer/interfaces/run_sitl_stability.py:649` changes `BF_SITL_PORT_OFFSET` and inserts a user-supplied checkout into `sys.path` before importing `bf_sitl`; policy evaluation repeats this pattern (`drone_racer/interfaces/evaluate_sitl_policy.py:347`). README setup depends on sibling directories (`README.md:97`), while dependency metadata does not declare either numeric or flightstack package (`pyproject.toml:13`). Input hashing helps audit a run, but does not establish installation or lifecycle contracts. Use explicit dependency versions/paths and a resolved immutable session configuration passed to one firmware adapter. Keep process environment changes inside subprocess startup.

4. **P2 — Import boundaries hide initialization and failures.** `drone_racer/ros/interface_node.py:251` parses arguments at import; `:266` probes the GPU and `:279` launches Isaac before `main()`. Separately, importing the package attempts environment registration and swallows any `ImportError` (`drone_racer/__init__.py:32`), including failures inside registration. This prevents straightforward CPU reuse of ROS conversion logic and can mask broken simulator installs. Make registration explicit and move executable startup behind entry points.

## Target ownership/tree

```text
hardware/                        # trusted profiles and plant implementations
maps/                            # course authority
train/                           # training entry points and rewards
drone_racer/
  runtime/
    session.py                   # typed resolved configuration, lifecycle
    sitl/{transport,firmware,recording}.py
    backends/{numeric,isaac}.py   # state/step adapters
  interfaces/                    # policy-facing adapters
  ros/                           # messages and ROS lifecycle only
  validation/                    # endurance/evaluation command orchestration
```

Backends share state, units, motor ordering and timing contracts; preserve distinct integrators and fidelity assumptions.

## Migration sequence and acceptance

1. Extract qualified transport/recording/RC code without changing behavior. Existing transport, clock, lockstep and recording integrations pass with unchanged assertions.
2. Centralize firmware session configuration and installation metadata. A pinned dependency bundle launches from a relocated checkout without sibling `PYTHONPATH`; simultaneous independent sessions retain distinct ports/configuration.
3. Replace or retire legacy ROS SITL wiring. A real loopback transport-to-ROS integration proves motor order, normalization, freshness and teardown.
4. Separate importable ROS logic, explicit Isaac registration and executable bootstrap. CPU imports neither launch Isaac nor parse arguments; the existing GPU physical integration suite still passes after launch.
