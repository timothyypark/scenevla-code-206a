# Rohan reward and Richik scene integration

Sources were fetched and compared with the remote tips on 2026-09-20 before
adaptation. Both were already ancestors of `aigp`; no duplicate cherry-pick or
replacement history was needed.

**Course authority is unresolved for training.** The supplied numeric-sim
`AGENTS.md` explicitly makes the physical handoff authoritative and calls
11/11b alternative openings. Richik's existing split-S map instead requires
both openings in sequence. The diagnostic task and current preview below use
that named split-S variant; they must not be described as validating the
handoff rule. Owner clarification has been requested before new training.

| Contribution | Author and preserved upstream commit | Active implementation |
| --- | --- | --- |
| Real-track v3 reward and anti-hover push-through term | Rohan Gulati, `025c703eaf5a5789677fd00ea4b7ba6fe0ab4153`; branch tip `c181570f125307181adc301e7fab35070437771c`, merged by `5a2e045` | `train/rewards.py`, Betaflight collector, `drone_racer/envs/costa_mesa.py` |
| Scene backgrounds, lighting, gate gloss and exposure randomization; Costa Mesa split-S route | Richik Pal, `e8053899a867e151ec2e3a79a009b85594bfa911` (`richik-dev`) | `drone_racer/randomization/{scene,presets,__main__}.py` |

Original reward files: `tasks/drone_racer/env_cfgs/track_real_v3.py:289` and
`tasks/drone_racer/mdp/rewards.py` at Rohan's tip. Richik's source is
`drone_racer/mdp/visual_dr.py` and its attachment in `q2_live_perception.py`.
Use `git show COMMIT:PATH` to inspect the original implementation and notices.
The upstream reward file carries BSD-3-Clause attribution to Kousheek
Chakraborty; Rohan's added terms are credited here and in the implementation.
Scene code retains its Ai Robotics @ Berkeley copyright notice.

The original numeric transformer teacher/student campaign used geometric
expert imitation and DAgger. It did **not** optimize Rohan's reward. Nor did
the previous standalone Betaflight PPO use this reward. Existing checkpoints
retain their original training provenance.

## Reward contract

Rohan's v3 weights are: termination −500, squared angular velocity −0.005,
progress 25, pass/miss ±400, heading 2, push-through 3, alive −1.5. His policy
interval is 0.01 s; Isaac's RewardManager multiplies every weight by that
interval. Thus a passage pays **4**, not 400, and progress pays **0.25/m**.
The new shared CPU/CUDA implementation preserves those event/metre values
at 50 Hz; angular-rate, heading and push-through remain continuous rates.

The named adaptation is `rohan_costa_mesa_v1`. Deliberate changes:

- Alive cost is −2.5/s. Rohan's original combination pays +0.5/s for hovering
  while perfectly facing a gate; the adapted combination pays −0.5/s.
- Push-through keeps his 2 m approach-side band and >0.5 m/s normal velocity,
  and additionally requires being within 2 m laterally and vertically. This
  avoids rewarding motion far along the infinite gate plane.
- Swept, forward, ordered aperture crossings decide pass/miss. Failure suppresses
  passage and positive shaping; successful completion and timeout are not crashes.
- The existing raw-action saturation cost is retained. Timeout still bootstraps
  the critic. The success condition remains all 24 ordered targets.

Target distance is always evaluated against the target from before advancement.
Betaflight rollouts save every reward component, its contract, source hash and
terminal state. The independent NumPy trace auditor rescores this contract;
its explicit historical branch still audits already-recorded older objectives.

The Isaac diagnostic task `Isaac-Archer-B2-CostaMesa-Eval-v1` uses the same reward
implementation, Alex's physical Archer B2 configuration, and Ben's gate asset.
It selects `maps/aigp_costa_mesa_2lap_splits.yaml`: 11 physical aperture crossings
plus a virtual finish per lap, upper/lower openings in opposite directions.
Rohan's invisible gate-6 waypoint and alternative map are **not** substituted
for the surveyed course. Actual Betaflight remains the learning rollout path.

## Modular appearance configuration

`nominal` disables appearance perturbations; `costa-mesa` uses narrower explicit
training priors; `richik-stress` retains Richik's full appearance ranges. Select
backdrops, lighting, materials and exposure independently. Physics, course
placement and sensor errors are controlled separately.

```bash
uv run --no-project --python "$PYTHON" python -m drone_racer.randomization \
  --preset costa-mesa --seed 31 --components backdrops lighting materials \
  --manifest outputs/costa_mesa/scene.json
```

Append `--module MODULE -- MODULE_ARGUMENTS` to launch with the same interpreter
and seed. Existing Q2/Q3 VisDR tasks use this shared attachment. Each appearance
component has independent streams per environment, with separate global streams
for shared dome/sun/exposure settings. The manifest records all bounds, seed
scheme, texture hashes and implementation hashes. Renderer-global lighting
cannot be independent for simultaneous environments.

The sibling flightstack provides `tmuxp/session.py isaac` to open a persistent
rendered course preview; it is labelled as kinematic visualization, not learned
policy evaluation. New reward integration is not a new trained checkpoint, and
geometry/reward tests do not establish autonomous lap stability or physical
transfer. Full paired training and validation remain required before promotion.

## Validation on 2026-09-20

- Ten offline integration cases passed: three randomized 24-target courses,
  swept intersections, CPU/CUDA grouped placement, recorded timing split, and
  three historical actual-firmware trace audits.
- CUDA/PhysX Costa Mesa integration passed: 24 ordered crossings pay 96 total
  gate reward, same-step CPU/GPU term parity, successful finish/reset without
  a crash penalty, and actual USD seeded backdrop replay/isolation.
- Existing USD/PhysX reset-isolation integration passed separately. Isaac 5.1
  requires separate app invocations here; creating the second environment in
  one invocation stalled in its simulation-stop callback. Failed logs retained.
- Actual Betaflight 4.4.3 smoke: 100 transitions over 2 simulated seconds, one ordered
  passage, clean transport completion and unchanged inputs. Independent reward
  error <=3.05e-9; terminal error 2.99e-9; observations/actions/RC replay exactly.
  This verifies collector wiring, not a full race or a newly trained actor.
- Six flightstack tmuxp integration checks passed: five profile expansions
  and a real disposable tmux server retained completed panes and their output.
- The persistent Isaac 6 preview rendered the corrected course and seeded
  appearance at approximately 22 frames/s; its HTTP endpoint returned 200 and
  the saved frame was inspected. The elevated orbit clears the backdrop walls.
- Ruff checks and formatting pass on the changed training, scene, viewer and
  integration-test scope. Ty passes on new modules, collector, auditor, viewer
  and new tests when the local Isaac/firmware dependencies are on its search
  path. Five pre-existing type diagnostics remain in the inherited Q2/Q3 task
  configs (dynamic reward/observation configuration and ManagerTerm annotation).

Physics tests use the installed Isaac 5.1/IsaacLab 2.3.1 environment. The rendered
viewer uses the installed Isaac 6.0.1/IsaacLab 6.1.14 environment because 5.1's RTX
viewport crashed during initialization on this host. The preview advances USD/
physics scene time and appearance events directly; it does not call the policy,
controller or reward managers. Neither this viewer nor the version workaround
qualifies Isaac 6 for physical-policy training. Both failed preview starts and
successful logs are retained in the sibling flightstack's `runs/tmuxp/`.

Evidence: `outputs/rohan-richik-integration/` contains JUnit, simulator logs,
scene manifest, actual-firmware trace/report and `betaflight-smoke/reward_audit.json`.
