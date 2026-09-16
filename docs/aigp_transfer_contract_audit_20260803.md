# Isaac-to-AIGP transfer-contract audit

The checkpoint and exported ONNX are numerically compatible, but live zero-shot
evaluation is fail-closed because the current loader can import a stale duplicate
`q2pilot` package.

## Verified contract

- Actor input order is 33 raw `float32` values: body-FLU gravity, gyro in rad/s,
  body-FLU velocity in m/s, current gate `[u,v,visible]` corners, then next gate
  corners. The checkpoint normalizer is folded into ONNX; its count is
  `629352208`.
- The actor is feed-forward, with four 512-wide ReLU hidden layers and no
  recurrent state. Raw actor output is unbounded. Isaac deployment applies
  `tanh` once.
- Gate telemetry is a zero-based active target index. A credit advances the
  current block to gate N and the look-ahead block to N+1. Map points are ENU;
  policy body axes are FLU. Corner identity is Isaac local order, not detector
  image order.
- Rate targets are `tanh(raw[:3]) * [1.65,1.65,1.30]` rad/s in FLU. The live
  boundary then applies gain compensation `[0.387,0.388,0.444]` and command
  signs `[-1,+1,+1]` exactly once. Raw FRD gyro conversion is independently
  `[+1,-1,-1]` and must not contain the command signs.
- Collective is `0.71 * (tanh(raw[3])+1)/2`. The Isaac thrust curve is a plant
  model, not another live command conversion.
- Isaac and the active `q2ppo/fly.py` contract specify 100 Hz. The checkpoint
  is feed-forward, so no hidden-state reset is needed.
- CPU PyTorch and ONNX inference agree on three golden observations with maximum
  absolute raw-action error `9.536743e-7`.

## Fail-closed live blocker

`q2ppo/fly.py` prepends its own directory to `sys.path`, so `import q2pilot`
resolves to `q2ppo/q2pilot`, not the canonical top-level package. The two copies
already differ in `io/mavio.py` and `state/vision_state.py`. The older
`q2ppo/run_isaac_policy.py` is also incompatible with this checkpoint: it
defaults to 60 Hz, hard-clips actions, scales rates by 3.0, and uses the old
frame-sign path.

The q2-bc-live patch must remove `q2ppo/q2pilot`, stop prepending `q2ppo` as a
top-level package root, default `--onnx` to
`checkpoints/isaac_aigp_transfer_best.onnx`, and assert before opening sockets:

```python
import q2pilot

expected = PACKAGE_ROOT.parent / "q2pilot" / "__init__.py"
assert Path(q2pilot.__file__).resolve() == expected.resolve()
assert args.hz == 100.0
assert args.onnx.resolve() == (
    PACKAGE_ROOT / "checkpoints/isaac_aigp_transfer_best.onnx"
).resolve()
```

Its preflight must additionally verify the manifest artifact hashes and ONNX
golden vectors before reset/arming. Zero-shot must prohibit every optional
modifier: early ONNX, tape, MPC, residual, action bias/EMA, rate scaling, gate
feedback, thrust floors, and non-unit next-gate scaling.

The machine-readable promotion requirements are in
`docs/aigp_zero_shot_evaluation_manifest_20260803.json`. Isaac reward, a partial
gate frontier, or a run without the real finish flag is not promotion evidence.

The current live loader now has canonical import, artifact-hash, golden-vector,
100 Hz, and zero-shot assertions. Its default handoff thrust floor is 0.28, so
an untouched zero-shot invocation must explicitly pass
`--zero-shot --handoff-thrust-floor 0`. After plant morph, the ONNX must be a
fresh export of the checkpoint named by `campaign_result.json`, and that result
must say `zero_shot_export_eligible=true`. PPO is never updated in AIGP.
