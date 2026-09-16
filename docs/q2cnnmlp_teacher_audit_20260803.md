# Q2 CNN+MLP teacher audit

The selected Human38 checkpoint is suitable as a frozen offline visual teacher,
but it is not compatible with direct insertion into the PPO zero-shot actor.

The selected epoch is 55 of the temporal H002 run. Its source checkpoint hash
is `f02f2791bdb174c8c3a26f4284fa97d803a02599702c199ae3a974ad078624b1`,
deployment policy hash is
`ac07d08c699c4031c90577f81820f9a65fe400a61d8258fa6885fae5a406764c`,
and tensor-state hash is
`ac9d1f9b70781281dd4923485c8476ad12d1fd540a4354a01801b87cb7b6d7a6`.
Training completed normally on the frozen 30/4/4 run split. The untouched test
set contains 10,113 control rows and 3,030 real video events; normalized action
MAE is 0.079338 with per-axis MAE 0.146659/0.065430/0.082047/0.023216.
This is offline imitation evidence, not rollout readiness.

The frame encoder maps 160x90 RGB to a 128-vector. The action policy consumes an
eight-tick causal stack of that vector plus 27 telemetry features: FRD accel and
gyro, frame/IMU timing flags, and an 18-class gate one-hot. It outputs normalized
FRD rate/thrust commands. PPO instead consumes one 33-vector in FLU containing
gravity, gyro, velocity, and two ordered corner blocks, then emits an unbounded
raw action whose deployment endpoint applies `tanh` and the AIGP wire transform.

Permitted uses that preserve the untouched PPO contract are:

1. Freeze H002 and train separate CPU/offline probes from its 128-vector to the
   existing PPO observation fields: current/next ordered corner UV/visibility,
   body velocity, or gate identity. At evaluation, the probe must still produce
   the exact 33-D PPO observation in its original order and units.
2. Use H002 gate logits or embeddings as auxiliary targets while training an
   observation estimator. The PPO checkpoint, normalizer, actor, action mapping,
   and live 100 Hz schedule remain unchanged.
3. Use H002 action output only as a teacher label or disagreement diagnostic.
   It must not be blended with PPO during the untouched zero-shot trial.

Directly concatenating the 128-vector, replacing gate corners with an embedding,
copying the H002 action head, or applying its FRD action normalization would
change the PPO contract and requires a new trained policy campaign.

The campaign now requires the single root `campaign_release.json` marker before
any Isaac subprocess starts. It is intentionally committed with `released=false`
because auth60 and both GPU owners are active. Coordinator release must atomically
replace it with the same schema and hashes, `released=true`, and both ownership
flags false. The campaign command itself remains unchanged.
The obsolete PID 2189153 must be terminated while stopped, never continued;
release additionally requires that `/proc/2189153` no longer exist.
