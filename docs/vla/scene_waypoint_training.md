# Train a known-map VLA on three future waypoints

This release pairs the mission instruction and a 224×224 RGB frame with a global
rigid-body pose and a static map of the recorded scene. It predicts three
achieved waypoints in one pass. The dataset contains 1,000 simulated flights
from one gate configuration. Human review of the language drafts is pending.

| Split | Flights | Supervised observations |
| --- | ---: | ---: |
| Train | 800 | 127,206 |
| Validation | 100 | 16,000 |
| Test | 100 | 15,948 |

## Inputs and outputs

- `steps.language_instruction` is the original natural-language mission. The
  image and `steps.observation.mocap_pose` share the same physics tick. Pose is
  world XYZ in metres followed by the Hamilton WXYZ quaternion rotating body
  FLU into `nighttime_net_world`. The release uses the measured **simulator**
  rigid-body pose as a stand-in for optical motion capture. A mocap system
  must register its world frame to the map, calibrate the tracked rigid body
  to the drone body, and time-align pose to the camera exposure. Pose alone
  is the telemetry input in this baseline.
- `scene_graph.json` is shared by all episodes. It uses the drone-vln
  `object_affordance_graph_v1` format. It contains the two gates
  (`stacked_01` and `stacked_02`), their four named openings, and the dog and
  dinosaur landmarks. Opening yaw follows the gate's native passage axis +Y.
  The static geometry is authored simulator knowledge. Object status fields
  describe the map initialization. They do not measure current visibility or
  obstruction. The network receives object identities, poses, extents,
  openings and geometric relations. The map contains no per-flight target,
  future state or action.
- `steps.action` has 12 floats. Reshape to `(3, 4)` in horizon order
  **0.5, 1.0, 1.5 seconds**. Each row is forward, left, up in metres and
  signed yaw change in radians. All rows use the heading at the image time.
  Each supervised observation has three real future poses from the same
  flight. The final RLDS observation has a masked zero action and is removed
  by the training loader.
- The fork encodes the map and the current pose as text in the human prompt;
  RGB still goes through DINO/SigLIP. Numeric pose and action arrays retain
  float precision on disk. The prompt formats geometry and pose to three
  decimals. Training supervises 12 action tokens with split-wide, train-only
  per-component normalization. Far-horizon uncertainty and map sensitivity
  should be evaluated separately from the near waypoint.

The supplied map occupies 418 tokens with the handoff's Qwen tokenizer.
Using an identity pose, the conditioned instructions for the 1,000 flights
span 507–528 tokens before chat formatting and action tokens.

## Start on a fresh two-A100 machine

The [OpenVLA-Mini training guide](https://github.com/timothyypark/openvla-mini/blob/c58dc238e7fde0479f76a27292c738f2c7d11f83/SCENE_WAYPOINT_TRAINING.md)
starts with an existing clone and the local
`controller_scene_waypoints_1000_v1.zip`. Fetch the fork branch from inside
the clone on the training machine. It includes the scene-conditioned trainer,
decoder, dataset checks and launch instructions.

```bash
git fetch https://github.com/timothyypark/openvla-mini.git feature/drone-waypoint-training
git switch --detach FETCH_HEAD
less SCENE_WAYPOINT_TRAINING.md
```

## Rebuild and independently audit the release

The collection machine needs the configured Isaac runtime, this Isaac working
tree, its scene assets, and the sibling `drone-vln` checkout (tested at
`fa36c41`). Run these commands from the Isaac repo. If you already have the
audited recordings and the original 0.5-second release, skip collection and
the first export. Set `VLA_WAYPOINT_CAMPAIGN` and `VLA_SCENE_SOURCE` to those
existing directories and choose a fresh `VLA_WAYPOINT_RELEASE` for conversion.

For a new 1,000-flight campaign, use a new output root. The CPU stage qualifies
the trajectories. The collector executes them in PhysX, renders the camera
frames, records state and creates the draft instructions. It resumes by batch.
See the [collection setup and commands](controller_dataset.md#run-and-resume).

```bash
export VLA_WAYPOINT_CAMPAIGN="$PWD/outputs/synthetic/scene_waypoint_rebuild"
scripts/run_vla_cpu.sh -m drone_vla.collection_campaign generate \
  --root "$VLA_WAYPOINT_CAMPAIGN" --workers 6
scripts/run_vla_cpu.sh -m drone_vla.collection_campaign collect \
  --root "$VLA_WAYPOINT_CAMPAIGN" --gpu 0
```

Review instructions before choosing labels for training. The
[reviewed-label workflow](controller_dataset.md#verify-and-review-the-first-release)
shows how to pass a reviewed catalog to the first exporter. The supplied
1,000-flight ZIP uses the draft labels.

Create the lightweight export environment, export the first waypoint release,
then join its images to the measured poses for the three-horizon release. The
second converter builds one scene graph, verifies the shared geometry across
flights and checks each retained 0.5-second target against the first export.

```bash
uv venv --python 3.11 /tmp/isaac-scene-release
export RELEASE_PYTHON=/tmp/isaac-scene-release/bin/python
uv pip install --python "$RELEASE_PYTHON" 'tensorflow-cpu==2.15.0' \
  'tensorflow-datasets==4.9.3' 'tensorflow-metadata==1.14.0' 'setuptools<81' \
  'numpy<2' 'opencv-python-headless<4.12' scipy pyyaml pillow pytest

export VLA_SCENE_SOURCE="$PWD/outputs/datasets/waypoint_rebuild"
export VLA_WAYPOINT_RELEASE="$PWD/outputs/datasets/scene_waypoint_rebuild"
OPENCV_FFMPEG_THREADS=2 uv run --no-project --python "$RELEASE_PYTHON" \
  python -m drone_vla.waypoint_dataset "$VLA_WAYPOINT_CAMPAIGN" "$VLA_SCENE_SOURCE" --workers 6
PYTHONPATH="$PWD/../drone-vln/src" uv run --no-project --python "$RELEASE_PYTHON" \
  python -m drone_vla.scene_waypoint_dataset "$VLA_SCENE_SOURCE" \
  "$VLA_WAYPOINT_CAMPAIGN" "$VLA_WAYPOINT_RELEASE"
uv run --no-project --python "$RELEASE_PYTHON" python -m pytest -q \
  tests/vla/test_scene_waypoint_release.py
```
