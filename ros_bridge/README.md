# Isaac Drone Racer ROS Bridge

ROS 2 node that runs the Isaac Lab drone sim and streams telemetry to ROS while accepting RC override commands from the autonomy stack.

## Build (ROS 2 workspace)

1. Build the message package first, then the bridge:

   ```bash
   cd /path/to/your/ros_ws
   # Copy or symlink packages into src (e.g. idr_autonomy_msgs, isaac_ros_bridge)
   colcon build --packages-select idr_autonomy_msgs isaac_ros_bridge
   source install/setup.bash
   ```

2. If you use `main_flightstack` and its `autonomy_msgs` instead of the local `idr_autonomy_msgs`, build that workspace and source it; the node will fall back to `autonomy_msgs.msg.DroneState` if `idr_autonomy_msgs` is not available.

## Run the bridge (sim + telemetry)

From the **isaac_drone_racer** repo root, with Isaac Lab environment active (conda/venv) and ROS 2 sourced:

```bash
cd /path/to/isaac_drone_racer
source /opt/ros/humble/setup.bash
source /path/to/ros_ws/install/setup.bash   # if you built idr_autonomy_msgs / isaac_ros_bridge

PYTHONPATH=$PWD:$PYTHONPATH python3 ros_bridge/interface_node.py \
  --task Isaac-Drone-Racer-A2RL-full-Play-v5 \
  --num_envs 1 \
  --headless
```

Or, if the bridge is installed in your workspace:

```bash
ros2 run isaac_ros_bridge isaac_ros_bridge_node --ros-args -p task:=Isaac-Drone-Racer-A2RL-full-Play-v5
```

(Note: `ros2 run` requires the Isaac Lab Python env and `PYTHONPATH` to include isaac_drone_racer so `tasks` and `utils` import correctly.)

## Verify telemetry

With the bridge running in another terminal:

```bash
source /opt/ros/humble/setup.bash
python3 /path/to/isaac_drone_racer/ros_bridge/scripts/verify_telemetry.py
```

You should see `OK` for `/drone/state/pose`, `/drone/state/twist`, `/drone/state/raw`, and `/drone/state/rc_active`. Optional topics show `OK` if the bridge publishes them.

Quick topic check:

```bash
ros2 topic list
ros2 topic echo /drone/state/pose --once
ros2 topic echo /drone/state/raw --once
```

## Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/drone/state/pose` | geometry_msgs/Pose | Drone pose (position + orientation) |
| `/drone/state/twist` | geometry_msgs/Twist | Linear and angular velocity |
| `/drone/state/raw` | std_msgs/Float32MultiArray | Raw 16-D observation vector |
| `/drone/state/rc_active` | std_msgs/Bool | True when RC override is active |
| `/drone/state/obs_full` | std_msgs/Float32MultiArray | Full observation (if longer than 16) |
| `/drone/scene/target_pose` | geometry_msgs/PoseStamped | Current gate/target pose |
| `/camera/image_raw` | sensor_msgs/Image | Camera image (if enabled) |
| `/localization_msg` | autonomy_msgs/DroneState or idr_autonomy_msgs/DroneState | Fused state for flight stack |

**Subscribed:**

| Topic | Type | Description |
|-------|------|-------------|
| `/rc/override` | mavros_msgs/OverrideRCIn | RC commands from multiplexer (PWM channels) |
| `/rc/override_legacy` | std_msgs/Float32MultiArray | [roll, pitch, thrust, yaw] normalized (optional) |

When no RC command is received (or after `--rc_timeout` seconds), the drone is commanded to hover (zero action).
