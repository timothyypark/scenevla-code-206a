# Ground-truth or inferred gate detection.
#
# Published by: yolo26_gate_detector_node, sim_gt_detector, or any
# DetectorPlugin.  Consumed by: localization_node, online planner,
# ml_policy_node.
#
# Source field lets downstream nodes distinguish origin:
#   0 = UNKNOWN, 1 = SIM_GROUND_TRUTH, 2 = YOLO, 3 = COLOR_FILTER, 4 = MANUAL
#
# Corner ordering (looking from the approach side):
#   [0] top-left   [1] top-right   [2] bottom-right   [3] bottom-left
# Inner corners = fly-through opening.  Outer corners = structural frame.
#
# keypoints_2d layout (if available): [u0, v0, ..., u7, v7] in pixels,
#   indices 0-3 inner, 4-7 outer (same order as 3D corners).
# keypoints_visible: per-keypoint bool (1.0 visible, 0.0 not).

std_msgs/Header header
int32 gate_id
float32 tracking_confidence

# --- Source identifier ---
uint8 SOURCE_UNKNOWN=0
uint8 SOURCE_SIM_GT=1
uint8 SOURCE_YOLO=2
uint8 SOURCE_COLOR_FILTER=3
uint8 SOURCE_MANUAL=4
uint8 source

# --- 3D pose & distance ---
geometry_msgs/Pose pose
float32 distance
float32 confidence
bool detected

# --- 3D corners (world frame) ---
geometry_msgs/Point center_point
geometry_msgs/Point[] outer_corners
geometry_msgs/Point[] inner_corners

# --- 2D projected keypoints (pixel coords, camera frame) ---
float32[] keypoints_2d
float32[] keypoints_visible
