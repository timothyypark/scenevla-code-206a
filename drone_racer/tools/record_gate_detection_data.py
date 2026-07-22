# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Record gate-detection training data from Isaac Sim.

Runs a drone-racing environment with camera enabled, captures RGB frames and
projects gate keypoints (inner + outer corners) into 2D pixel coordinates.
Saves the dataset in COCO-keypoint format and optionally YOLO-pose format.

Usage (from ``isaac_drone_racer_private/``)::

    # COCO format (default), 2000 frames, random policy
    python drone_racer/tools/record_gate_detection_data.py \\
        --task Isaac-Drone-Racer-A2RL-13gate-Play-v8 \\
        --num_frames 2000 --output_dir data/gate_detection

    # YOLO format, with annotated previews saved
    python drone_racer/tools/record_gate_detection_data.py \\
        --task Isaac-Drone-Racer-A2RL-13gate-Play-v8 \\
        --num_frames 5000 --format yolo --save_annotated \\
        --output_dir data/gate_detection_yolo

    # Deterministic hover (zero actions) for static-camera captures
    python drone_racer/tools/record_gate_detection_data.py \\
        --task Isaac-Drone-Racer-A2RL-13gate-Play-v8 \\
        --num_frames 500 --policy hover --output_dir data/hover_captures

The script requires a task whose PLAY config keeps ``tiled_camera`` active
(e.g. ``Isaac-Drone-Racer-A2RL-13gate-Play-v8``).

Output structure (COCO)::

    output_dir/
      images/          # {frame_id:06d}.png
      annotated/       # (optional) images with keypoints drawn
      annotations.json # COCO-keypoints format
      metadata.json    # run parameters, env config hash, etc.

Output structure (YOLO)::

    output_dir/
      images/          # {frame_id:06d}.png
      labels/          # {frame_id:06d}.txt (YOLO-pose lines)
      annotated/       # (optional)
      dataset.yaml     # Ultralytics-compatible dataset descriptor
      metadata.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time

from isaaclab.app import AppLauncher
from drone_racer.utils.launcher_cli import add_isaac_launcher_args

parser = argparse.ArgumentParser(
    description="Record gate-detection training data from Isaac Sim."
)
parser.add_argument(
    "--task", type=str,
    default="Isaac-Drone-Racer-A2RL-13gate-Play-v8",
    help="Isaac Lab task ID (must have tiled_camera enabled in PLAY config).",
)
parser.add_argument("--num_frames", type=int, default=1000, help="Number of frames to capture.")
parser.add_argument("--output_dir", type=str, default="data/gate_detection", help="Output directory.")
parser.add_argument(
    "--format", type=str, default="coco", choices=["coco", "yolo", "both"],
    help="Annotation format.",
)
parser.add_argument("--save_annotated", action="store_true", help="Save annotated preview images.")
parser.add_argument(
    "--policy", type=str, default="random", choices=["random", "hover", "checkpoint"],
    help="Action policy: random, hover (zero), or from a checkpoint.",
)
parser.add_argument("--checkpoint", type=str, default=None, help="Path to ONNX/JIT checkpoint (for --policy checkpoint).")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments (only env 0 is recorded).")
parser.add_argument("--skip_frames", type=int, default=0, help="Skip this many initial frames before recording.")
parser.add_argument("--all_gates", action="store_true", help="Annotate ALL visible gates, not just the target.")
parser.add_argument("--hfov", type=float, default=90.0, help="Camera horizontal FOV in degrees (fallback).")

add_isaac_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch
from PIL import Image as PILImage

import isaaclab_tasks  # noqa: F401
import drone_racer  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab_tasks.utils import parse_env_cfg
from drone_racer.assets.cameras import A2RL_CAMERA
from drone_racer.utils.gate_keypoint_projector import GateKeypointProjector


def _setup_dirs(base: str, fmt: str, save_ann: bool) -> dict[str, str]:
    dirs = {"images": os.path.join(base, "images")}
    if save_ann:
        dirs["annotated"] = os.path.join(base, "annotated")
    if fmt in ("yolo", "both"):
        dirs["labels"] = os.path.join(base, "labels")
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


def _load_policy(policy_type: str, checkpoint: str | None, device, action_dim: int = 4):
    """Return a callable ``policy(obs_tensor) -> action_tensor``."""
    if policy_type == "hover":
        return lambda obs: torch.zeros(1, action_dim, device=device)
    if policy_type == "random":
        return lambda obs: torch.rand(1, action_dim, device=device) * 2 - 1
    if policy_type == "checkpoint":
        if checkpoint is None:
            raise ValueError("--checkpoint is required when --policy=checkpoint")
        if checkpoint.endswith(".onnx"):
            import onnxruntime as ort
            sess = ort.InferenceSession(checkpoint)
            inp_name = sess.get_inputs()[0].name

            def _onnx_policy(obs):
                obs_np = obs.detach().cpu().numpy()
                out = sess.run(None, {inp_name: obs_np})
                return torch.from_numpy(out[0]).to(device)
            return _onnx_policy
        model = torch.jit.load(checkpoint, map_location=device)
        model.eval()
        return lambda obs: model(obs)
    raise ValueError(f"Unknown policy type: {policy_type}")


def main():
    print(f"\n{'='*60}")
    print(f"  Gate Detection Data Recorder")
    print(f"  Task:       {args.task}")
    print(f"  Frames:     {args.num_frames}")
    print(f"  Format:     {args.format}")
    print(f"  Output:     {args.output_dir}")
    print(f"  Policy:     {args.policy}")
    print(f"{'='*60}\n")

    env_cfg = parse_env_cfg(
        args.task, device=args.device,
        num_envs=args.num_envs,
        use_fabric=not args.disable_fabric,
    )
    env = gym.make(args.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    uw = env.unwrapped
    if not (hasattr(uw, "scene") and "tiled_camera" in uw.scene.keys()):
        print("[ERROR] tiled_camera not found in scene. Use a PLAY task with camera enabled.")
        env.close()
        simulation_app.close()
        sys.exit(1)

    cam = uw.scene["tiled_camera"]
    cam_w = cam.cfg.width
    cam_h = cam.cfg.height
    print(f"  Camera: {cam_w}x{cam_h}")

    dirs = _setup_dirs(args.output_dir, args.format, args.save_annotated)

    spec = A2RL_CAMERA
    assert (cam_w, cam_h) == (spec.width, spec.height), (
        f"scene camera {cam_w}x{cam_h} != A2RL_CAMERA {spec.width}x{spec.height}"
    )
    projector = GateKeypointProjector(
        fx=spec.fx, fy=spec.fy, cx=spec.cx, cy=spec.cy,
        width=spec.width, height=spec.height,
    )

    obs, _ = env.reset()
    obs_t = obs[next(iter(obs))] if isinstance(obs, dict) else obs
    device = obs_t.device
    policy = _load_policy(args.policy, args.checkpoint, device)

    # Warm-up
    zero_act = torch.full((1, 4), -1.0, device=device)
    for _ in range(20):
        with torch.inference_mode():
            obs, _, _, _, _ = env.step(zero_act)

    coco_images = []
    coco_annotations = []
    ann_id = 0
    frame_id = 0
    total_skip = args.skip_frames
    skipped = 0

    KEYPOINT_NAMES = [
        "inner_top_left", "inner_top_right", "inner_bottom_right", "inner_bottom_left",
        "outer_top_left", "outer_top_right", "outer_bottom_right", "outer_bottom_left",
    ]
    SKELETON = [
        [1, 2], [2, 3], [3, 4], [4, 1],
        [5, 6], [6, 7], [7, 8], [8, 5],
    ]

    t0 = time.monotonic()
    print(f"  Recording {args.num_frames} frames (skipping first {total_skip})...")

    while frame_id < args.num_frames and simulation_app.is_running():
        obs_t = obs[next(iter(obs))] if isinstance(obs, dict) else obs
        with torch.inference_mode():
            action = policy(obs_t)
        if hasattr(env, "possible_agents"):
            action = {a: action for a in env.possible_agents}
        with torch.inference_mode():
            obs, rew, terminated, truncated, info = env.step(action)

        if skipped < total_skip:
            skipped += 1
            continue

        image_np = cam.data.output["rgb"][0].detach().cpu().numpy()

        cam_pos = cam.data.pos_w[0].detach().cpu().numpy()
        cam_quat = cam.data.quat_w[0].detach().cpu().numpy()

        K = None
        if hasattr(cam.data, "intrinsic_matrices") and cam.data.intrinsic_matrices is not None:
            K = cam.data.intrinsic_matrices[0].detach().cpu().numpy()

        try:
            cmd_term = uw.command_manager.get_term("target")
        except (AttributeError, KeyError):
            continue

        result = projector.project(
            cmd_term,
            camera_pos_w=cam_pos,
            camera_quat_w=cam_quat,
            env_id=0,
            image=image_np if args.save_annotated else None,
            all_gates=args.all_gates,
        )

        fname = f"{frame_id:06d}.png"
        PILImage.fromarray(image_np.astype(np.uint8)).save(
            os.path.join(dirs["images"], fname)
        )

        if args.save_annotated and result.image_annotated is not None:
            if args.all_gates:
                for gi in result.all_gates:
                    if gi["gate_idx"] == result.gate_idx:
                        continue
                    GateKeypointProjector.draw_keypoints(
                        result.image_annotated, gi["pixels_2d"], gi["visible"],
                        gi["gate_idx"], inner_color=(0, 200, 200),
                        outer_color=(200, 200, 0), radius=4, thickness=1,
                    )
            PILImage.fromarray(result.image_annotated.astype(np.uint8)).save(
                os.path.join(dirs["annotated"], fname)
            )

        if args.format in ("coco", "both"):
            coco_images.append({
                "id": frame_id,
                "file_name": fname,
                "width": cam_w,
                "height": cam_h,
            })

            ann = projector.to_coco_annotation(result, image_id=frame_id, ann_id=ann_id)
            coco_annotations.append(ann)
            ann_id += 1

            if args.all_gates:
                for gi in result.all_gates:
                    if gi["gate_idx"] == result.gate_idx:
                        continue
                    if not gi["visible"].any():
                        continue
                    sub_result = type(result)(
                        pixels_2d=gi["pixels_2d"],
                        visible=gi["visible"],
                        keypoints_cam=np.zeros((8, 3)),
                        depth=np.zeros(8),
                        gate_idx=gi["gate_idx"],
                        bbox_xyxy=gi["bbox_xyxy"],
                    )
                    ann = projector.to_coco_annotation(sub_result, image_id=frame_id, ann_id=ann_id)
                    coco_annotations.append(ann)
                    ann_id += 1

        if args.format in ("yolo", "both"):
            lines = []
            line = projector.to_yolo_keypoint_line(result)
            if line:
                lines.append(line)
            if args.all_gates:
                for gi in result.all_gates:
                    if gi["gate_idx"] == result.gate_idx:
                        continue
                    sub_result = type(result)(
                        pixels_2d=gi["pixels_2d"],
                        visible=gi["visible"],
                        keypoints_cam=np.zeros((8, 3)),
                        depth=np.zeros(8),
                        gate_idx=gi["gate_idx"],
                        bbox_xyxy=gi["bbox_xyxy"],
                    )
                    line = projector.to_yolo_keypoint_line(sub_result)
                    if line:
                        lines.append(line)
            txt_name = f"{frame_id:06d}.txt"
            with open(os.path.join(dirs["labels"], txt_name), "w") as f:
                f.write("\n".join(lines) + "\n" if lines else "")

        frame_id += 1
        if frame_id % 100 == 0:
            elapsed = time.monotonic() - t0
            fps = frame_id / elapsed
            eta = (args.num_frames - frame_id) / fps if fps > 0 else 0
            print(f"    [{frame_id}/{args.num_frames}]  {fps:.1f} fps  ETA {eta:.0f}s")

        done = (terminated is True) or (hasattr(terminated, "any") and terminated.any())
        trunc = (truncated is True) or (hasattr(truncated, "any") and truncated.any())
        if done or trunc:
            obs, _ = env.reset()

    elapsed = time.monotonic() - t0
    print(f"\n  Captured {frame_id} frames in {elapsed:.1f}s ({frame_id/elapsed:.1f} fps)")

    if args.format in ("coco", "both"):
        coco_dataset = {
            "info": {
                "description": "Gate detection training data from Isaac Sim",
                "version": "1.0",
                "year": datetime.datetime.now().year,
                "date_created": datetime.datetime.now().isoformat(),
            },
            "categories": [{
                "id": 1,
                "name": "gate",
                "supercategory": "obstacle",
                "keypoints": KEYPOINT_NAMES,
                "skeleton": SKELETON,
            }],
            "images": coco_images,
            "annotations": coco_annotations,
        }
        coco_path = os.path.join(args.output_dir, "annotations.json")
        with open(coco_path, "w") as f:
            json.dump(coco_dataset, f, indent=2)
        print(f"  COCO annotations: {coco_path}  ({len(coco_annotations)} annotations)")

    if args.format in ("yolo", "both"):
        ds_yaml = {
            "path": os.path.abspath(args.output_dir),
            "train": "images",
            "val": "images",
            "kpt_shape": [8, 3],
            "names": {0: "gate"},
        }
        yaml_path = os.path.join(args.output_dir, "dataset.yaml")
        import yaml
        with open(yaml_path, "w") as f:
            yaml.dump(ds_yaml, f, default_flow_style=False)
        print(f"  YOLO dataset descriptor: {yaml_path}")

    metadata = {
        "task": args.task,
        "num_frames": frame_id,
        "format": args.format,
        "policy": args.policy,
        "checkpoint": args.checkpoint,
        "camera_resolution": [cam_w, cam_h],
        "hfov_deg": args.hfov,
        "all_gates": args.all_gates,
        "skip_frames": args.skip_frames,
        "elapsed_s": elapsed,
        "date": datetime.datetime.now().isoformat(),
    }
    meta_path = os.path.join(args.output_dir, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  Metadata: {meta_path}")

    env.close()
    simulation_app.close()
    print("\n  Done.\n")


if __name__ == "__main__":
    main()
