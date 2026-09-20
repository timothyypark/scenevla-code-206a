# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Evaluate a trained skrl RL agent in the IsaacSim environment.

Loads a checkpoint produced by the training script and runs the policy in
evaluation mode.  Supports video recording, real-time playback, CSV metric
logging, and multiple ML frameworks / RL algorithms.

Usage::

    python drone_racer/training/skrl/play.py --task <TASK> --checkpoint <PATH> [OPTIONS]

    # Record a video of 200 steps
    python drone_racer/training/skrl/play.py --task Isaac-Drone-Racer-Q1-106B-v7 --checkpoint best.pt --video

    # Log metrics for 5 episodes
    python drone_racer/training/skrl/play.py --task Isaac-Drone-Racer-Q1-106B-v7 --num_envs 1 --log 5
"""

import argparse
import json

from isaaclab.app import AppLauncher
from drone_racer.utils.launcher_cli import add_isaac_launcher_args

parser = argparse.ArgumentParser(description="Play a checkpoint of an RL agent from skrl.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument(
    "--ml_framework",
    type=str,
    default="torch",
    choices=["torch", "jax", "jax-numpy"],
    help="The ML framework used for training the skrl agent.",
)
parser.add_argument(
    "--algorithm",
    type=str,
    default="PPO",
    choices=["AMP", "PPO", "IPPO", "MAPPO"],
    help="The RL algorithm used for training the skrl agent.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument(
    "--renderer",
    type=str,
    default="RayTracedLighting",
    choices=["RayTracedLighting", "PathTracing"],
    help="Renderer to use.",
)
parser.add_argument("--log", type=int, default=None, help="Log the observations and metrics.")
parser.add_argument("--save_cam", type=str, default=None, help="Save drone POV camera data to this directory.")
parser.add_argument("--flag_keypoints", action="store_true", default=False, help="Draw detected gate keypoints on saved frames.")

add_isaac_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os
import time

import cv2
import gymnasium as gym
import numpy as np
import skrl
import torch
from packaging import version

from drone_racer.utils import SKRL_MIN_VERSION

if version.parse(skrl.__version__) < version.parse(SKRL_MIN_VERSION):
    skrl.logger.error(
        f"Unsupported skrl version: {skrl.__version__}. "
        f"Install supported version using 'pip install skrl>={SKRL_MIN_VERSION}'"
    )
    exit()

if args_cli.ml_framework.startswith("torch"):
    # Runner106B resolves the custom 106B LayerNorm model classes and falls
    # back to stock skrl behaviour for standard configs.
    from drone_racer.training.skrl.runner_106b import Runner106B as Runner
elif args_cli.ml_framework.startswith("jax"):
    from skrl.utils.runner.jax import Runner

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.dict import print_dict
from isaaclab.utils.math import matrix_from_quat
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab_rl.skrl import SkrlVecEnvWrapper
from isaaclab_tasks.utils import (
    get_checkpoint_path,
    load_cfg_from_registry,
    parse_env_cfg,
)

import drone_racer  # noqa: F401
from drone_racer.utils.logger import CSVLogger

algorithm = args_cli.algorithm.lower()

save_rel_pos = {}
save_pos_path = "save_rel_pos.json"


def main():
    """Load a trained skrl checkpoint and run the agent in evaluation mode.

    The function resolves the checkpoint path (explicit, pretrained, or
    latest from the log directory), creates the Gymnasium environment,
    wraps it for skrl, and enters the simulation loop.

    Raises:
        ValueError: If ``--log`` is used with ``--num_envs > 1``.
    """
    if args_cli.ml_framework.startswith("jax"):
        skrl.config.jax.backend = "jax" if args_cli.ml_framework == "jax" else "numpy"

    if args_cli.log and args_cli.num_envs > 1:
        raise ValueError("Logging is only supported for a single agent. Set --num_envs to 1.")

    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    try:
        experiment_cfg = load_cfg_from_registry(args_cli.task, f"skrl_{algorithm}_cfg_entry_point")
    except ValueError:
        experiment_cfg = load_cfg_from_registry(args_cli.task, "skrl_cfg_entry_point")

    log_root_path = os.path.join("logs", "skrl", experiment_cfg["agent"]["experiment"]["directory"])
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("skrl", args_cli.task)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = os.path.abspath(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(
            log_root_path, run_dir=f".*_{algorithm}_{args_cli.ml_framework}", other_dirs=["checkpoints"]
        )
    log_dir = os.path.dirname(os.path.dirname(resume_path))

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if isinstance(env.unwrapped, DirectMARLEnv) and algorithm in ["ppo"]:
        env = multi_agent_to_single_agent(env)

    try:
        dt = env.step_dt
    except AttributeError:
        dt = env.unwrapped.step_dt

    if args_cli.log:
        logger = CSVLogger(log_dir)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = SkrlVecEnvWrapper(env, ml_framework=args_cli.ml_framework)

    track = env.scene["track"]
    GATE_OPENING_Z = 1.35
    print("Num tracks: ", track.num_objects)

    _seg_info_printed = False

    def compute_gate_mask(seg_raw, seg_info):
        nonlocal _seg_info_printed
        if not _seg_info_printed:
            print("[SEG DEBUG] seg_info:", seg_info)
            _seg_info_printed = True
        gate_rgba = set()
        for k, v in seg_info.items():
            is_gate = (isinstance(v, dict) and (v.get("class") == "gate" or v.get("data") == "gate")) \
                      or (isinstance(v, str) and v == "gate")
            if is_gate:
                gate_rgba.add(k)
        mask = torch.zeros(seg_raw.shape[:2], dtype=torch.bool)
        for rgba in gate_rgba:
            color = torch.tensor(list(rgba)[:4], dtype=seg_raw.dtype)
            mask |= (seg_raw == color).all(dim=-1)
        return mask

    def detect_gate_corners_from_mask(mask_np, gate_center_uv=None, gate_depth=None, gate_size=1.50):
        H, W = mask_np.shape
        contours, hierarchy = cv2.findContours(mask_np, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None or len(contours) == 0:
            return [], None
        inner = [contours[i] for i, h in enumerate(hierarchy[0]) if h[3] >= 0]
        if not inner:
            return [], None

        def contour_centroid(c):
            M = cv2.moments(c)
            if M["m00"] == 0:
                return np.array([W / 2, H / 2])
            return np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])

        if gate_center_uv is not None:
            if gate_depth is not None and gate_depth > 0.1:
                fu = float(K[0, 0]) if K is not None else 1148.0
                expected_px_w = fu * gate_size / gate_depth
                expected_area = expected_px_w ** 2
            else:
                expected_px_w = None
                expected_area = None

            def score(c):
                cen = contour_centroid(c)
                dist = np.linalg.norm(cen - gate_center_uv)
                if expected_area is not None:
                    area = cv2.contourArea(c)
                    area_ratio = max(area, 1) / max(expected_area, 1)
                    area_penalty = abs(np.log(area_ratio)) * expected_px_w
                else:
                    area_penalty = 0.0
                return dist + area_penalty

            hole = min(inner, key=score)
        else:
            hole = max(inner, key=cv2.contourArea)

        border = 2

        def contour_to_corners(c):
            if cv2.contourArea(c) < 100:
                return None
            pts = c.reshape(-1, 2).astype(np.float32)
            if not (
                (pts[:, 0] > border).all() and (pts[:, 0] < W - border).all() and
                (pts[:, 1] > border).all() and (pts[:, 1] < H - border).all()
            ):
                return None
            peri = cv2.arcLength(c, True)
            for eps in [0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.20]:
                approx = cv2.approxPolyDP(c, eps * peri, True)
                if len(approx) == 4:
                    corners = approx.reshape(4, 2).astype(np.float32)
                    sums  = corners[:, 0] + corners[:, 1]
                    diffs = corners[:, 0] - corners[:, 1]
                    return np.array([
                        corners[np.argmin(sums)],
                        corners[np.argmax(diffs)],
                        corners[np.argmax(sums)],
                        corners[np.argmin(diffs)],
                    ], dtype=np.float32)
            return None

        all_corners = [c for c in (contour_to_corners(c) for c in inner) if c is not None]
        selected_corners = contour_to_corners(hole)
        return all_corners, selected_corners

    def solve_pnp_from_corners(corners_np, K_np, gate_size=1.50):
        h = gate_size / 2
        obj_pts = np.array([[-h,  h, 0],
                            [ h,  h, 0],
                            [ h, -h, 0],
                            [-h, -h, 0]], dtype=np.float32).reshape(4, 1, 3)
        img_pts = corners_np.reshape(4, 1, 2).astype(np.float32)
        success, rvec, tvec = cv2.solvePnP(
            obj_pts, img_pts, K_np, np.zeros((4, 1), dtype=np.float32),
            flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if not success:
            return None, None
        R, _ = cv2.Rodrigues(rvec)
        yaw   = np.arctan2(R[1, 0], R[0, 0])
        pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
        roll  = np.arctan2(R[2, 1], R[2, 2])
        return tvec.flatten(), np.array([roll, pitch, yaw], dtype=np.float64)

    def expand_canvas(img, corners):
        H, W = img.shape[:2]
        min_u = int(np.floor(corners[:, 0].min()))
        min_v = int(np.floor(corners[:, 1].min()))
        max_u = int(np.ceil(corners[:, 0].max()))
        max_v = int(np.ceil(corners[:, 1].max()))
        pad_l = min(max(-min_u, 0), W)
        pad_t = min(max(-min_v, 0), H)
        pad_r = min(max(max_u - W, 0), W)
        pad_b = min(max(max_v - H, 0), H)
        if pad_l == pad_t == pad_r == pad_b == 0:
            return img, (0, 0)
        padded = cv2.copyMakeBorder(img, pad_t, pad_b, pad_l, pad_r,
                                    cv2.BORDER_CONSTANT, value=(0, 0, 0))
        return padded, (pad_l, pad_t)

    has_camera = "tiled_camera" in env.scene.sensors
    has_imu = "imu" in env.scene.sensors

    K = env.scene["tiled_camera"].data.intrinsic_matrices[0] if has_camera else None

    experiment_cfg["trainer"]["close_environment_at_exit"] = False
    experiment_cfg["agent"]["experiment"]["write_interval"] = 0  # don't log to TensorBoard
    experiment_cfg["agent"]["experiment"]["checkpoint_interval"] = 0  # don't generate checkpoints
    runner = Runner(env, experiment_cfg)

    print(f"[INFO] Loading model checkpoint from: {resume_path}")
    runner.agent.load(resume_path)
    runner.agent.set_running_mode("eval")

    obs, _ = env.reset()
    timestep = 0
    num_episode = 0
    frame_count = 0
    while simulation_app.is_running():
        start_time = time.time()

        with torch.inference_mode():
            outputs = runner.agent.act(obs, timestep=0, timesteps=0)
            if hasattr(env, "possible_agents"):
                actions = {a: outputs[-1][a].get("mean_actions", outputs[0][a]) for a in env.possible_agents}
            else:
                actions = outputs[-1].get("mean_actions", outputs[0])
            obs, rew, terminated, truncated, info = env.step(actions)

        if args_cli.save_cam and has_camera:
            camera_data = env.scene["tiled_camera"].data.output["rgb"].detach().cpu().numpy().squeeze()
            seg_raw = env.scene["tiled_camera"].data.output["semantic_segmentation"][0].detach().cpu()
            _raw_info = env.scene["tiled_camera"].data.info["semantic_segmentation"]
            _id_to_labels = _raw_info.get("idToLabels", _raw_info) if isinstance(_raw_info, dict) else {}
            seg_info = {tuple(int(x) for x in str(k).strip("()").split(",")): v for k, v in _id_to_labels.items()}
        else:
            camera_data = None
            seg_raw = None
            seg_info = None

        cmd = env.command_manager.get_term("target")
        robot = env.scene["robot"]
        p_wb = robot.data.root_pos_w[0:1]
        q_wb = robot.data.root_quat_w[0:1]

        if has_camera:
            cam = env.scene["tiled_camera"]
            p_wc = cam.data.pos_w[0]
            R_wc = matrix_from_quat(cam.data.quat_w_ros[0])
            R_cw = R_wc.transpose(-1, -2)
            t_cw = -R_cw @ p_wc
        else:
            cam = None
            R_cw = matrix_from_quat(q_wb[0])
            t_cw = -R_cw @ p_wb[0]

        next_gate = cmd.next_gate_idx[0].item()
        next_gate_base_w = track.data.object_pos_w[0, next_gate]
        next_gate_opening_w = next_gate_base_w.clone()
        next_gate_opening_w[2] += GATE_OPENING_Z

        diff_w = next_gate_opening_w - p_wb[0]
        gate_pos_rel = R_cw @ diff_w

        gate_uv = None
        gate_in_cam = None
        if has_camera:
            gate_from_cam = next_gate_opening_w - cam.data.pos_w[0]
            gate_in_cam = R_cw @ gate_from_cam
            if gate_in_cam[2] > 0:
                uvw = K @ gate_in_cam
                gate_uv = (uvw[:2] / uvw[2]).cpu().numpy()

        if seg_raw is not None and seg_info is not None:
            gate_mask = compute_gate_mask(seg_raw, seg_info)
            gate_area = gate_mask.float().mean().item()
            mask_np = gate_mask.numpy().astype(np.uint8) * 255
            gate_depth = gate_in_cam[2].item() if gate_in_cam is not None else None
            all_gate_corners, selected_corners = detect_gate_corners_from_mask(
                mask_np, gate_center_uv=gate_uv, gate_depth=gate_depth
            )
            K_np = K.cpu().numpy().astype(np.float32)
            if selected_corners is not None:
                pnp_pos, pnp_rpy = solve_pnp_from_corners(selected_corners, K_np)
            else:
                pnp_pos, pnp_rpy = None, None
        else:
            gate_mask = None
            gate_area = 0.0
            all_gate_corners = []
            selected_corners = None
            pnp_pos, pnp_rpy = None, None

        ng_data = {
            "frame_count": frame_count,
            "next_gate": next_gate,
            "pos": gate_pos_rel.cpu().numpy().tolist(),
            "gate_mask_area": gate_area,
            "n_detected_gates": len(all_gate_corners),
            "all_gate_corners": [c.tolist() for c in all_gate_corners],
            "selected_corners": selected_corners.tolist() if selected_corners is not None else None,
            "pnp_pos": pnp_pos.tolist() if pnp_pos is not None else None,
            "pnp_rpy": pnp_rpy.tolist() if pnp_rpy is not None else None,
        }
        save_rel_pos[frame_count] = ng_data
        frame_count += 1

        if args_cli.save_cam and has_camera:
            scene_name = getattr(env_cfg, "scene_bg", "default").split("_")[0]
            camera_out_dir = f"{args_cli.save_cam}/{args_cli.task}/{scene_name}"
            os.makedirs(camera_out_dir, exist_ok=True)
            frame_filename = os.path.join(camera_out_dir, f"frame_{frame_count}.png")

            if camera_data.shape[2] == 4:
                out = cv2.cvtColor(camera_data, cv2.COLOR_RGBA2BGR)
            else:
                out = cv2.cvtColor(camera_data, cv2.COLOR_RGB2BGR)
            if out.dtype != np.uint8:
                out = np.clip(out, 0, 255).astype(np.uint8)
            out = out.copy()

            if args_cli.flag_keypoints:
                for c in all_gate_corners:
                    pts_int = c.astype(np.int32).reshape((-1, 1, 2))
                    cv2.polylines(out, [pts_int], isClosed=True, color=(160, 160, 160), thickness=1)
                if selected_corners is not None:
                    pts_int = selected_corners.astype(np.int32).reshape((-1, 1, 2))
                    cv2.polylines(out, [pts_int], isClosed=True, color=(255, 255, 255), thickness=2)
                    corner_colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]
                    for i, (u, v) in enumerate(selected_corners):
                        cv2.circle(out, (int(round(u)), int(round(v))), 12, corner_colors[i], -1)

            cv2.imwrite(frame_filename, out)

            if gate_mask is not None:
                mask_filename = os.path.join(camera_out_dir, f"mask_{frame_count}.png")
                cv2.imwrite(mask_filename, gate_mask.numpy().astype(np.uint8) * 255)

            dir_save_pos_path = os.path.join(camera_out_dir, save_pos_path)
            with open(dir_save_pos_path, "w") as f:
                json.dump(save_rel_pos, f, indent=4)

        if args_cli.video:
            timestep += 1
            # exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

        if args_cli.log:
            if truncated or terminated:
                num_episode += 1
                logger.save()
                if num_episode >= args_cli.log:
                    break
            logger.log(info["metrics"])

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
