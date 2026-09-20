"""Look at the Q2 track: every gate, the racing line, the AI-GP gate skin.

Training runs headless with the lean gate because 4096 envs x 17 skinned gates
is ~600k prims and the scene never finishes building. This script is the other
half: ONE env, the skinned gate, and a camera you can actually watch -- to
confirm the reconstructed layout is the course we fly, that gate poses and
headings are right, and that the demonstrated rail threads every opening.

Three ways to see it, in order of how little they assume about the display:

    --mjpeg 8082    render offscreen, serve frames at http://<host>:8082/
                    (no X server, no VNC; the mode that survives docker)
    --livestream 2  Isaac's WebRTC client, interactive camera
    --gui           a real Kit window (needs a GPU-backed X display)

and two things to look at:

    --mode tour     a ghost drone flies the recorded r003 rail with a chase
                    camera, so the gates arrive in race order
    --mode orbit    a wide circle around the whole course

    ./vendor/env_isaaclab5/bin/python drone_racer/viz/view_track.py --mjpeg 8082
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher

_HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("--task", default="Isaac-Drone-Racer-Q2-16gate-Play-v8")
parser.add_argument("--seed", type=int, default=31)
parser.add_argument(
    "--output-dir", type=Path, help="Save the latest rendered frame for inspection"
)
parser.add_argument("--rail", default="maps/q2_msam_rail.json")
parser.add_argument(
    "--gate-usd",
    default="maps/assets/gate/aigp_gate.usda",
    help="skinned AI-GP gate by default; pass "
    "maps/assets/gate/grand_prix_gate.usda for the lean one",
)
parser.add_argument("--mode", default="tour", choices=("tour", "orbit", "still"))
parser.add_argument(
    "--orbit-elevation",
    type=float,
    default=22.0,
    help="Use 65 degrees to look over the scene-randomization walls",
)
parser.add_argument(
    "--mjpeg", type=int, default=0, help="serve rendered frames on this port (0 = off)"
)
parser.add_argument("--res", default="1280x720")
parser.add_argument("--gui", action="store_true", help="open a Kit window")
parser.add_argument("--speed", type=float, default=1.0, help="tour playback rate")
parser.add_argument("--loop", action="store_true", default=True)
parser.add_argument("--fov", type=float, default=18.0, help="camera focal length (mm)")
parser.add_argument(
    "--no-markers", action="store_true", help="skip the rail beads and gate-order beads"
)
parser.add_argument(
    "--fit",
    type=float,
    default=0.75,
    help="orbit framing margin; the bounding sphere is a loose "
    "fit for a course seen at an angle, so <1 fills the "
    "frame without clipping in practice",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.num_envs = 1
args_cli.headless = not args_cli.gui
if args_cli.mjpeg:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import http.server
import json
import socketserver
import threading
import time

import gymnasium as gym
import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sensors import CameraCfg
from isaaclab_tasks.utils import parse_env_cfg

import drone_racer  # noqa: F401

W, H = (int(v) for v in args_cli.res.lower().split("x"))

# ---------------------------------------------------------------- scene cfg
env_cfg: Any = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
env_cfg.seed = args_cli.seed

gate_usd = args_cli.gate_usd
if not os.path.isabs(gate_usd):
    gate_usd = os.path.join(_HERE, gate_usd)
n_gates = 0
for obj in env_cfg.scene.track.rigid_objects.values():
    obj.spawn.usd_path = gate_usd
    n_gates += 1
print(f"[view] {n_gates} gates skinned with {os.path.basename(gate_usd)}")

# The training scene is lit by a flat grey dome, which is the right choice for
# a policy and the wrong one for a human: everything reads as the same white.
# Add a sun so the gates cast shadows and depth is legible.
from isaaclab.assets import AssetBaseCfg

# The default ground plane is 100 m square; this course is ~200 m long and
# runs off the edge of it, which reads as the track floating in space.
env_cfg.scene.ground.spawn.size = (1000.0, 1000.0)
env_cfg.scene.ground.spawn.color = (0.16, 0.17, 0.20)
light = getattr(env_cfg.scene, "dome_light", None) or env_cfg.scene.light
light.spawn.intensity = 1200.0
light.spawn.color = (0.62, 0.70, 0.85)
env_cfg.scene.sun = AssetBaseCfg(
    prim_path="/World/Sun",
    spawn=sim_utils.DistantLightCfg(
        intensity=2600.0, angle=1.2, color=(1.0, 0.96, 0.88)
    ),
    init_state=AssetBaseCfg.InitialStateCfg(rot=(0.87, 0.36, 0.30, 0.12)),
)

if args_cli.mjpeg:
    # A free camera the script drives by hand. Sitting under /World (not the
    # env namespace) keeps it out of the robot's articulation.
    env_cfg.scene.viewcam = CameraCfg(
        prim_path="/World/ViewCam",
        update_period=0.0,
        height=H,
        width=W,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=args_cli.fov,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 2000.0),
        ),
    )

env = gym.make(args_cli.task, cfg=env_cfg)
env.reset()
u = env.unwrapped
assert isinstance(u, ManagerBasedRLEnv)
dev = u.device
dt = u.step_dt
robot = u.scene["robot"]
cam = u.scene["viewcam"] if args_cli.mjpeg else None

# ---------------------------------------------------------------- the rail
rail_path = args_cli.rail
if not os.path.isabs(rail_path):
    rail_path = os.path.join(_HERE, rail_path)
rail = json.loads(Path(rail_path).read_text())
r_tau = np.asarray(rail["tau"], float)
r_p = np.asarray(rail["p_enu"], float)
r_q = np.asarray(rail["quat_wxyz"], float)
tau0, tau1 = float(r_tau[0]), float(r_tau[-1])

gate_p = np.array(
    [o.init_state.pos for o in env_cfg.scene.track.rigid_objects.values()]
)
# Frame the gates AND the line between them, in the middle of their extent
# rather than at the mean gate -- the Q2 layout is lopsided and the mean sits
# well off the course's centre.
extent = np.vstack([gate_p, r_p])
lo, hi = extent.min(axis=0), extent.max(axis=0)
centre = 0.5 * (lo + hi)
radius = float(np.linalg.norm(extent - centre, axis=1).max())
span = float(np.linalg.norm(hi[:2] - lo[:2]))
print(
    f"[view] course spans {span:.0f} m (bounding radius {radius:.0f} m), "
    f"centred at ({centre[0]:.1f}, {centre[1]:.1f}, {centre[2]:.1f})"
)
print(f"[view] rail {tau1 - tau0:.1f} s, {len(r_tau)} samples")

# Orbit distance that actually fits the course: the vertical field of view is
# the binding one on a 16:9 frame, so solve against that.
_h_aperture = 20.955
_v_aperture = _h_aperture * H / W
_fov = 2.0 * np.arctan(min(_h_aperture, _v_aperture) / (2.0 * args_cli.fov))
orbit_r = args_cli.fit * radius / np.tan(_fov / 2.0)
print(f"[view] orbit at {orbit_r:.0f} m (fov {np.degrees(_fov):.0f} deg)")

# The racing line and the gate order, as real prims. The debug-draw extension
# would be cheaper but it is a viewport overlay -- it does not reliably land in
# an offscreen render product, which is the only thing we look at here.
if not args_cli.no_markers:
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

    # Beads sized for the camera that will see them: from the orbit distance
    # a thin line vanishes, but the same bead flown past at chase range fills
    # the frame and hides the gate you are trying to look at.
    bead_r = 0.10 if args_cli.mode == "tour" else 0.25
    rail_markers = VisualizationMarkers(
        VisualizationMarkersCfg(
            prim_path="/World/RailLine",
            markers={
                "p": sim_utils.SphereCfg(
                    radius=bead_r,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.05, 0.65, 1.0), emissive_color=(0.02, 0.3, 0.6)
                    ),
                )
            },
        )
    )
    step = max(1, len(r_p) // 400)
    pts = torch.tensor(r_p[::step], dtype=torch.float32, device=dev)
    rail_markers.visualize(translations=pts)

    # Gate i carries a stack of i+1 beads above its top bar, so the flight
    # order is countable straight off a still frame.
    beads = []
    for i, p in enumerate(gate_p):
        for k in range(i + 1):
            beads.append([p[0], p[1], p[2] + 3.0 + 0.55 * k])
    order_markers = VisualizationMarkers(
        VisualizationMarkersCfg(
            prim_path="/World/GateOrder",
            markers={
                "p": sim_utils.SphereCfg(
                    radius=0.9 * bead_r,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(1.0, 0.85, 0.1), emissive_color=(0.5, 0.4, 0.05)
                    ),
                )
            },
        )
    )
    order_markers.visualize(
        translations=torch.tensor(beads, dtype=torch.float32, device=dev)
    )
    print(f"[view] rail drawn as {len(pts)} beads; gate i wears i+1 order beads")


# ------------------------------------------------------------ mjpeg server
class _Frame:
    def __init__(self) -> None:
        self.buf: bytes | None = None
        self.lock = threading.Lock()
        self.seq = 0

    def put(self, jpg: bytes) -> None:
        with self.lock:
            self.buf, self.seq = jpg, self.seq + 1

    def get(self) -> bytes | None:
        with self.lock:
            return self.buf


FRAME = _Frame()
_PAGE = f"""<!doctype html><title>Isaac course preview</title>
<style>body{{margin:0;background:#111;color:#ccc;font:13px monospace}}
img{{width:100vw;height:auto;display:block}}p{{padding:6px}}</style>
<img src="/stream.mjpg"><p>{args_cli.task} &mdash; {n_gates} ordered targets.
Scene preview with a kinematic rail; no learned-policy performance claim. mode={args_cli.mode}</p>"""


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # quiet
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = _PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path != "/stream.mjpg":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
        self.end_headers()
        try:
            last = -1
            while True:
                if FRAME.seq == last:
                    time.sleep(0.005)
                    continue
                last = FRAME.seq
                jpg = FRAME.get()
                if jpg is None:
                    time.sleep(0.02)
                    continue
                self.wfile.write(
                    b"--f\r\nContent-Type: image/jpeg\r\n"
                    b"Content-Length: "
                    + str(len(jpg)).encode()
                    + b"\r\n\r\n"
                    + jpg
                    + b"\r\n"
                )
        except (BrokenPipeError, ConnectionResetError):
            pass


class _Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


if args_cli.mjpeg:
    srv = _Server(("0.0.0.0", args_cli.mjpeg), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[view] MJPEG at http://0.0.0.0:{args_cli.mjpeg}/  (open in a browser)")

_encode = None
try:
    import cv2

    def _encode(rgb: np.ndarray) -> bytes:
        ok, buf = cv2.imencode(
            ".jpg", rgb[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        )
        return buf.tobytes() if ok else b""
except ImportError:
    from io import BytesIO

    from PIL import Image

    def _encode(rgb: np.ndarray) -> bytes:
        b = BytesIO()
        Image.fromarray(rgb).save(b, format="JPEG", quality=80)
        return b.getvalue()


# ------------------------------------------------------------ camera paths
def _look_at(eye: np.ndarray, target: np.ndarray) -> None:
    assert cam is not None
    cam.set_world_poses_from_view(
        torch.tensor(eye, dtype=torch.float32, device=dev).unsqueeze(0),
        torch.tensor(target, dtype=torch.float32, device=dev).unsqueeze(0),
    )


def _rail_state(t: float) -> tuple[np.ndarray, np.ndarray]:
    p = np.array([np.interp(t, r_tau, r_p[:, k]) for k in range(3)])
    j = int(np.clip(np.searchsorted(r_tau, t), 0, len(r_tau) - 1))
    return p, r_q[j]


def _tour_camera(t: float, p: np.ndarray) -> None:
    ahead, _ = _rail_state(min(t + 0.6, tau1))
    fwd = ahead - p
    n = float(np.linalg.norm(fwd))
    fwd = fwd / n if n > 1e-3 else np.array([0.0, 1.0, 0.0])
    # Sit behind, above, and a little to the side: dead astern puts the rail
    # itself down the middle of the frame, over the gate being approached.
    left = np.array([-fwd[1], fwd[0], 0.0])
    n_l = float(np.linalg.norm(left))
    left = left / n_l if n_l > 1e-3 else np.array([1.0, 0.0, 0.0])
    eye = p - fwd * 7.0 + left * 2.5 + np.array([0.0, 0.0, 2.5])
    _look_at(eye, p + fwd * 6.0)


_ELEV = np.radians(args_cli.orbit_elevation)


def _orbit_eye(phase: float) -> np.ndarray:
    flat = orbit_r * np.cos(_ELEV)
    return centre + np.array(
        [flat * np.cos(phase), flat * np.sin(phase), orbit_r * np.sin(_ELEV)]
    )


def _orbit_camera(phase: float) -> None:
    _look_at(_orbit_eye(phase), centre)


# ------------------------------------------------------------------- drive
# The drone is flown kinematically along the rail: this is a look at the
# course and the demonstrated line, not a dynamics test (that is
# tape_replay_isaac.py).
origins = u.scene.env_origins
t = tau0
phase = 0.0
n_frames = 0
t_start = time.time()
print(f"[view] mode={args_cli.mode}; ctrl-C to stop", flush=True)
if args_cli.output_dir:
    args_cli.output_dir.mkdir(parents=True, exist_ok=True)
try:
    while simulation_app.is_running():
        if args_cli.mode == "tour":
            p, q = _rail_state(t)
            root = torch.zeros(1, 7, device=dev)
            root[0, :3] = torch.tensor(p, dtype=torch.float32, device=dev)
            root[0, :3] += origins[0]
            root[0, 3:] = torch.tensor(q, dtype=torch.float32, device=dev)
            robot.write_root_pose_to_sim(root)
            robot.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
            if cam is not None:
                _tour_camera(t, p)
            else:
                u.sim.set_camera_view(tuple(p + np.array([-8.0, -8.0, 3.0])), tuple(p))
            t += dt * args_cli.speed
            if t > tau1:
                t = tau0 if args_cli.loop else tau1
        elif args_cli.mode == "orbit":
            phase += 0.12 * dt
            if cam is not None:
                _orbit_camera(phase)
            else:
                u.sim.set_camera_view(tuple(_orbit_eye(phase)), tuple(centre))

        # This viewer is kinematic. Advance scene time and appearance events
        # without executing the task's actor, controller or reward managers.
        for _ in range(u.cfg.decimation):
            u.sim.step(render=False)
        u.scene.update(dt)
        if "interval" in u.event_manager.available_modes:
            u.event_manager.apply(mode="interval", dt=dt)
        u.sim.render()
        if cam is not None:
            rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy()
            encoded = _encode(np.ascontiguousarray(rgb.astype(np.uint8)))
            FRAME.put(encoded)
            n_frames += 1
            if args_cli.output_dir and (n_frames == 1 or n_frames % 100 == 0):
                (args_cli.output_dir / "latest.jpg").write_bytes(encoded)
            if n_frames % 200 == 0:
                fps = n_frames / max(time.time() - t_start, 1e-3)
                print(
                    f"[view] {n_frames} frames, {fps:.1f} fps, rail t={t - tau0:.1f}s",
                    flush=True,
                )
except KeyboardInterrupt:
    pass

env.close()
simulation_app.close()
