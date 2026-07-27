# Looking at the track

Training is headless by necessity: 4096 environments times 17 gates is far
more geometry than a viewport can carry, which is why `tracks/q2_16gate.yaml`
points at the lean gate (`assets/gate/grand_prix_gate.usda`, four cubes) and
not the skinned one. `scripts/view_track.py` is the other half of that trade —
one environment, the textured AI-GP gate, and a camera you can watch — and it
exists to answer questions the training logs cannot:

- Is the reconstructed layout actually the course we fly?
- Do the gate headings point the way the racing line goes through them?
- Does the demonstrated r003 rail thread every opening, or clip frames?
- Does the AI-GP skin read as orange under the scene's lighting?

## The three ways to see it

| Mode | Command | Where to look | Needs |
| --- | --- | --- | --- |
| MJPEG | `make view-track` | `http://localhost:8082/` | nothing beyond a working RTX/Vulkan stack |
| WebRTC | `make view-track-webrtc` | `http://localhost:8211/streaming/webrtc-client` | UDP 47998-48000, 49100 reachable |
| noVNC desktop | `make docker-viz-up` | `http://localhost:6080/vnc.html` | container only; see the caveat below |

MJPEG is the default because it assumes the least. Kit renders offscreen into
a `Camera` sensor, the script JPEG-encodes each frame and serves it as
`multipart/x-mixed-replace`; there is no window and no presentation path to go
wrong. WebRTC gives you an interactive viewport instead of a fixed camera path,
at the cost of needing its UDP ports.

## The DISPLAY rule, which is backwards between host and container

This is the one thing worth reading twice, because the same variable has
opposite requirements on the two sides.

**On the host, `DISPLAY` must be unset.** This box runs an Xvfb on `:20` with
llvmpipe. If Kit sees it, it takes the GLX path and dies at startup:

    X Error of failed request:  GLXBadFBConfig
    Major opcode of failed request:  150 (GLX)

so `make view-track` launches with `env -u DISPLAY`. The host's real driver
handles Vulkan without any X connection.

**In the container, `DISPLAY` must be set.** With the snap-docker GPU wiring
(raw `/dev/nvidia*`, host driver libraries bind-mounted) the NVIDIA Vulkan ICD
will not create an instance at all unless `DISPLAY` resolves to a live X
server:

    DISPLAY unset   ->  vkCreateInstance failed with ERROR_INCOMPATIBLE_DRIVER
    DISPLAY=:99     ->  deviceName = NVIDIA RTX A6000

This is why the training image was state-only: that error was read as a broken
driver mount, and it was not. Devices, `/proc/driver/nvidia`, the ICD json,
glibc, the Vulkan loader version and all 64 host `libnvidia-*` libraries are
identical to the `aigp-q2-sim` container, which always rendered fine — because
Wine brings up an Xvfb and sets `DISPLAY`. So the noVNC stack in
`viz_entrypoint.sh` is not a convenience: **Xvfb is what makes RTX work in the
container**, and noVNC on 6080 is the free by-product.

Xvfb satisfies the ICD's check but cannot *present* an RTX swapchain to
itself, so pixels still leave over MJPEG or WebRTC. Use the noVNC desktop for
X tooling, not for the viewport.

To re-diagnose if this ever regresses:

    VK_LOADER_DEBUG=all vulkaninfo --summary 2>&1 | grep -i icd

## What is in the picture

- **17 gates**, skinned with `assets/gate/aigp_gate.usda` — the AI-GP orange
  face mined from real Q2 footage (`q2pilot/mine_gate_skin.py` rectifies 334
  detected gate views by homography and median-composites them).
- **The rail**, drawn as a line of blue beads: the r003 flight that cleared all
  16 crossings in the official simulator, reconstructed in
  `drone_racer/tracks/r003_rail.json`.
- **Gate order**, as gold beads above each top bar — gate *i* wears *i+1* of
  them, so the flight order is countable from a still frame without labels.
- **Station 22**, the signage slab modeled in the gate1 to gate2 corridor.

Two camera paths:

    make view-track VIEW_MODE=orbit        # whole course, auto-framed
    make view-track VIEW_MODE=tour         # chase cam behind a ghost drone
                                           # flying the rail, gates in race order

In `tour` the drone is moved kinematically along the rail. That is deliberate:
this script shows the course and the demonstrated line. Whether the Isaac plant
can *fly* that line is a different question, answered by
`scripts/tape_replay_isaac.py` and tuned by `scripts/tune_plant_to_bc.py`.

Useful flags: `--speed` (tour playback rate), `--fov` (focal length, mm),
`--fit` (orbit framing margin), `--res 1920x1080`, `--no-markers`,
`--gate-usd assets/gate/grand_prix_gate.usda` to see the lean training gate.

## In Docker

`docker/docker-compose.viz.yaml` builds a thin layer on the training image
(`docker/Dockerfile.viz`) that adds Xvfb, x11vnc, noVNC and websockify, and
runs the viewer through `docker/viz_entrypoint.sh`.

    docker compose -f docker/docker-compose.isaac.yaml build isaac-lab   # base
    make docker-viz-build
    make docker-viz-up                       # MJPEG 8082 + noVNC 6080
    VIEW_MODE=webrtc make docker-viz-up      # interactive viewport

GPU wiring is the snap-docker recipe that the `aigp-q2-sim` container already
proves on this box: `runtime: runc`, raw `/dev/nvidia*` devices, the host
driver libraries bind-mounted at `/host_usr_lib`, and a Vulkan ICD pointing
into that mount. The NVIDIA container toolkit hook cannot be used here because
it fails on `nvidia-cuda-mps-control` under snap's dockerd.

### If Kit dies at startup in the container

`ERROR_INCOMPATIBLE_DRIVER` at `vkCreateInstance`, in likelihood order:

1. **No X server / `DISPLAY` unset** — see the section above. This is the one
   that actually bit us. `viz_entrypoint.sh` starts Xvfb and exports
   `DISPLAY`, and prints the `deviceName` Vulkan reports so a regression is
   visible in the first three lines of the log.
2. **The driver bind-mount is empty.** Under snap dockerd the host root
   appears at `/var/lib/snapd/hostfs`, so the mount source must be
   `/var/lib/snapd/hostfs/usr/lib/x86_64-linux-gnu` — not `/usr/lib/...`.
   `viz_entrypoint.sh` checks this at boot and warns.
3. **The ICD's `api_version` drifted from the host driver.** Copy the host's
   `/usr/share/vulkan/icd.d/nvidia_icd.json` into `docker/host_vulkan/` and
   rewrite `library_path` to `/host_usr_lib/libGLX_nvidia.so.0`. (The file
   there matches driver 580.173.02 / Vulkan 1.4.312.) Note this was *not* the
   cause here — the mismatched 1.3.312 copy worked fine once `DISPLAY` was
   set.

Note that the RTX renderer failing in-container does not affect training: PhysX
runs on CUDA and state-based policies never touch the renderer. It only blocks
in-container camera, vision and viewing work.

## Cost

The first launch compiles the RTX shader pipeline and takes a few minutes
before the first frame; afterwards the cache in `~/.cache` / the
`docker_isaac-kit-cache` volume makes it about a minute. At 1280x720 the orbit
runs around 7 fps, which is a rendering cost, not a simulation one — the
physics step is unchanged.
