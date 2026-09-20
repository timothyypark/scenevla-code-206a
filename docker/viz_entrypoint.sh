#!/usr/bin/env bash
# Bring up the viewing surfaces, then run Isaac.
#
#   viz_entrypoint.sh mjpeg     track viewer, frames at  http://HOST:8082/
#   viz_entrypoint.sh webrtc    track viewer, Kit livestream (http://HOST:8211)
#   viz_entrypoint.sh shell     just the desktop + a shell
#   viz_entrypoint.sh -- CMD    desktop up, then run CMD under DISPLAY=:99
#
# The X desktop is not optional decoration -- it is what makes RTX work in
# here at all. With this GPU wiring (raw /dev/nvidia* under snap dockerd,
# host driver libraries bind-mounted) the NVIDIA Vulkan ICD refuses to create
# an instance unless DISPLAY points at a reachable X server:
#
#   DISPLAY unset  ->  vkCreateInstance: ERROR_INCOMPATIBLE_DRIVER
#   DISPLAY=:99    ->  deviceName = NVIDIA RTX A6000
#
# which is exactly the failure that made this image headless-training-only.
# So Xvfb comes up first, DISPLAY is exported into Kit, and noVNC on 6080 is
# the free by-product. Pixels still leave over HTTP (mjpeg) or WebRTC: the RTX
# viewport cannot PRESENT to a software X server, it just needs one to exist.
set -euo pipefail

VNC_DISPLAY="${VNC_DISPLAY:-:77}"
VNC_GEOMETRY="${VNC_GEOMETRY:-1920x1080x24}"
NOVNC_PORT="${NOVNC_PORT:-6080}"
MJPEG_PORT="${MJPEG_PORT:-8082}"
VIEW_MODE_ARGS="${VIEW_ARGS:---mode orbit}"
PY="${PY:-/opt/env_isaaclab5/bin/python}"
REPO="${REPO:-/workspace/isaac_drone_racer}"

export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp/runtime-isaac}"
mkdir -p "$XDG_RUNTIME_DIR" && chmod 700 "$XDG_RUNTIME_DIR" || true

start_desktop() {
    if [ "${NOVNC:-1}" != "1" ]; then
        echo "[viz] X/noVNC disabled (NOVNC=0) -- expect Vulkan to fail"
        return
    fi
    # This service runs with network_mode: host, and X's abstract unix sockets
    # live in the NETWORK namespace -- so a display number already in use by an
    # X server on the host collides in here ("Cannot establish any listening
    # sockets"). :77 stays clear of the host's :0 / :20 / :99.
    echo "[viz] Xvfb $VNC_DISPLAY $VNC_GEOMETRY"
    Xvfb "$VNC_DISPLAY" -screen 0 "$VNC_GEOMETRY" -nolisten tcp -noreset &
    for _ in $(seq 1 50); do
        DISPLAY="$VNC_DISPLAY" xdpyinfo >/dev/null 2>&1 && break
        sleep 0.2
    done
    if ! DISPLAY="$VNC_DISPLAY" xdpyinfo >/dev/null 2>&1; then
        echo "[viz] WARNING: no X server on $VNC_DISPLAY. Vulkan will fail with"
        echo "[viz]          ERROR_INCOMPATIBLE_DRIVER -- pick a free display"
        echo "[viz]          number with VNC_DISPLAY=:NN."
    fi
    x11vnc -display "$VNC_DISPLAY" -forever -shared -nopw -quiet \
           -rfbport 5900 -bg >/dev/null 2>&1 || true
    websockify --web=/usr/share/novnc "$NOVNC_PORT" localhost:5900 \
               >/tmp/novnc.log 2>&1 &
    echo "[viz] noVNC at http://<host>:${NOVNC_PORT}/vnc.html"
}

vulkan_check() {
    # The one failure that actually matters in a container: no usable ICD ->
    # ERROR_INCOMPATIBLE_DRIVER and every render mode dies at Kit startup.
    local icd="${VK_ICD_FILENAMES:-}"
    if [ -z "$icd" ] || [ ! -f "$icd" ]; then
        echo "[viz] WARNING: VK_ICD_FILENAMES unset or missing ($icd)"
        return
    fi
    local lib
    lib=$(sed -n 's/.*"library_path"[^"]*"\([^"]*\)".*/\1/p' "$icd")
    if [ -n "$lib" ] && [ ! -e "$lib" ]; then
        echo "[viz] WARNING: ICD names $lib which does not exist in this"
        echo "[viz]          container -- check the host driver bind-mount."
    else
        echo "[viz] Vulkan ICD $icd -> $lib"
    fi
}

start_desktop
export DISPLAY="$VNC_DISPLAY"
vulkan_check
if command -v vulkaninfo >/dev/null 2>&1; then
    dev=$(vulkaninfo --summary 2>/dev/null | grep -m1 -oE "deviceName *= .*" || true)
    echo "[viz] ${dev:-Vulkan reports NO DEVICE -- rendering will fail}"
fi
cd "$REPO"

mode="${1:-mjpeg}"
shift || true
case "$mode" in
  mjpeg)
    echo "[viz] track viewer, MJPEG at http://<host>:${MJPEG_PORT}/"
    exec "$PY" drone_racer/viz/view_track.py \
        --mjpeg "$MJPEG_PORT" $VIEW_MODE_ARGS "$@"
    ;;
  webrtc)
    echo "[viz] track viewer, WebRTC client at http://<host>:8211/streaming/webrtc-client"
    exec "$PY" drone_racer/viz/view_track.py \
        --livestream 2 $VIEW_MODE_ARGS "$@"
    ;;
  shell)
    echo "[viz] desktop up; sleeping"
    exec sleep infinity
    ;;
  --)
    exec env DISPLAY="$VNC_DISPLAY" "$@"
    ;;
  *)
    exec env DISPLAY="$VNC_DISPLAY" "$mode" "$@"
    ;;
esac
