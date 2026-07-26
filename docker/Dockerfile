# syntax=docker/dockerfile:1
# Headless Isaac Sim 5.1 (pip) + IsaacLab v2.3.1 + this repo — mirrors setup.sh.
# Public bases only (no nvcr.io login), no X/VNC: training runs with --headless;
# rendering uses the driver's Vulkan ICD injected by the NVIDIA Container Toolkit.
#
# Build:
#   docker compose -f docker/docker-compose.isaac.yaml build
# With ROS 2 Humble in the image (large):
#   ROS2=1 docker compose -f docker/docker-compose.isaac.yaml build

ARG UV_VERSION=0.6.14
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv
FROM docker.io/nvidia/cuda:12.8.1-base-ubuntu22.04

ARG ROS2=0
ARG ISAACLAB_TAG=v2.3.1
ENV DEBIAN_FRONTEND=noninteractive
ENV ACCEPT_EULA=Y
ENV PRIVACY_CONSENT=Y
ENV OMNI_KIT_ACCEPT_EULA=Y
ENV UV_LINK_MODE=copy

COPY --from=uv /uv /usr/local/bin/uv

# Kit/Isaac Sim headless runtime deps (Vulkan loader + the X client libs Kit
# links against even without a display).
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git \
    libatomic1 libglu1-mesa libvulkan1 libxi6 libxrandr2 libxt6 \
    && rm -rf /var/lib/apt/lists/*

RUN if [ "$ROS2" = "1" ]; then \
    apt-get update && apt-get install -y --no-install-recommends \
        locales software-properties-common gnupg2 \
    && locale-gen en_US.UTF-8 \
    && curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
        -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu jammy main" \
        > /etc/apt/sources.list.d/ros2.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        ros-humble-ros-base python3-colcon-common-extensions \
    && rm -rf /var/lib/apt/lists/*; \
    fi

# Same pins and order as setup.sh: managed py3.11 venv, torch cu128 first,
# Isaac Sim 5.1 pip, IsaacLab v2.3.1 source-editable, skrl + rsl-rl.
ENV VIRTUAL_ENV=/opt/env_isaaclab5
ENV PATH=/opt/env_isaaclab5/bin:${PATH}
RUN uv python install 3.11 && uv venv --python 3.11 --seed "$VIRTUAL_ENV"
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com
RUN --mount=type=cache,target=/root/.cache/uv \
    git clone --depth 1 --branch "$ISAACLAB_TAG" https://github.com/isaac-sim/IsaacLab.git /opt/IsaacLab \
    && uv pip install 'setuptools<81' wheel \
    && pip install --no-build-isolation flatdict==4.0.1 \
    && uv pip install --upgrade setuptools \
    && uv pip install -e /opt/IsaacLab/source/isaaclab \
                      -e /opt/IsaacLab/source/isaaclab_assets \
                      -e /opt/IsaacLab/source/isaaclab_rl \
                      -e /opt/IsaacLab/source/isaaclab_tasks \
    && uv pip install 'skrl==1.4.3' 'rsl-rl-lib==3.0.1'

WORKDIR /workspace/isaac_drone_racer

# Bake the repo (editable); the compose bind-mount overrides source for live dev.
COPY . /workspace/isaac_drone_racer/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install -e . 'skrl==1.4.3'

ENV HEADLESS=1

CMD ["/bin/bash", "-lc", "echo 'Run e.g.: python drone_racer/rl/rsl_rl/train.py --task Isaac-Drone-Racer-Q2-16gate-v8 --headless --num_envs 4096'"]
