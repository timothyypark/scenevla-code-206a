# syntax=docker/dockerfile:1
# Isaac Sim base + this repo. Requires: docker + NVIDIA Container Toolkit, `docker login nvcr.io`.
# Compose bind-mounts main_flightstack at /workspace/main_flightstack (see docker-compose.isaac.yaml).
#
# Build:
#   docker compose -f docker/docker-compose.isaac.yaml build
# With ROS 2 Humble in the image (large):
#   ROS2=1 docker compose -f docker/docker-compose.isaac.yaml build

ARG BASE_IMAGE=nvcr.io/nvidia/isaac-sim:4.5.0
ARG UV_VERSION=0.6.14
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv
FROM ${BASE_IMAGE}

ARG ROS2=0
ENV DEBIAN_FRONTEND=noninteractive
ENV ACCEPT_EULA=Y
ENV PRIVACY_CONSENT=Y
ENV OMNI_KIT_ACCEPT_EULA=Y
# Reliable wheel installs in slim/NGC images
ENV UV_LINK_MODE=copy
ENV UV_COMPILE_BYTECODE=1

USER root

COPY --from=uv /uv /usr/local/bin/uv

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN if [ "$ROS2" = "1" ]; then \
    apt-get update && apt-get install -y --no-install-recommends \
        locales \
        software-properties-common \
        gnupg2 \
    && locale-gen en_US.UTF-8 \
    && curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
        -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu jammy main" \
        > /etc/apt/sources.list.d/ros2.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        ros-humble-ros-base \
        python3-colcon-common-extensions \
    && rm -rf /var/lib/apt/lists/*; \
    fi

WORKDIR /workspace/isaac_drone_racer

# Bake dependencies; runtime bind-mount of repo overrides source for live dev.
COPY . /workspace/isaac_drone_racer/

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -e ".[tracking]" || uv pip install --system -e .

ENV PYTHONPATH=/workspace/isaac_drone_racer:${PYTHONPATH}

ENV HEADLESS=1

CMD ["/bin/bash", "-lc", "echo 'Mount this repo at /workspace/isaac_drone_racer and run: python drone_racer/ros/interface_node.py ...'"]
