# Isaac Sim base + this repo. Requires: docker + NVIDIA Container Toolkit, `docker login nvcr.io`.
# Compose bind-mounts main_flightstack at /workspace/main_flightstack (see docker-compose.isaac.yaml).
# GUI: xhost +local:  and pass DISPLAY; set HEADLESS=0 in compose.
#
# Build:
#   docker compose -f docker/docker-compose.isaac.yaml build
# With ROS 2 Humble in the image (large):
#   docker compose -f docker/docker-compose.isaac.yaml build --build-arg ROS2=1

ARG BASE_IMAGE=nvcr.io/nvidia/isaac-sim:4.5.0
FROM ${BASE_IMAGE}

ARG ROS2=0
ENV DEBIAN_FRONTEND=noninteractive
ENV ACCEPT_EULA=Y
ENV PRIVACY_CONSENT=Y
ENV OMNI_KIT_ACCEPT_EULA=Y

USER root

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    python3-pip \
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

RUN pip3 install --no-cache-dir -e ".[tracking]" || pip3 install --no-cache-dir -e .

ENV PYTHONPATH=/workspace/isaac_drone_racer:${PYTHONPATH}

# Default: headless kit; override in compose for live GL.
ENV HEADLESS=1

CMD ["/bin/bash", "-lc", "echo 'Mount this repo at /workspace/isaac_drone_racer and run: python ros_bridge/interface_node.py ...'"]
