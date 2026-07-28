# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Track layouts (``*.yaml``) and the scene builder that turns them into gates.

Track YAMLs are loaded by :func:`drone_racer.tracks.track_generator.generate_track_from_yaml`;
env configs resolve them relative to this directory. Procedurally sampled
courses reuse the same scene and replace its gate poses at reset --
see :mod:`drone_racer.utils.procedural_track`.
"""

from .track_generator import build_scene_cfg, generate_track_from_yaml  # noqa: F401
