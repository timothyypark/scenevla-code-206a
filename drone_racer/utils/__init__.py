# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Utility helpers for logging, metrics, plotting, W&B, HF Hub, and eval layout.

Provides :class:`CSVLogger` for time-series data recording and
:func:`generate_plots` for automated post-run visualisation.

Also: :mod:`utils.run_output` (timestamped ``output/<run>/…``), :mod:`utils.wandb_utils`,
:mod:`utils.hf_utils`, :mod:`utils.evals`.
"""

SKRL_MIN_VERSION = "1.4.2"
"""Minimum supported skrl version for training and play scripts."""
