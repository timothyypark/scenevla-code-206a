# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Real perception in the training loop: the deployed detector, batched."""

from .live_detector import LiveGateDetector, LiveDetectorConfig

__all__ = ["LiveGateDetector", "LiveDetectorConfig"]
