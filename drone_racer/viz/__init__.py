# Copyright (c) 2026, Ai Robotics @ Berkeley
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Browser visualisation for headless Isaac runs.

Physics in Isaac with no renderer, geometry and drawing in the browser over a
shared-memory pose bus. See :mod:`drone_racer.viz.app` for why the split, and
for the gate editor that feeds edits back into a running job.

Only :mod:`drone_racer.viz.publisher` is imported by the sim; it depends on
nothing but numpy and gymnasium, so the training venv does not need viser. The
viewer runs from ``vendor/env_viser``.
"""
