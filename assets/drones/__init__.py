# Copyright (c) 2025, C.K. Wolfe
# SPDX-License-Identifier: LicenseRef-Proprietary
"""On-disk drone bundles (USD + meshes + URDF).

* ``five_in/`` — 5-inch freestyle quad (``5_in_drone.usd``, ``urdf/5_in_drone.urdf``).
* ``seven_in/`` — same USD stack with ``7_in_drone.usd`` root + uniform sim scale
  and ``urdf/7_in_drone.urdf`` for 7-inch geometry / mass properties.

Import :class:`~assets.five_in_drone.FIVE_IN_DRONE` / ``SEVEN_IN_DRONE`` from
``assets.five_in_drone`` / ``assets.seven_in_drone`` (not from this package).
"""
