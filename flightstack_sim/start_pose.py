"""Pad heading shared by numerical and Isaac evaluation entry points."""

import numpy as np
from numpy.typing import NDArray


def pad_yaw(
    position: NDArray[np.float64],
    first_gate: NDArray[np.float64],
) -> float:
    """Align the body's forward axis with the first gate centre in the horizontal plane."""
    assert all(point.shape == (3,) and np.isfinite(point).all() for point in (position, first_gate))
    forward = (first_gate - position)[:2]
    assert np.linalg.norm(forward) > 0, "The first gate must be distinct from the spawn position"
    return float(np.arctan2(forward[1], forward[0]))
