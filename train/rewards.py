"""Per-transition race reward for the Betaflight collector."""

import numpy as np


def race_reward(
    previous: np.ndarray,
    current: np.ndarray,
    target: np.ndarray,
    passed: bool,
    termination: str,
    action: np.ndarray,
) -> float:
    """Score movement against the target from before the ordered crossing.

    Switching targets must never create a distance bonus. Failure suppresses
    passage credit; timeouts bootstrap the critic and carry no failure cost.
    """
    failed = termination in {"contact", "floor", "tilt", "flyaway"}
    progress = np.linalg.norm(previous - target) - np.linalg.norm(current - target)
    cost = 20.0 if failed else 5.0 if termination == "stalled" else 0.0
    excess = np.maximum(np.abs(action) - 1, 0)
    return float(
        2 * progress
        + 10 * (passed and not failed)
        - 0.001
        - cost
        - 0.002 * np.square(excess).sum()
    )
