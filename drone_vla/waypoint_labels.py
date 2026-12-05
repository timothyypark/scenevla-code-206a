"""Metric waypoint labels shared by dataset export and offline evaluation."""

import numpy as np


def measured_actions(
    state: dict[str, np.ndarray], ticks: np.ndarray, horizon: int
) -> np.ndarray:
    """Forward, left, up displacement in current yaw frame, and signed yaw change."""
    times = state["tick"]
    assert np.all(np.diff(times) > 0) and np.all(np.diff(state["t_sim"]) > 0)
    start = np.searchsorted(times, ticks)
    end = np.searchsorted(times, ticks + horizon)
    assert np.array_equal(times[start], ticks) and np.array_equal(
        times[end], ticks + horizon
    )
    quat = state["orientation_wxyz"]
    assert np.allclose(np.linalg.norm(quat, axis=1), 1, atol=1e-4)
    w, x, y, z = quat.T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    dx, dy, dz = (state["position"][end] - state["position"][start]).T
    c, s = np.cos(yaw[start]), np.sin(yaw[start])
    turn = yaw[end] - yaw[start]
    action = np.column_stack(
        (c * dx + s * dy, -s * dx + c * dy, dz, np.arctan2(np.sin(turn), np.cos(turn)))
    )
    assert np.isfinite(action).all()
    return action.astype(np.float32)
