# Copyright (c) 2025, C.K. Wolfe
# All rights reserved.
#
# SPDX-License-Identifier: LicenseRef-Proprietary
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Warp-accelerated wind field and aerodynamic disturbance model.

Replaces the uniform-random ``wind_push`` body wrench with a spatially- and
temporally-coherent gust field: per environment, a mean horizontal wind plus
``OCTAVES`` transverse (divergence-free) sinusoidal gust octaves with random
propagation direction, phase, and octave-halved amplitude / doubled frequency.
The field is evaluated at each drone's world position by a ``@wp.kernel`` and
converted to a body force via flat-plate drag ``F = 0.5*rho*Cd*A*|v_rel|*v_rel``.

Warp compiles kernels lazily at first launch, so importing this module never
initializes CUDA — tests run the kernel on Warp's ``"cpu"`` device.
"""

import torch
import warp as wp
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

__all__ = ["WindField", "apply_warp_wind", "drag_area", "drag_force", "wire_warp_wind"]

OCTAVES = wp.constant(3)
TWO_PI = wp.constant(6.283185307179586)


@wp.kernel
def wind_velocity_kernel(
    pos: wp.array(dtype=wp.vec3),
    t: float,
    mean_wind: wp.array(dtype=wp.vec3),
    gust_amp: wp.array(dtype=float),
    wavelength: wp.array(dtype=float),
    frequency: wp.array(dtype=float),
    wave_dir: wp.array2d(dtype=wp.vec3),
    osc_dir: wp.array2d(dtype=wp.vec3),
    phase: wp.array2d(dtype=float),
    wind: wp.array(dtype=wp.vec3),
):
    """World-frame wind velocity at each query position (one thread per env)."""
    i = wp.tid()
    v = mean_wind[i]
    for k in range(OCTAVES):
        octave = wp.pow(2.0, float(k))
        arg = TWO_PI * (
            wp.dot(pos[i], wave_dir[i, k]) * octave / wavelength[i]
            + frequency[i] * octave * t
            + phase[i, k]
        )
        v = v + (gust_amp[i] / octave) * wp.sin(arg) * osc_dir[i, k]
    wind[i] = v


class WindField:
    """Per-env parameterized gust field, evaluated on Warp's ``device``.

    Each env carries: a horizontal mean wind vector, a gust amplitude (m/s),
    a base spatial wavelength (m), a base temporal frequency (Hz), and per
    octave a unit propagation direction, a transverse (orthogonal) oscillation
    direction, and a phase in cycles. Parameters live in torch tensors and are
    zero until :meth:`resample` draws them; sampling uses a dedicated CPU
    generator so the field is deterministic under a fixed ``seed``.
    """

    def __init__(self, num_envs: int, device: str, seed: int):
        self.num_envs = num_envs
        self.device = device
        self.rng = torch.Generator().manual_seed(seed)
        self.mean_wind = torch.zeros(num_envs, 3, device=device)
        self.gust_amp = torch.zeros(num_envs, device=device)
        self.wavelength = torch.ones(num_envs, device=device)
        self.frequency = torch.zeros(num_envs, device=device)
        self.wave_dir = torch.zeros(num_envs, OCTAVES, 3, device=device)
        self.osc_dir = torch.zeros(num_envs, OCTAVES, 3, device=device)
        self.phase = torch.zeros(num_envs, OCTAVES, device=device)

    def resample(
        self,
        env_ids: torch.Tensor,
        mean_speed: tuple[float, float],
        gust_amp: tuple[float, float],
        wavelength: tuple[float, float],
        frequency: tuple[float, float],
    ) -> None:
        """Draw fresh field parameters for ``env_ids`` from uniform ranges."""
        n = env_ids.numel()

        def uniform(lo: float, hi: float, *shape: int) -> torch.Tensor:
            u = torch.rand(n, *shape, generator=self.rng)
            return (lo + (hi - lo) * u).to(self.device)

        speed = uniform(*mean_speed)
        azimuth = uniform(0.0, 6.283185307179586)
        self.mean_wind[env_ids] = speed[:, None] * torch.stack(
            [torch.cos(azimuth), torch.sin(azimuth), torch.zeros_like(azimuth)], dim=-1
        )
        self.gust_amp[env_ids] = uniform(*gust_amp)
        self.wavelength[env_ids] = uniform(*wavelength)
        self.frequency[env_ids] = uniform(*frequency)

        wave = torch.nn.functional.normalize(
            torch.randn(n, OCTAVES, 3, generator=self.rng), dim=-1
        ).to(self.device)
        osc = torch.randn(n, OCTAVES, 3, generator=self.rng).to(self.device)
        osc = osc - (osc * wave).sum(dim=-1, keepdim=True) * wave  # transverse
        self.wave_dir[env_ids] = wave
        self.osc_dir[env_ids] = torch.nn.functional.normalize(osc, dim=-1)
        self.phase[env_ids] = uniform(0.0, 1.0, OCTAVES)

    def velocity(self, positions: torch.Tensor, t: float) -> torch.Tensor:
        """Wind velocity (num_envs, 3) at world ``positions`` and time ``t`` (s)."""
        assert positions.shape == (self.num_envs, 3)
        wp.init()  # idempotent; keeps module import free of device probing
        pos = positions.contiguous()
        wind = torch.empty_like(pos)
        wp.launch(
            wind_velocity_kernel,
            dim=self.num_envs,
            inputs=[
                wp.from_torch(pos, dtype=wp.vec3),
                float(t),
                wp.from_torch(self.mean_wind, dtype=wp.vec3),
                wp.from_torch(self.gust_amp),
                wp.from_torch(self.wavelength),
                wp.from_torch(self.frequency),
                wp.from_torch(self.wave_dir, dtype=wp.vec3),
                wp.from_torch(self.osc_dir, dtype=wp.vec3),
                wp.from_torch(self.phase),
                wp.from_torch(wind, dtype=wp.vec3),
            ],
            device=self.device,
        )
        return wind


def drag_area(spec) -> float:
    """Flat-plate reference-area proxy from a :class:`DroneSpec`: the
    motor-to-motor frame footprint ``(2*arm_xy)^2`` (~0.066 m^2 for the 7\")."""
    return (2.0 * spec.arm_xy) ** 2


def drag_force(v_rel: torch.Tensor, rho: float, cd: float, area: float) -> torch.Tensor:
    """Quadratic drag ``F = 0.5*rho*Cd*A*|v_rel|*v_rel`` for air-relative
    velocity ``v_rel = wind - body_vel`` (the force pushes the body downwind)."""
    return 0.5 * rho * cd * area * v_rel.norm(dim=-1, keepdim=True) * v_rel


def apply_warp_wind(
    env: "ManagerBasedEnv",
    env_ids: torch.Tensor,
    mean_speed: tuple[float, float] = (0.0, 4.0),
    gust_amp: tuple[float, float] = (0.5, 2.5),
    wavelength: tuple[float, float] = (2.0, 12.0),
    frequency: tuple[float, float] = (0.1, 1.5),
    rho: float = 1.204,
    cd: float = 0.9,
    spec_name: str = "seven_in",
    body_name: str = "body",
    asset_cfg_name: str = "robot",
    seed: int = 0,
) -> None:
    """EventTerm-compatible wind disturbance (``mode="interval"`` or per-step).

    Lazily creates one :class:`WindField` on the env, resamples the field
    parameters of every env that reset since the last call, evaluates the wind
    at all drone positions, and writes the world-frame drag force as the
    persistent external wrench on ``body_name`` (held constant by PhysX until
    the next call, so a 0.05-0.1 s interval yields a piecewise-fresh gust).
    ``env_ids`` is accepted for manager compatibility; forces are always
    refreshed for all envs since the field is global and evaluation is O(all).
    """
    from drone_racer.assets.drone_physics import DRONE_SPECS

    asset = env.scene[asset_cfg_name]
    if not hasattr(env, "warp_wind"):
        env.warp_wind = WindField(asset.num_instances, str(asset.device), seed)
        env.warp_wind_mark = env.episode_length_buf + 1  # force initial resample

    # Envs whose episode counter went backwards were reset -> new gust field.
    reset_ids = (env.episode_length_buf < env.warp_wind_mark).nonzero(as_tuple=True)[0]
    env.warp_wind.resample(reset_ids, mean_speed, gust_amp, wavelength, frequency)
    env.warp_wind_mark = env.episode_length_buf.clone()

    t = env.common_step_counter * env.step_dt
    wind = env.warp_wind.velocity(asset.data.root_pos_w, t)
    forces = drag_force(wind - asset.data.root_lin_vel_w, rho, cd, drag_area(DRONE_SPECS[spec_name]))
    asset.set_external_force_and_torque(
        forces.unsqueeze(1),
        torch.zeros_like(forces).unsqueeze(1),
        body_ids=[asset.body_names.index(body_name)],
        is_global=True,
    )


def wire_warp_wind(cfg, interval_range_s: tuple[float, float] = (0.05, 0.1), **params):
    """Swap ``cfg.events.wind_push`` for the Warp gust field and return ``cfg``.

    ``params`` are forwarded to :func:`apply_warp_wind` (DR ranges, ``rho``,
    ``cd``, ``spec_name``, ...). Call from an env cfg ``__post_init__``.
    """
    from isaaclab.managers import EventTermCfg

    cfg.events.wind_push = EventTermCfg(
        func=apply_warp_wind,
        mode="interval",
        interval_range_s=interval_range_s,
        params=params,
    )
    return cfg
