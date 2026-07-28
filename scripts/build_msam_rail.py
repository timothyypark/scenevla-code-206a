#!/usr/bin/env python3
"""Rebuild the RSI demonstration rail natively in the MegaSaM map frame.

The old rail (``tracks/r003_rail.json``) was built in the cakeflight frame, so
using it with the MegaSaM gates spawns the drone up to 37 m past the finish --
a similarity fit between the two maps is 0.816 scale with a 6.6 m mean residual,
i.e. they disagree about shape as well as size, so transforming the old rail
across would have carried that disagreement into every spawn.

Instead build the rail from the MegaSaM reconstructions themselves. Each run's
camera trajectory IS the pilot's flight path, already in the same units the gate
map was solved in, so a scale-free fit of that run's gate credits onto the
consensus map carries the whole trajectory into the map frame with no external
anchor. Eleven laps instead of one.

Three things happen per run:

1. **Placement** -- similarity fit (Umeyama) of the run's own gate-credit
   positions onto the consensus gates, applied to every camera sample.
2. **Denoising** -- per-axis smoothing spline against an assumed reconstruction
   noise, resampled onto a uniform 50 Hz grid. MegaSaM positions are noisy
   frame to frame, and naively differencing them produces velocities and body
   rates that no drone could fly.
3. **Differential flatness** -- attitude and body rates are derived from the
   smoothed position, not measured. The thrust axis is
   ``normalize(a + g)`` and yaw follows the velocity, which makes the
   attitude dynamically consistent with the position and velocity the same
   sample carries. (The same method the r003 rail used; the gyro-only IMU
   alternative drifts ~130 deg over a lap.)

Writes ``tracks/q2_msam_rail.json`` in the schema
:meth:`drone_racer.mdp.commands.GateTargetingCommand._rail_lazy_load` reads,
plus a ``next_gate`` array (per-sample, since concatenating eleven runs makes a
single monotonic ``tau`` meaningless) and a ``pad_idx`` list of on-pad samples.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import UnivariateSpline
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parent.parent
TRACKS = REPO / "drone_racer" / "tracks"
MEGASAM = Path("/home/sim-runner/Q2-Ai-GRAND-PRIX/isaac-gsplat-map/work/megasam")
OUTS = Path("/home/sim-runner/Q2-Ai-GRAND-PRIX/isaac-gsplat-map/deps/checkouts/mega-sam/outputs")

GRID_HZ = 50.0
POS_NOISE_M = 0.35  # per-axis reconstruction noise the smoother is asked to absorb
GRAVITY = 9.81
OMEGA_MAX = 4.0  # rad/s ceiling on flatness-derived body rates handed to RSI spawns
PAD_SPEED = 1.5  # m/s below which a pre-first-gate sample counts as "on the pad"


def similarity(X: np.ndarray, Y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Umeyama scale/rotation/translation taking X onto Y."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Xc.T @ Yc)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = (U @ D @ Vt).T
    scale = (S * np.diag(D)).sum() / (Xc**2).sum()
    return float(scale), R, my - scale * R @ mx


def load_consensus() -> dict[int, np.ndarray]:
    track = yaml.safe_load((TRACKS / "q2_17gate_msam.yaml").open())
    return {int(k) - 1: np.array(v["pos"], dtype=float) for k, v in track["gates"].items()}


def gate_credits(idx: list[dict], cam: np.ndarray) -> dict[int, np.ndarray]:
    """Camera position at each gate credit, in reconstruction units."""
    out, seen = {}, None
    for j, entry in enumerate(idx):
        if entry["gate_idx"] != seen:
            if seen is not None and seen >= 0:
                out[seen] = cam[j]
            seen = entry["gate_idx"]
    return out


def flatness(pos: np.ndarray, vel: np.ndarray, acc: np.ndarray, dt: float):
    """Attitude and body rates implied by a smooth position trajectory.

    A quadrotor's thrust axis must point along ``a + g``; that fixes two of the
    three attitude degrees of freedom, and yaw (the third) is taken from the
    direction of travel -- which is what a racing pilot flies.
    """
    thrust = acc + np.array([0.0, 0.0, GRAVITY])
    z_b = thrust / np.linalg.norm(thrust, axis=1, keepdims=True)

    speed_h = np.linalg.norm(vel[:, :2], axis=1)
    yaw = np.arctan2(vel[:, 1], vel[:, 0])
    # Below walking pace the velocity direction is noise; hold the last good yaw.
    slow = speed_h < 1.0
    last = 0.0
    for i in range(len(yaw)):
        if slow[i]:
            yaw[i] = last
        else:
            last = yaw[i]

    yaw = np.unwrap(yaw)  # a wrap through +/-pi would read as an instant spin
    x_c = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], axis=1)
    y_b = np.cross(z_b, x_c)
    y_b /= np.linalg.norm(y_b, axis=1, keepdims=True)
    x_b = np.cross(y_b, z_b)
    rot = np.stack([x_b, y_b, z_b], axis=2)  # columns are body axes in world

    # omega_body from R^T Rdot, central differences on the uniform grid.
    r_dot = np.gradient(rot, dt, axis=0)
    skew = np.einsum("nji,njk->nik", rot, r_dot)
    omega = np.stack([skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]], axis=1)
    # A handful of samples (0.2%) sit where the smoothed yaw turns fastest and
    # come out at rates no airframe reaches. RSI hands these straight to the
    # spawn, so clip rather than ship a 15 rad/s initial condition.
    omega = np.clip(omega, -OMEGA_MAX, OMEGA_MAX)

    quat_xyzw = Rotation.from_matrix(rot).as_quat()
    quat_wxyz = np.roll(quat_xyzw, 1, axis=1)
    return quat_wxyz, omega, yaw


def build_run(run: str, consensus: dict[int, np.ndarray]) -> dict | None:
    npz = OUTS / f"{run}_droid.npz"
    idx_file = MEGASAM / run / "index.json"
    if not npz.exists() or not idx_file.exists():
        return None
    idx = json.load(idx_file.open())
    cam = np.load(npz)["cam_c2w"][:, :3, 3]
    n = min(len(idx), len(cam))
    idx, cam = idx[:n], cam[:n]

    credits = gate_credits(idx, cam)
    shared = sorted(set(credits) & set(consensus))
    if len(shared) < 8:
        return None
    scale, rot, trans = similarity(
        np.array([credits[g] for g in shared]), np.array([consensus[g] for g in shared])
    )
    resid = np.linalg.norm(
        (scale * (rot @ np.array([credits[g] for g in shared]).T).T + trans)
        - np.array([consensus[g] for g in shared]),
        axis=1,
    )
    world = scale * (rot @ cam.T).T + trans

    t = np.array([e["t"] for e in idx], dtype=float)
    keep = np.concatenate([[True], np.diff(t) > 1e-6])  # splines need strictly increasing t
    t, world = t[keep], world[keep]
    gates = np.array([e["gate_idx"] for e in idx], dtype=int)[keep]

    grid = np.arange(t[0], t[-1], 1.0 / GRID_HZ)
    smoothing = len(t) * POS_NOISE_M**2
    pos = np.zeros((len(grid), 3))
    vel = np.zeros((len(grid), 3))
    acc = np.zeros((len(grid), 3))
    for axis in range(3):
        spline = UnivariateSpline(t, world[:, axis], s=smoothing, k=5)
        pos[:, axis] = spline(grid)
        vel[:, axis] = spline.derivative(1)(grid)
        acc[:, axis] = spline.derivative(2)(grid)

    quat, omega, yaw = flatness(pos, vel, acc, 1.0 / GRID_HZ)
    next_gate = np.interp(grid, t, gates).round().astype(int)

    speed = np.linalg.norm(vel, axis=1)
    on_pad = (next_gate == 0) & (speed < PAD_SPEED)
    fit_rms = float(np.sqrt(np.mean((np.interp(t, grid, pos[:, 0]) - world[:, 0]) ** 2)))
    return {
        "run": run,
        "tau": grid - grid[0],
        "p": pos,
        "v": vel,
        "yaw": yaw,
        "quat": quat,
        "omega": omega,
        "next_gate": next_gate,
        "on_pad": on_pad,
        "diag": {
            "gate_fit_resid_m": float(resid.mean()),
            "scale_m_per_unit": scale,
            "duration_s": float(grid[-1] - grid[0]),
            "path_len_m": float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()),
            "speed_mean": float(speed.mean()),
            "speed_max": float(speed.max()),
            "smoothing_rms_x_m": fit_rms,
            "gates_seen": int(gates.max()),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(TRACKS / "q2_msam_rail.json"))
    args = ap.parse_args()

    consensus = load_consensus()
    print(f"consensus map: {len(consensus)} gates")

    runs = []
    for idx_file in sorted(MEGASAM.glob("good_*/index.json")):
        built = build_run(idx_file.parent.name, consensus)
        if built is None:
            print(f"  {idx_file.parent.name}: skipped")
            continue
        d = built["diag"]
        print(
            f"  {built['run']}: {len(built['tau'])} samples, {d['duration_s']:.1f} s, "
            f"{d['path_len_m']:.0f} m, {d['speed_mean']:.1f}/{d['speed_max']:.1f} m/s mean/max, "
            f"gate fit {d['gate_fit_resid_m']:.2f} m, smoothing residual {d['smoothing_rms_x_m']:.2f} m"
        )
        runs.append(built)

    if not runs:
        raise SystemExit("no runs built")

    rail = {
        "tau": np.concatenate([r["tau"] for r in runs]).tolist(),
        "p_enu": np.concatenate([r["p"] for r in runs]).tolist(),
        "v_enu": np.concatenate([r["v"] for r in runs]).tolist(),
        "yaw": np.concatenate([r["yaw"] for r in runs]).tolist(),
        "quat_wxyz": np.concatenate([r["quat"] for r in runs]).tolist(),
        "omega_flu": np.concatenate([r["omega"] for r in runs]).tolist(),
        "next_gate": np.concatenate([r["next_gate"] for r in runs]).tolist(),
        "pad_idx": np.flatnonzero(np.concatenate([r["on_pad"] for r in runs])).tolist(),
        "meta": {
            "source": "MegaSaM camera trajectories, placed on q2_17gate_msam.yaml",
            "frame": "ENU, launch pad at origin, same frame as q2_17gate_msam.yaml",
            "grid_hz": GRID_HZ,
            "pos_noise_m": POS_NOISE_M,
            "runs": {r["run"]: r["diag"] for r in runs},
        },
    }
    Path(args.out).write_text(json.dumps(rail))
    total = len(rail["tau"])
    print(
        f"\nwrote {args.out}: {total} samples over {len(runs)} runs "
        f"({total / GRID_HZ:.0f} s of demonstration), {len(rail['pad_idx'])} on-pad"
    )


if __name__ == "__main__":
    main()
