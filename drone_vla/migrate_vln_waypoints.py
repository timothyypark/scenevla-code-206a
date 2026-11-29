"""Migrate sealed drone-vln v1 manual exports using their original Isaac telemetry."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from drone_vla.synthetic_recording import digest
from drone_vla.waypoint_dataset import (
    EncodedFlight,
    encode_image,
    measured_actions,
    read,
    write_release,
)


def migrate_flight(
    old: Path, raw: Path, episode: dict, physics_hz: int
) -> EncodedFlight:
    manifest = read(raw / "manifest.json")
    assert (
        manifest["schema"],
        manifest["world_frame"],
        manifest["body_frame"],
        manifest["quaternion"],
    ) == ("manual_betaflight_episode_v2", "ENU", "FLU", "wxyz"), raw
    summary = read(raw / "summary.json")
    assert summary == read(old / "teacher/summary.json")
    assert not summary["recording_error"] and not summary["dropped_frames"]
    # Reuse original orientation, including for recordings with a changing camera mount.
    bindings = read(old / "provenance.json")
    assert digest(raw / "manifest.json") == bindings["raw_manifest_sha256"], (
        "Original manifest mismatch"
    )
    telemetry_hash = digest(raw / "telemetry.npz")
    assert telemetry_hash == bindings["raw_telemetry_sha256"], (
        "Original telemetry mismatch"
    )
    with np.load(raw / "telemetry.npz", allow_pickle=False) as data:
        state = {key: data[key] for key in ("t_sim", "position", "orientation_wxyz")}
    state["tick"] = np.rint(state["t_sim"] * physics_hz).astype(np.int64)
    assert np.allclose(state["tick"] / physics_hz, state["t_sim"], rtol=0, atol=1e-6)
    assert physics_hz % 2 == 0
    frames = list(map(json.loads, (raw / "frames.jsonl").read_text().splitlines()))
    assert len(frames) == summary["frames"] and len(state["tick"]) == summary["samples"]
    times = np.array([r["t_sim"] for r in frames])
    assert np.all(np.diff(times) > 0)
    index = {r["image"]: r for r in frames}
    assert len(index) == len(frames)
    samples = episode["samples"]
    ticks = np.rint(np.array([r["t"] for r in samples]) * physics_hz).astype(np.int64)
    for sample, tick in zip(samples, ticks, strict=True):
        frame = index[sample["image"]]
        assert (
            abs(tick / physics_hz - frame["t_sim"]) < 1e-6
            and sample["t"] == frame["t_sim"]
        )
        assert np.isclose(sample["action_horizon_s"], 0.5, atol=1e-6)
        assert sample["instruction"].strip()
    start, end = np.searchsorted(state["tick"], [ticks, ticks + physics_hz // 2])
    assert np.array_equal(state["tick"][start], ticks) and np.array_equal(
        state["tick"][end], ticks + physics_hz // 2
    )
    np.testing.assert_allclose(
        [r["position"] for r in samples], state["position"][start], atol=1e-6
    )
    np.testing.assert_allclose(
        [r["action"] for r in samples],
        state["position"][end] - state["position"][start],
        atol=1e-6,
    )
    # Select real frames closest to a 3 Hz clock. Keep original source ticks in RLDS.
    terminal_tick = round(times[-1] * physics_hz)
    assert abs(terminal_tick / physics_hz - times[-1]) < 1e-6
    ticks = ticks[ticks + physics_hz // 2 <= terminal_tick]
    assert len(ticks), "No full action horizon before the last camera frame"
    grid = np.arange(ticks[0], ticks[-1] + 0.5, physics_hz / 3)
    right = np.minimum(np.searchsorted(ticks, grid), len(ticks) - 1)
    left = np.maximum(0, right - 1)
    picked = np.unique(np.where(grid - ticks[left] <= ticks[right] - grid, left, right))
    actions = measured_actions(state, ticks[picked], physics_hz // 2)
    steps = []
    for i in [*picked, len(samples)]:
        terminal = i == len(samples)
        frame = frames[-1] if terminal else index[samples[i]["image"]]
        relative = Path(frame["image"])
        path = (raw / relative).resolve()
        assert path.is_relative_to(raw.resolve()) and path.is_file()
        if not terminal:
            assert digest(path) == digest(old / relative), path
        image = cv2.imread(str(path))
        assert image is not None
        steps.append(
            {
                "observation": {"image": encode_image(image)},
                "tick": round(frame["t_sim"] * physics_hz),
                "action": np.zeros(4, dtype=np.float32)
                if terminal
                else actions[len(steps)],
                "language_instruction": samples[-1]["instruction"]
                if terminal
                else samples[i]["instruction"],
                "is_first": not steps,
                "is_last": terminal,
                "is_terminal": terminal and summary["outcome"] == "collision",
            }
        )
    assert terminal_tick > ticks[picked[-1]]
    info = {
        "id": telemetry_hash,
        "source": str(raw.resolve()),
        "split": episode["split"],
        "group_id": episode["group_id"],
        "examples": len(actions),
        "old_episode_id": episode["episode_id"],
        "raw_manifest_sha256": bindings["raw_manifest_sha256"],
        "v1_release_sha256": digest(old / "manifest.json"),
        "termination": summary["outcome"],
        "label_review": "unspecified_in_v1",
        "qualification": "format_converted_only",
    }
    return {"episode_id": telemetry_hash, "steps": steps}, actions, info


def migrate(pairs: list[tuple[Path, Path]], output: Path) -> None:
    from drone_vln.data import validate

    inputs = []
    groups: dict[str, str] = {}
    identities: set[str] = set()
    rates: set[int] = set()
    for old, raw in pairs:
        assert validate(old) == 1, (
            "Expected a sealed single-flight convert-isaac export"
        )
        ep = read(old / "episodes/flight.json")
        assert ep["source"] == "isaac_betaflight_recording" and ep["group_id"].strip()
        group, split = ep["group_id"], ep["split"]
        assert groups.setdefault(group, split) == split, (
            f"Group crosses splits: {group}"
        )
        bindings = read(old / "provenance.json")
        identity = bindings["raw_telemetry_sha256"]
        assert identity not in identities, f"Repeated source telemetry: {identity}"
        identities.add(identity)
        dt = read(raw / "manifest.json")["physics_dt_s"]
        hz = round(1 / dt)
        assert np.isclose(dt * hz, 1.0, atol=1e-8)
        rates.add(hz)
        inputs.append((old, raw, ep))
    assert len(rates) == 1, "Use one source tick rate per release"
    physics_hz = rates.pop()

    def flights(split: str) -> Iterator[EncodedFlight]:
        for old, raw, ep in inputs:
            if ep["split"] == split:
                yield migrate_flight(old, raw, ep, physics_hz)

    write_release(
        output,
        sorted(set(groups.values())),
        flights,
        {
            "source_schema": "drone-vln v1 world_enu_m + manual_betaflight_episode_v2",
            "qualification": "format_converted_only",
            "physics_hz": physics_hz,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--pair",
        metavar=("V1_RELEASE", "RAW_EPISODE"),
        type=Path,
        nargs=2,
        action="append",
        required=True,
    )
    args = parser.parse_args()
    migrate(args.pair, args.output)


if __name__ == "__main__":
    main()
