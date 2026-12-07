"""Bundle the frozen simulator inputs, source and prior checkpoint for offline handoff."""

import argparse
import subprocess
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

from docs.vla.evidence.expert_transit.package import HERE, tree, write_zip
from drone_vla.missions import ROOT


def tracked(repo: Path, prefix: Path, paths: list[str]) -> Iterator[tuple[Path, Path]]:
    raw = subprocess.check_output(
        ["git", "-C", str(repo), "ls-files", "-z", "--", *paths]
    )
    for item in raw.split(b"\0"):
        if item:
            rel = Path(item.decode())
            if (repo / rel).is_file():
                yield repo / rel, prefix / rel


def kit(campaign: Path, expert: Path, output: Path) -> None:
    sim = Path("simulator")
    with TemporaryDirectory() as directory:
        work = Path(directory)

        # The generator records the implementation Git revision in every flight.
        # Include a shallow source snapshot and instructions for initializing its local revision.
        def entries() -> Iterator[tuple[Path, Path]]:
            yield HERE / "README.md", Path("README.md")
            for part in (
                "drone_vla",
                "flightstack_sim",
                "hardware",
                "configs/vla",
                "tests/vla",
                "scripts",
                "docs/vla/evidence/ben_flights",
                "docs/vla/evidence/expert_pilot",
                "docs/vla/evidence/expert_transit",
            ):
                yield from tree(ROOT / part, sim / part)
            for name in (
                "pyproject.toml",
                "README.md",
                "docs/vla/scene_waypoint_training.md",
                "docs/vla/evidence/controller_robustness/score.py",
            ):
                yield ROOT / name, sim / name
            yield from tree(
                ROOT / "assets/splats/nighttime_net",
                sim / "assets/splats/nighttime_net",
            )
            for name in (
                "semantic_visibility_20261115.json",
                "semantic_visibility_20261115.usdz",
            ):
                yield (
                    ROOT / "outputs/synthetic" / name,
                    sim / "outputs/synthetic" / name,
                )
            for name in ("inputs.json", "design.json"):
                yield campaign / name, sim / "outputs/synthetic" / campaign.name / name
            flightstack = ROOT / "external/flightstack"
            yield from tracked(
                flightstack, sim / "external/flightstack", ["src/control", "LICENSE"]
            )
            vln = ROOT.parent / "drone-vln"
            yield from tracked(
                vln, Path("drone-vln"), ["src", "LICENSE", "pyproject.toml"]
            )
            fork = ROOT.parent / "openvla-mini"
            yield from tracked(
                fork,
                Path("openvla-mini"),
                [
                    "prismatic",
                    "vla-scripts",
                    "scripts",
                    "LICENSE",
                    "pyproject.toml",
                    "SCENE_WAYPOINT_TRAINING.md",
                    "README.md",
                    "requirements-min.txt",
                ],
            )
            for p in sorted(expert.glob("episode_*")):
                for name in ("telemetry.npz", "manifest.json"):
                    yield p / name, Path("expert") / p.name / name
            checkpoint = ROOT / "outputs/models/vla_12_5"
            yield from tree(checkpoint, sim / "outputs/models/vla_12_5")
            versions = work / "versions.txt"
            versions.write_text(
                "".join(
                    f"{p.name} {subprocess.check_output(['git', '-C', str(p), 'rev-parse', 'HEAD'], text=True).strip()}\n"
                    for p in (ROOT, flightstack, vln, fork)
                )
            )
            yield versions, Path("versions.txt")

        write_zip(output, entries())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "expert", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    kit(args.campaign, args.expert, args.output)
