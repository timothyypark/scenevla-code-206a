"""Publish CRC-tested ZIP64 archives with dataset, playback and reproduction files."""

import argparse
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from docs.vla.evidence.expert_transit.report import report
from docs.vla.evidence.expert_transit.review import review
from drone_vla.episode_catalog import read_json
from drone_vla.synthetic_recording import digest
from drone_vla.trajectory import dump_json

HERE = Path(__file__).resolve().parent


def tree(root: Path, prefix: Path) -> Iterator[tuple[Path, Path]]:
    for file in sorted(root.rglob("*")):
        rel = file.relative_to(root)
        if (
            file.is_file()
            and "__pycache__" not in rel.parts
            and ".git" not in rel.parts
        ):
            yield file, prefix / rel


def write_zip(path: Path, entries: Iterator[tuple[Path, Path]]) -> None:
    with TemporaryDirectory(dir=path.parent) as tmp:
        archive = Path(tmp) / path.name
        names = set()
        with ZipFile(archive, "w", allowZip64=True) as z:
            for file, dest in entries:
                assert (
                    not dest.is_absolute()
                    and ".." not in dest.parts
                    and dest not in names
                )
                names.add(dest)
                compressed = (
                    file.suffix.lower()
                    in {".mkv", ".mp4", ".npz", ".zip", ".usdz", ".png", ".jpg", ".pt"}
                    or ".tfrecord-" in file.name
                )
                z.write(
                    file,
                    str(dest),
                    compress_type=ZIP_STORED if compressed else ZIP_DEFLATED,
                    compresslevel=2,
                )
        with ZipFile(archive) as z:
            assert len(z.namelist()) == len(names) and z.testzip() is None
        sha = digest(archive)
        archive.replace(path)
        path.with_suffix(".zip.sha256").write_text(f"{sha}  {path.name}\n")


def package(root: Path, release: Path, recordings: bool) -> None:
    manifest = read_json(release / "release.json")
    count = len(manifest["episodes"])
    wave = {64: 1, 256: 2}[count]
    audit = root / "evaluation" / f"wave{wave}-recorded"
    assert read_json(audit / "summary.json")["qualified"]
    camera = read_json(audit / "camera.json")
    assert len(camera) == count and sum(
        r["exported"] - 1 for r in camera.values()
    ) == sum(manifest["split_examples"].values())

    index = root / f"recordings-{count}.html"
    review(audit, index, manifest["episodes"])
    if count == 256:
        markers = {
            p.parent.name: read_json(p)
            for p in sorted(root.glob("starts/*/aperture.json"))
        }
        dump_json(audit / "aperture-selection.json", markers)
        report(audit, manifest, camera, markers)

    def dataset() -> Iterator[tuple[Path, Path]]:
        prefix = Path(release.name)
        yield from tree(release, prefix)
        for file in (
            "README.md",
            "read_dataset.py",
            "train.sh",
            "requirements-reader.txt",
        ):
            yield HERE / file, prefix / file
        yield from tree(audit, prefix / "evidence")

    def raw() -> Iterator[tuple[Path, Path]]:
        yield index, Path("index.html")
        yield root / "design.json", Path("design.json")
        yield root / "inputs.json", Path("inputs.json")
        for group in sorted(
            {row["source"].split("/")[0] for row in manifest["episodes"]}
        ):
            batch = root / group
            for name in (
                "batch_manifest.json",
                "suite.yaml",
                "collection_complete.json",
                "qualification.json",
                "visibility_complete.json",
                "physics_collection.json",
                "physics_collection_complete.json",
                "rendered_visibility.json",
                "preview.html",
            ):
                yield batch / name, Path(group) / name
            yield from tree(batch / "language", Path(group) / "language")
        for row in manifest["episodes"]:
            rel = Path(row["source"])
            flight = root / rel
            for name in (
                "mission.json",
                "geometry.json",
                "reference.npz",
                "executed.npz",
                "cpu_validation.json",
                "review.mp4",
                "language_contact_sheet.jpg",
            ):
                yield flight / name, rel / name
            yield from tree(flight / "physx", rel / "physx")
            yield from tree(flight / "visibility", rel / "visibility")
            yield from tree(flight / "attempt_000", rel / "attempt_000")
        for pattern in (
            "starts/*/accepted.json",
            "starts/*/aperture.json",
            "starts/*/aperture/cpu/attempts.jsonl",
        ):
            for marker in sorted(root.glob(pattern)):
                yield marker, marker.relative_to(root)
        yield from tree(root / "evaluation", Path("evaluation"))
        yield HERE / "README.md", Path("README.md")

    write_zip(release.with_suffix(".zip"), dataset())
    if recordings:
        write_zip(release.parent / f"ben_continuous_{count}_recordings.zip", raw())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("release", type=Path)
    parser.add_argument("--recordings", action="store_true")
    args = parser.parse_args()
    package(args.campaign, args.release, args.recordings)
