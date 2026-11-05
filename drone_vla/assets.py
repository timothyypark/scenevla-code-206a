"""Create or verify the checksummed, repository-relative splat asset bundle."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_manifest(bundle: Path) -> None:
    files = {}
    for directory in ("exports", "inputs", "runtime"):
        for path in sorted((bundle / directory).rglob("*")):
            if path.is_file():
                files[path.relative_to(bundle).as_posix()] = {
                    "bytes": path.stat().st_size,
                    "sha256": checksum(path),
                }
    (bundle / "manifest.json").write_text(
        json.dumps({"schema": "splat_asset_bundle_v1", "files": files}, indent=2) + "\n"
    )


def verify(bundle: Path) -> dict[str, int]:
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["schema"] == "splat_asset_bundle_v1"
    total = 0
    for relative, expected in manifest["files"].items():
        path = bundle / relative
        assert path.is_file(), f"Missing asset {relative}; run git lfs pull"
        with path.open("rb") as stream:
            assert not stream.read(80).startswith(
                b"version https://git-lfs.github.com/spec/v1"
            ), f"Unfetched LFS pointer: {relative}; run git lfs pull"
        assert path.stat().st_size == expected["bytes"], f"Wrong size: {relative}"
        assert checksum(path) == expected["sha256"], f"Checksum mismatch: {relative}"
        total += expected["bytes"]
    return {"files": len(manifest["files"]), "bytes": total}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "assets/splats/nighttime_net",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Update checksums after intentionally replacing assets",
    )
    args = parser.parse_args()
    if args.write:
        write_manifest(args.bundle)
    print(json.dumps(verify(args.bundle)))


if __name__ == "__main__":
    main()
