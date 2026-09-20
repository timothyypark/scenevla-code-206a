"""Write a reproducible scene manifest, optionally launch an Isaac module."""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from drone_racer.randomization.presets import COMPONENTS, PRESETS, scene_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="costa-mesa")
    parser.add_argument("--components", nargs="*", choices=COMPONENTS)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--module",
        default="",
        help="Optional module to launch with the same interpreter",
    )
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    preset = PRESETS[args.preset]
    if args.components is not None:
        preset = replace(preset, components=tuple(args.components))
    manifest = scene_manifest(preset, args.seed)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)
    if args.module:
        trailing = args.args[1:] if args.args[:1] == ["--"] else args.args
        assert not any(
            arg == "--seed" or arg.startswith("--seed=") for arg in trailing
        ), "set seed on the launcher"
        environment = dict(
            os.environ,
            AIGP_SCENE_PRESET=preset.name,
            AIGP_SCENE_SEED=str(args.seed),
            AIGP_SCENE_COMPONENTS=",".join(preset.components),
            AIGP_SCENE_MANIFEST=str(args.manifest.resolve()),
        )
        raise SystemExit(
            subprocess.call(
                [
                    sys.executable,
                    "-m",
                    args.module,
                    "--seed",
                    str(args.seed),
                    *trailing,
                ],
                env=environment,
            )
        )


if __name__ == "__main__":
    main()
