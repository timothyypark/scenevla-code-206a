#!/usr/bin/env python3
# Copyright (c) 2025, C.K. Wolfe
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Dry-run every Makefile ``.PHONY`` target and sanity-check ``make help`` / ``export``.

Does not run Isaac Sim, training, or destructive clean targets — only ``make -n``.

Exit code 0 on success, non-zero on failure.

Usage::

    python3 scripts/makefile_smoke.py
    make smoke-makefile
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MAKEFILE = REPO_ROOT / "Makefile"
_PHONY_LINE = re.compile(r"^\.PHONY:\s*(.+)$")


def parse_phony_targets(makefile_text: str) -> list[str]:
    names: list[str] = []
    for line in makefile_text.splitlines():
        line = line.strip()
        if line.startswith("#") or not line:
            continue
        m = _PHONY_LINE.match(line)
        if m:
            names.extend(m.group(1).split())
    return names


def dry_run_target(make_bin: str, target: str) -> tuple[int, str, str]:
    proc = subprocess.run(
        [make_bin, "-C", str(REPO_ROOT), "-n", target],
        capture_output=True,
        text=True,
        timeout=120,
    )
    return proc.returncode, proc.stdout, proc.stderr


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--make",
        default=shutil.which("make") or "make",
        help="Path to GNU make (default: search PATH)",
    )
    args = p.parse_args(argv)

    if not shutil.which(args.make) and args.make == "make":
        print("ERROR: GNU make not found in PATH", file=sys.stderr)
        return 2

    if not MAKEFILE.is_file():
        print(f"ERROR: Makefile not found at {MAKEFILE}", file=sys.stderr)
        return 2

    text = MAKEFILE.read_text(encoding="utf-8")
    targets = parse_phony_targets(text)
    if not targets:
        print("ERROR: No .PHONY targets parsed", file=sys.stderr)
        return 2

    failed: list[tuple[str, int, str, str]] = []
    for t in targets:
        code, out, err = dry_run_target(args.make, t)
        if code != 0:
            failed.append((t, code, out, err))

    if failed:
        print(f"make -n failed for {len(failed)} target(s):", file=sys.stderr)
        for t, code, out, err in failed:
            print(f"  --- {t} (exit {code}) ---", file=sys.stderr)
            if out:
                print(out, file=sys.stderr)
            if err:
                print(err, file=sys.stderr)
        return 1

    proc = subprocess.run(
        [args.make, "-C", str(REPO_ROOT), "help"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        print(f"make help failed ({proc.returncode}):\n{proc.stderr}", file=sys.stderr)
        return 1
    help_out = proc.stdout
    for needle in (
        "make train",
        "make train-dreamer",
        "make play-dreamer",
        "make play",
        "make sim",
        "make test",
        "make smoke-makefile",
    ):
        if needle not in help_out:
            print(f"ERROR: make help output missing `{needle}`", file=sys.stderr)
            return 1

    proc = subprocess.run(
        [args.make, "-C", str(REPO_ROOT), "export"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    # GNU make typically exits with status 2 when a recipe command fails (here: `exit 1`).
    if proc.returncode == 0:
        print("ERROR: expected `make export` to fail (placeholder target)", file=sys.stderr)
        return 1
    low = proc.stdout.lower()
    if "export" not in low and "exporter" not in low:
        print("ERROR: `make export` stdout should mention export/exporter", file=sys.stderr)
        return 1

    print(f"OK: {len(targets)} phony targets dry-run, help text, export placeholder.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
