"""Verify the real asset bundle and USD dependencies after checkout relocation."""

import importlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from drone_vla.assets import verify
from drone_vla.scene import Scene

ROOT = Path(__file__).resolve().parents[2]


def test_asset_bundle_survives_relocation(tmp_path: Path) -> None:
    pytest.importorskip(
        "pxr.UsdUtils", reason="Run this check in the tools/splat_export environment"
    )
    from pxr import Sdf, UsdUtils

    relative = Path("assets/splats/nighttime_net")
    bundle = tmp_path / relative
    shutil.copytree(ROOT / relative, bundle)
    result = verify(bundle)
    assert result["files"] == 14 and result["bytes"] > 1_000_000_000
    config = tmp_path / "configs/vla/nighttime_net.json"
    config.parent.mkdir(parents=True)
    shutil.copy2(ROOT / "configs/vla/nighttime_net.json", config)
    scene = Scene.read(config)
    assert scene.assets.is_relative_to(bundle) and scene.composite.is_relative_to(
        bundle
    )
    for path in [*scene.assets.glob("*_sim.usd"), scene.composite]:
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(
            Sdf.AssetPath(str(path))
        )
        assert not unresolved, (path, unresolved)
        for dependency in [*(layer.realPath for layer in layers), *assets]:
            # USDZ package members use the outer archive path followed by [...].
            resolved = Path(str(dependency).split("[", 1)[0]).resolve()
            assert resolved.is_relative_to(bundle), (path, dependency)
            assert resolved.is_file()
    manifest = json.loads(scene.composite.with_suffix(".json").read_text())
    for source in manifest["sources"]:
        assert not Path(source["path"]).is_absolute()
        assert (bundle / source["path"]).is_file()


@pytest.mark.skipif(
    os.environ.get("RUN_SPLAT_REBUILD") != "1",
    reason="Opt-in CPU export integration using the locked export environment",
)
def test_rebuild_matches_distributed_gaussians(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene = Scene.read(ROOT / "configs/vla/nighttime_net.json")
    output = tmp_path / "rebuilt.usdz"
    subprocess.run(
        [str(ROOT / "scripts/prepare_vla.sh"), "--output", str(output)],
        cwd=ROOT,
        check=True,
        timeout=240,
    )
    monkeypatch.syspath_prepend(str(ROOT / "external/3dgrut"))
    importer: Any = importlib.import_module("threedgrut.export.importers")
    expected, caps = importer.NuRecUSDImporter().load(scene.composite)
    actual, rebuilt_caps = importer.NuRecUSDImporter().load(output)
    assert caps.sh_degree == rebuilt_caps.sh_degree
    for name in ("positions", "rotations", "scales", "densities", "albedo", "specular"):
        left, right = getattr(expected, name), getattr(actual, name)
        assert left.shape == right.shape
        assert np.allclose(left, right, atol=1e-6, rtol=1e-6), name
