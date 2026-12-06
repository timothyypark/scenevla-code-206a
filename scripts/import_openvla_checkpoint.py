"""Import the complete three-epoch drone scene checkpoint from its training ZIP."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "destination", type=Path, nargs="?", default=Path("outputs/models/vla_12_5")
    )
    args = parser.parse_args()
    destination = args.destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    assert not destination.exists(), f"Choose a fresh model directory: {destination}"
    with (
        ZipFile(args.archive) as archive,
        tempfile.TemporaryDirectory(dir=destination.parent) as temp,
    ):
        run = Path(temp) / "run"
        (run / "checkpoints").mkdir(parents=True)
        config = json.loads(archive.read("config.json"))
        model = config["vla"]
        assert (
            model["type"]
            == "prism-qwen25-dinosiglip-224px+0_5b+mx-drone-scene-waypoint"
        )
        assert (
            model["data_mix"] == "drone_scene_waypoint"
            and model["action_tokenizer"] == "extra_action_tokenizer"
        )
        # The training VM stored an absolute path. This is its registered architecture
        # in the trainer fork, including the 256 extra action tokens.
        model["base_vlm"] = "prism-qwen25-extra-dinosiglip-224px+0_5b"
        (run / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        stats = archive.read("dataset_statistics.json")
        assert len(json.loads(stats)["drone_scene_waypoint"]["action"]["q01"]) == 12
        (run / "dataset_statistics.json").write_bytes(stats)
        (checkpoint,) = [name for name in archive.namelist() if name.endswith(".pt")]
        assert Path(checkpoint).name.startswith("step-011926-")
        with (
            archive.open(checkpoint) as src,
            (run / "checkpoints/step-011926.pt").open("wb") as dst,
        ):
            shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
        run.rename(destination)


if __name__ == "__main__":
    main()
