"""Opt-in checks against the recorded campaign and its exported TFDS release."""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest


def local_path(variable: str) -> Path:
    if variable not in os.environ:
        pytest.skip(f"Set {variable} to run the recorded-data integration check")
    return Path(os.environ[variable])


def test_recorded_waypoints_match_rlds() -> None:
    release = local_path("VLA_WAYPOINT_RELEASE")
    campaign = local_path("VLA_WAYPOINT_CAMPAIGN")
    import cv2
    import tensorflow_datasets as tfds
    from scipy.spatial.transform import Rotation

    from drone_vla.flight_media import recorded_images
    from drone_vla.synthetic_recording import states

    manifest = json.loads((release / "release.json").read_text())
    episodes = {row["id"]: row for row in manifest["episodes"]}
    dataset = tfds.builder_from_directory(str(release / "drone_waypoint/1.0.0"))
    assert {k: v.num_examples for k, v in dataset.info.splits.items()} == manifest[
        "split_episodes"
    ]
    for split in dataset.info.splits:
        flight = next(iter(dataset.as_dataset(split=split)))
        metadata = episodes[flight["episode_id"].numpy().decode()]
        assert metadata["split"] == split
        folder = campaign / metadata["source"] / "physx"
        state = states(folder)
        rows = [
            json.loads(line)
            for line in (folder / "frames.jsonl").read_text().splitlines()
        ]
        steps = list(flight["steps"].as_numpy_iterator())
        assert len(steps) == metadata["examples"] + 1
        assert steps[-1]["is_terminal"] and steps[-1]["tick"] == rows[-1]["tick"]
        active = steps[:-1]
        assert all(not step["is_last"] for step in active)
        ticks = np.array([step["tick"] for step in active])
        actions = np.stack([step["action"] for step in active])
        start, end = np.searchsorted(state["tick"], [ticks, ticks + 240])
        # Independently reconstruct each future world pose, including rotations through +/- pi.
        q = state["orientation_wxyz"][:, [1, 2, 3, 0]]
        yaw = Rotation.from_quat(q).as_euler("ZYX")[:, 0]
        headings = Rotation.from_euler("z", yaw[start, None])
        np.testing.assert_allclose(
            state["position"][start] + headings.apply(actions[:, :3]),
            state["position"][end],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            np.exp(1j * (yaw[start] + actions[:, 3])), np.exp(1j * yaw[end]), atol=1e-6
        )
        bgr = next(recorded_images(folder, rows))
        rgb = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        np.testing.assert_array_equal(active[0]["observation"]["image"], rgb)


def test_openvla_training_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    release = local_path("VLA_WAYPOINT_RELEASE")
    tokenizer_path = local_path("VLA_QWEN_TOKENIZER")
    import timm
    import torch
    from prismatic.conf.vla import VLAConfig
    from prismatic.models.backbones.llm.prompting.qwen_prompter import QwenPromptBuilder
    from prismatic.models.materialize import get_vision_backbone_and_transform
    from prismatic.vla.datasets import RLDSDataset
    from prismatic.vla.materialize import get_vla_dataset_and_collator
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, Qwen2TokenizerFast

    manifest = json.loads((release / "release.json").read_text())
    name = manifest["dataset"]
    dimensions = len(manifest["action"])
    config = VLAConfig.get_choice_class(
        "prism-qwen25-dinosiglip-224px+0_5b+mx-" + name.replace("_", "-")
    )()
    assert config.data_mix == name
    assert (
        config.global_batch_size
        == config.per_device_batch_size * config.expected_world_size
    )
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        local_files_only=True,
        padding_side="right",
        model_max_length=2048,
    )
    assert isinstance(tokenizer, Qwen2TokenizerFast)
    assert tokenizer.add_tokens([f"<|extra_{i}|>" for i in range(256)]) == 256
    # Use the backbone's real preprocessing without fetching unused vision weights.
    create_model = timm.create_model

    def local_model(name: str, *, pretrained: bool, **kwargs: Any) -> torch.nn.Module:
        return create_model(name, pretrained=False, **kwargs)

    monkeypatch.setattr(timm, "create_model", local_model)
    vision, transform = get_vision_backbone_and_transform(
        "dinosiglip-vit-so-224px", "resize-naive", 1
    )
    resolution = vision.default_image_resolution
    dataset, codec, collate = get_vla_dataset_and_collator(
        release,
        config.data_mix,
        transform,
        tokenizer,
        QwenPromptBuilder,
        resolution,
        shuffle_buffer_size=8,
        action_tokenizer=config.action_tokenizer,
    )
    stats = json.loads((release / "train_statistics.json").read_text())
    assert isinstance(dataset, RLDSDataset)
    assert len(dataset) == stats["num_transitions"]
    np.testing.assert_array_equal(
        dataset.dataset_statistics[config.data_mix]["action"]["q01"],
        stats["action"]["q01"],
    )
    raw = list(dataset.dataset.take(2).as_numpy_iterator())
    items = [dataset.batch_transform(step) for step in raw]
    batch = collate(items)
    training_batch = next(
        iter(DataLoader(dataset, batch_size=2, collate_fn=collate, num_workers=0))
    )
    assert training_batch["labels"].shape[0] == 2
    assert set(training_batch["pixel_values"]) == {"dino", "siglip"}
    assert batch["dataset_names"] == [name.encode()] * 2
    for image in batch["pixel_values"].values():
        assert image.shape == (2, 3, 224, 224) and torch.isfinite(image).all()
    for step, item, labels in zip(raw, items, batch["labels"], strict=True):
        tokens = labels[labels != -100].numpy()
        assert len(tokens) == dimensions + 2
        np.testing.assert_array_equal(
            tokens[-2:],
            tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]),
        )
        assert np.all(
            (tokens[:dimensions] > codec.action_token_begin_idx)
            & (tokens[:dimensions] < codec.action_token_end_idx)
        )
        np.testing.assert_allclose(
            codec.decode_token_ids_to_actions(tokens[:dimensions]),
            step["action"][-1],
            atol=1 / 255 + 1e-6,
        )
        assert step["task"][
            "language_instruction"
        ].decode().lower() in tokenizer.decode(item["input_ids"])

        if name == "drone_scene_waypoint":
            from prismatic.vla.scene_waypoints import describe_scene, scene_instruction

            graph = json.loads((release / "scene_graph.json").read_text())
            pose = step["observation"]["mocap_pose"][-1].copy()
            instruction = step["task"]["language_instruction"].decode().lower()
            prompt = tokenizer.decode(item["input_ids"])
            expected = scene_instruction(instruction, pose, describe_scene(graph))
            assert (
                expected in prompt
                and len(item["input_ids"]) < tokenizer.model_max_length
            )
            pose[0] += 1.0
            assert (
                scene_instruction(instruction, pose, describe_scene(graph))
                not in prompt
            )
            graph["portals"][0]["center"][2] += 1.0
            assert describe_scene(graph) not in prompt

    if os.getenv("VLA_CHECK_MODEL") == "1":
        from prismatic.models.backbones.llm.qwen25 import QWEN25_MODELS
        from prismatic.models.materialize import get_llm_backbone_and_tokenizer
        from prismatic.models.vlas.openvla import OpenVLA

        backbone_id = "qwen25-0_5b-extra"
        monkeypatch.setitem(
            QWEN25_MODELS[backbone_id], "hf_hub_path", str(tokenizer_path)
        )
        llm, model_tokenizer = get_llm_backbone_and_tokenizer(
            backbone_id, inference_mode=True
        )
        assert len(model_tokenizer) == len(tokenizer)
        model = OpenVLA(
            str(config.base_vlm),
            vision,
            llm,
            arch_specifier="no-align+fused-gelu-mlp",
            norm_stats=dataset.dataset_statistics,
            action_tokenizer=codec,
        )
        model.freeze_backbones("vla-train")
        model.to(device="cuda", dtype=torch.bfloat16)
        pixels = batch["pixel_values"]
        assert isinstance(pixels, dict)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(
                input_ids=batch["input_ids"].cuda(),
                labels=batch["labels"].cuda(),
                attention_mask=batch["attention_mask"].cuda(),
                pixel_values={key: value.cuda() for key, value in pixels.items()},
                use_cache=False,
            )
        assert torch.isfinite(output.loss)
        output.loss.backward()
        for module in (model.projector, llm):
            gradient = next(
                parameter.grad
                for parameter in module.parameters()
                if parameter.grad is not None
            )
            assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
        print(
            f"Two-example model check: loss={output.loss.item():.4f}, no optimizer step"
        )
        if name == "drone_scene_waypoint":
            from PIL import Image

            model.zero_grad(set_to_none=True)
            model.eval()
            step = raw[0]
            prediction = model.predict_scene_waypoints(
                Image.fromarray(step["observation"]["image_primary"][0]),
                step["task"]["language_instruction"].decode(),
                step["observation"]["mocap_pose"][0],
                dataset.batch_transform.scene_description,
            )
            assert prediction.shape == (3, 4) and np.isfinite(prediction).all()


def test_every_waypoint_against_physics_trace() -> None:
    release = local_path("VLA_WAYPOINT_RELEASE")
    campaign = local_path("VLA_WAYPOINT_CAMPAIGN")
    from io import BytesIO

    import cv2
    import tensorflow_datasets as tfds
    from PIL import Image
    from scipy.spatial.transform import Rotation

    from drone_vla.flight_media import recorded_images
    from drone_vla.waypoint_dataset import digest, qualified_flights, read

    manifest = read(release / "release.json")
    for file, expected in manifest["files"].items():
        assert digest(release / file) == expected, file
    info = {item["id"]: item for item in manifest["episodes"]}
    flights = {f.label["episode_id"]: f for f in qualified_flights(campaign)}
    assert info.keys() == flights.keys()
    seen: set[str] = set()
    builder = tfds.builder_from_directory(str(release / "drone_waypoint/1.0.0"))
    for split, count in manifest["split_examples"].items():
        actions = []
        ds = builder.as_dataset(
            split=split,
            decoders={"steps": tfds.decode.SkipDecoding()},
            read_config=tfds.ReadConfig(interleave_cycle_length=1, skip_prefetch=True),
        )
        for episode in ds.as_numpy_iterator():
            identity = episode["episode_id"].decode()
            flight, step = flights[identity], episode["steps"]
            assert (
                identity not in seen
                and flight.split == info[identity]["split"] == split
            )
            seen.add(identity)
            actual = step["action"][:-1]
            ticks = step["tick"][:-1]
            assert len(actual) == info[identity]["examples"]
            np.testing.assert_array_equal(
                ticks, np.arange(0, step["tick"][-1] - 239, 160)
            )
            assert (
                step["is_first"].sum()
                == step["is_last"].sum()
                == step["is_terminal"].sum()
                == 1
            )
            assert (
                step["is_first"][0] and step["is_last"][-1] and step["is_terminal"][-1]
            )
            assert set(step["language_instruction"]) == {
                flight.label["language"]["instruction"].encode()
            }
            folder = flight.path / "physx"
            rows = [
                json.loads(line)
                for line in (folder / "frames.jsonl").read_text().splitlines()
            ]
            assert step["tick"][-1] == rows[-1]["tick"]
            images = dict(zip(step["tick"], step["observation"]["image"], strict=True))
            for row, bgr in zip(rows, recorded_images(folder, rows), strict=True):
                if row["tick"] in images:
                    with Image.open(BytesIO(images.pop(row["tick"]))) as stored:
                        assert (
                            stored.format == "PNG"
                            and stored.mode == "RGB"
                            and stored.size == (224, 224)
                        )
                        expected = cv2.resize(
                            bgr, stored.size, interpolation=cv2.INTER_AREA
                        )[:, :, ::-1]
                        np.testing.assert_array_equal(
                            np.asarray(stored),
                            expected,
                            err_msg=f"{identity} tick {row['tick']}",
                        )
            assert not images, identity
            path = flight.path / "physx/physics.npz"
            assert digest(path) == flight.label["evidence"]["physics"]["sha256"]
            with np.load(path, allow_pickle=False) as trace:
                last = ticks + 240
                times, positions = trace["t_sim"], trace["position"]
                np.testing.assert_allclose(times[ticks], ticks / 480, rtol=0, atol=1e-6)
                np.testing.assert_allclose(times[last], last / 480, rtol=0, atol=1e-6)
                orientation = trace["orientation_wxyz"]
                yaw = Rotation.from_quat(
                    orientation[np.r_[ticks, last]][:, [1, 2, 3, 0]]
                ).as_euler("ZYX")[:, 0]
                start_yaw, end_yaw = np.split(yaw, 2)
                world = Rotation.from_euler("z", start_yaw[:, None]).apply(
                    actual[:, :3]
                )
                np.testing.assert_allclose(
                    world, positions[last] - positions[ticks], atol=1e-6
                )
                np.testing.assert_allclose(
                    np.exp(1j * (actual[:, 3] + start_yaw)),
                    np.exp(1j * end_yaw),
                    atol=1e-6,
                )
            actions.append(actual)
        values = np.concatenate(actions)
        assert len(values) == count
        if split == "train":
            stats = read(release / "train_statistics.json")
            assert stats["num_transitions"] == count
            np.testing.assert_allclose(
                stats["action"]["q01"], np.quantile(values, 0.01, axis=0)
            )
            np.testing.assert_allclose(
                stats["action"]["q99"], np.quantile(values, 0.99, axis=0)
            )
    assert seen == info.keys()


def test_pushed_vln_migration(tmp_path: Path) -> None:
    raw = local_path("VLA_LEGACY_RAW")
    import tensorflow_datasets as tfds
    from drone_vln.integrations.isaac_episode import convert_episode
    from scipy.spatial.transform import Rotation

    from drone_vla.migrate_vln_waypoints import migrate

    old, new = tmp_path / "v1", tmp_path / "rlds"
    convert_episode(raw, old, "Recorded simulator control check.", "test-session")
    migrate([(old, raw)], new)
    episode = next(
        iter(
            tfds.builder_from_directory(str(new / "drone_waypoint/1.0.0")).as_dataset(
                split="train"
            )
        )
    )
    steps = list(episode["steps"].as_numpy_iterator())
    data = json.loads((new / "release.json").read_text())
    assert data["qualification"] == "format_converted_only"
    assert data["episodes"][0]["group_id"] == "test-session"
    assert data["split_examples"] == {"train": len(steps) - 1} and len(steps) > 1
    with np.load(raw / "telemetry.npz") as telemetry:
        for step in steps[:-1]:
            time = step["tick"] / data["physics_hz"]
            ts = telemetry["t_sim"]
            ids = np.array([np.abs(ts - t).argmin() for t in (time, time + 0.5)])
            yaw = Rotation.from_quat(
                telemetry["orientation_wxyz"][ids][:, [1, 2, 3, 0]]
            ).as_euler("ZYX")[:, 0]
            world = Rotation.from_euler("z", yaw[0]).apply(step["action"][:3])
            np.testing.assert_allclose(
                world, np.diff(telemetry["position"][ids], axis=0)[0], atol=1e-6
            )
            np.testing.assert_allclose(
                np.exp(1j * (yaw[0] + step["action"][3])),
                np.exp(1j * yaw[1]),
                atol=1e-6,
            )
    with pytest.raises(AssertionError, match="Repeated source"):
        migrate([(old, raw), (old, raw)], tmp_path / "duplicate")
    assert not (tmp_path / "duplicate").exists()


def test_reviewed_export_preserves_flight_identity(tmp_path: Path) -> None:
    campaign = local_path("VLA_WAYPOINT_CAMPAIGN")
    import tensorflow_datasets as tfds

    from drone_vla.waypoint_dataset import export, qualified_flights, read

    flight, other = qualified_flights(campaign)[:2]
    revised = dict(
        flight.label["language"],
        review_status="reviewed",
        reviewer="integration fixture",
        instruction="Fixture instruction.",
    )
    catalog = tmp_path / "reviews.jsonl"
    records = [{**flight.label, "language": revised}, other.label]
    catalog.write_text("".join(json.dumps(r) + "\n" for r in records))
    output = tmp_path / "checked"
    export(campaign, output, 1, reviewed_catalog=catalog)
    assert read(output / "release.json")["split_episodes"] == {"train": 1}
    episode = next(
        iter(
            tfds.builder_from_directory(
                str(output / "drone_waypoint/1.0.0")
            ).as_dataset(split="train")
        )
    )
    assert episode["episode_id"].numpy().decode() == flight.label["episode_id"]
    assert (
        next(episode["steps"].as_numpy_iterator())["language_instruction"]
        == b"Fixture instruction."
    )
    records[0]["reference_sha256"] = "wrong flight"
    catalog.write_text("".join(json.dumps(r) + "\n" for r in records))
    with pytest.raises(AssertionError):
        export(campaign, tmp_path / "mismatch", 1, reviewed_catalog=catalog)
    assert not (tmp_path / "mismatch").exists()
