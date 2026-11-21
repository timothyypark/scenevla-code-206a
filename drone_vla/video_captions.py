"""Grounded RGB object observations alongside verified flight language labels."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from drone_vla.episode_catalog import read_json, read_lines, write_catalog
from drone_vla.flight_media import recorded_images
from drone_vla.missions import ROOT
from drone_vla.synthetic_recording import digest
from drone_vla.trajectory import dump_json

MODEL_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
MODEL_PATH = ROOT / "external/qwen3_vl_2b"
INPUT_FORMAT = "independent_rgb_object_checks_v1"
PROMPT = 'Identify which of these objects are clearly visible in this image: DOG means the tan inflatable Christmas animal wearing a red coat; DINOSAUR means the green inflatable Christmas dinosaur; GATE means a white rectangular PVC gate. Include only objects actually visible. Do not describe motion. Return only JSON: {"visible_objects": [names from DOG, DINOSAUR, GATE]}. Use an empty list if none are clear.'
OBJECT_NAMES = {"DOG": "dog", "DINOSAUR": "dinosaur", "GATE": "PVC gate"}


def selected_frames(folder: Path) -> tuple[list[Image.Image], list[dict[str, Any]]]:
    rows = read_lines(folder / "physx/frames.jsonl")
    selected = set(
        np.linspace(0, len(rows) - 1, min(20, len(rows))).astype(int).tolist()
    )
    # Short observation/retreat phases can fall between uniform frame samples.
    for phase in read_json(folder / "mission.json")["phases"]:
        stamp = (phase["start_s"] + phase["end_s"]) / 2
        selected.add(int(np.argmin([abs(row["t_sim"] - stamp) for row in rows])))
    for event in read_json(folder / "physx/validation.json")["events"]:
        for stamp in (event["t_sim"] - 0.5, event["t_sim"], event["exit_t_sim"]):
            selected.add(int(np.argmin([abs(row["t_sim"] - stamp) for row in rows])))
    images, evidence = [], []
    for index, pixels in enumerate(recorded_images(folder / "physx", rows)):
        if index in selected:
            image = Image.fromarray(pixels[:, :, ::-1])
            image.thumbnail((384, 216))
            images.append(image)
            evidence.append({"frame_id": index, "t_sim": rows[index]["t_sim"]})
    return images, evidence


def observe_frames(
    processor: Any,
    model: Any,
    folder: Path,
    images: list[Image.Image],
    evidence: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    import torch

    visibility = read_lines(folder / "visibility/frames.jsonl")
    threshold = read_json(folder / "visibility/validation.json")[
        "minimum_visible_pixels"
    ]
    observations = []
    for start in range(0, len(images), 6):
        group = images[start : start + 6]
        prompts = [
            processor.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": PROMPT},
                        ],
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for image in group
        ]
        inputs = processor(
            text=prompts, images=group, padding=True, return_tensors="pt"
        ).to("cuda:0")
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        responses = processor.batch_decode(
            generated[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
        for frame, raw in zip(evidence[start : start + 6], responses, strict=True):
            assert raw.strip(), "Empty visual response; episode remains pending"
            try:
                parsed = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])[
                    "visible_objects"
                ]
                assert isinstance(parsed, list) and all(
                    name in OBJECT_NAMES for name in parsed
                )
                predicted = set(parsed)
                structured = True
            except (ValueError, KeyError, TypeError, AssertionError):
                predicted, structured = set(), False
            pixels = visibility[frame["frame_id"]]["pixels"]
            rendered = {
                name
                for name, count in zip(
                    OBJECT_NAMES, [pixels[1], pixels[2], max(pixels[3:])], strict=True
                )
                if count >= threshold
            }
            observations.append(
                {
                    **frame,
                    "raw_response": raw,
                    "structured": structured,
                    "model_visible_objects": sorted(predicted),
                    "rendered_visible_objects": sorted(rendered),
                    "confirmed_visible_objects": sorted(predicted & rendered),
                    "needs_review": not structured or predicted != rendered,
                }
            )
    return observations


def describe_observations(observations: list[dict[str, Any]]) -> str:
    groups: list[dict[str, Any]] = []
    for frame in observations:
        names = frame["confirmed_visible_objects"]
        if groups and groups[-1]["objects"] == names:
            groups[-1]["end_s"] = frame["t_sim"]
        else:
            groups.append(
                {"start_s": frame["t_sim"], "end_s": frame["t_sim"], "objects": names}
            )
    return "\n".join(
        f"{group['start_s']:.1f}–{group['end_s']:.1f} s: "
        + (
            ", ".join(OBJECT_NAMES[name] for name in group["objects"])
            or "no confident object identification"
        )
        + "."
        for group in groups
    )


def caption_batch(batch: Path) -> None:
    complete = read_json(batch / "collection_complete.json")
    assert complete["language_sha256"] == digest(batch / "language/episodes.jsonl")
    records = read_lines(batch / "language/episodes.jsonl")
    assert len(records) == complete["qualified"] and all(
        r["qualification"] == "simulation_qualified" for r in records
    )
    # Isolated compatibility packages; the shared Isaac installation is untouched.
    sys.path.insert(0, str(ROOT / "external/caption_python"))
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    source = read_json(MODEL_PATH / "SOURCE.json")
    implementation_sha256 = digest(Path(__file__))
    assert source["revision"] == MODEL_REVISION
    assert torch.cuda.is_available()
    assert torch.cuda.mem_get_info()[0] > 6 * 1024**3, (
        "Captioning requires 6 GiB free; other GPU work is preserved"
    )
    torch.set_num_threads(2)
    processor: Any = AutoProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model: Any = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL_PATH,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to("cuda:0")
        .eval()
    )
    output = batch / "video_language"
    output.mkdir(exist_ok=True)
    for record in records:
        folder = Path(record["source_episode"])
        result_path = output / f"{folder.name}.json"
        if result_path.exists():
            result = read_json(result_path)
            assert result["reference_sha256"] == record["reference_sha256"]
            assert result["model"] == source
            assert result["input_format"] == INPUT_FORMAT and result["prompt"] == PROMPT
            assert result["camera_frames_sha256"] == digest(
                folder / "physx/frames.jsonl"
            )
            assert result["lossless_rgb_sha256"] == digest(folder / "physx/rgb.mkv")
            assert result["visibility_frames_sha256"] == digest(
                folder / "visibility/frames.jsonl"
            )
        else:
            images, evidence = selected_frames(folder)
            started = time.monotonic()
            observations = observe_frames(processor, model, folder, images, evidence)
            disagreements = sum(frame["needs_review"] for frame in observations)
            result = {
                "episode_id": record["episode_id"],
                "reference_sha256": record["reference_sha256"],
                "model": source,
                "transformers_version": transformers.__version__,
                "torch_version": torch.__version__,
                "implementation_sha256": implementation_sha256,
                "inference": {
                    "dtype": "bfloat16",
                    "attention": "sdpa",
                    "do_sample": False,
                    "max_new_tokens": 64,
                    "image_max_size": [384, 216],
                },
                "input_format": INPUT_FORMAT,
                "prompt": PROMPT,
                "sampled_frames": evidence,
                "frame_observations": observations,
                "camera_frames_sha256": digest(folder / "physx/frames.jsonl"),
                "lossless_rgb_sha256": digest(folder / "physx/rgb.mkv"),
                "visibility_frames_sha256": digest(folder / "visibility/frames.jsonl"),
                "description": describe_observations(observations),
                "frames_needing_review": disagreements,
                "uncertainty": f"{disagreements}/{len(observations)} sampled frames disagree with rendered semantic evidence or need parsing review. Only jointly supported object identifications appear above. Motion and gate order come from verified execution events.",
                "inference_wall_s": time.monotonic() - started,
                "status": "preliminary_unreviewed",
                "full_video_reviewed": False,
                "basis": "Local object recognition on individual recorded RGB samples, checked against rendered semantic contributions. No model-generated motion or gate-order claims.",
            }
            dump_json(result_path, result)
        record["visual_caption"] = result
        record["label_provenance"]["automated_video_description"] = (
            "sampled_frames_complete"
        )
        print(
            "RGB_OBJECT_CHECK",
            folder.name,
            "review_frames",
            result["frames_needing_review"],
            flush=True,
        )
    write_catalog(output, records)
    dump_json(
        output / "complete.json",
        {
            "episodes": len(records),
            "records_sha256": digest(output / "episodes.jsonl"),
            "model": source,
            "review_status": "preliminary_unreviewed",
        },
    )


def caption_campaign(root: Path, gpu: str) -> None:
    plan = read_json(root / "campaign.json")
    for index in range(plan["requested"] // plan["batch_size"]):
        batch = root / f"batch_{index:03d}"
        while not (batch / "collection_complete.json").exists():
            assert not (root / "cpu_failure.json").exists(), "CPU qualification failed"
            assert not (root / "collection_failure.json").exists(), (
                "GPU collection failed"
            )
            time.sleep(5)
        if not (batch / "video_language/complete.json").exists():
            with (batch / "video_caption.log").open("w") as log:
                result = subprocess.run(
                    ["scripts/run_vla_captions.sh", "batch", "--root", str(batch)],
                    cwd=ROOT,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            assert result.returncode == 0, (
                f"Video description failed; see {batch / 'video_caption.log'}"
            )
        assert read_json(batch / "video_language/complete.json")[
            "records_sha256"
        ] == digest(batch / "video_language/episodes.jsonl")
        print("VIDEO_BATCH_COMPLETE", batch.name, flush=True)
    records = [
        r
        for p in sorted(root.glob("batch_*/video_language/episodes.jsonl"))
        for r in read_lines(p)
    ]
    assert len(records) == plan["requested"] and all(
        r["qualification"] == "simulation_qualified" and "visual_caption" in r
        for r in records
    )
    output = root / "video_language"
    output.mkdir(exist_ok=True)
    write_catalog(output, records)
    dump_json(
        root / "video_labels_complete.json",
        {
            "episodes": len(records),
            "records_sha256": digest(output / "episodes.jsonl"),
            "review_status": "preliminary_unreviewed",
            "full_videos_reviewed": False,
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["batch", "campaign"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    if args.command == "batch":
        caption_batch(args.root.resolve())
    else:
        try:
            caption_campaign(args.root.resolve(), args.gpu)
        except (AssertionError, OSError, RuntimeError) as exc:
            dump_json(args.root / "video_caption_failure.json", {"error": str(exc)})
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
