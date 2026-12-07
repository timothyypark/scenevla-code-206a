"""Fit the final Qwen decoder block on phase-balanced expert examples, preserving the native model format."""

import argparse
import io
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from prismatic.models.load import load_vla
from prismatic.vla.scene_waypoints import load_scene_description, scene_instruction


def tune(
    sample: Path, release: Path, checkpoint: Path, output: Path, steps: int
) -> None:
    assert torch.cuda.is_available() and not output.exists()
    rng = np.random.default_rng(8026)
    torch.manual_seed(8026)
    model = load_vla(str(checkpoint)).to("cuda")
    model.eval().requires_grad_(False)
    # Update one existing transformer block. Keeping its native keys makes the
    # resulting checkpoint directly consumable by the original inference worker.
    layer = model.llm_backbone.llm.model.layers[-1]
    layer.requires_grad_(True).train()
    parameters = list(layer.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=1.5e-5)
    transform = model.vision_backbone.get_image_transform()
    tokenizer = model.llm_backbone.tokenizer
    description = load_scene_description(release)
    losses = []
    with ZipFile(sample) as z:
        examples = json.loads(z.read("examples.json"))
        stats = json.loads(z.read("train_statistics.json"))
        low, high = (np.asarray(stats["action"][k]) for k in ("q01", "q99"))
        assert np.all(high > low)
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for i in rng.choice(len(examples), 4, replace=False):
                row = examples[int(i)]
                with Image.open(io.BytesIO(z.read(row["image"]))) as frame:
                    pixels = {
                        k: v[None].to("cuda")
                        for k, v in transform(frame.convert("RGB")).items()
                    }
                action = np.clip(
                    (np.asarray(row["action"]) - low) * 2 / (high - low) - 1, -1, 1
                )
                answer = model.action_tokenizer(action)
                prompt = model.get_prompt_builder()
                lang = scene_instruction(
                    row["instruction"].lower(), row["pose"], description
                )
                prompt.add_turn(
                    "human", f"What action should the robot take to {lang}?"
                )
                prompt.add_turn("gpt", answer)
                ids = tokenizer(
                    prompt.get_prompt(), add_special_tokens=True, return_tensors="pt"
                ).input_ids.to("cuda")
                labels = ids.clone()
                # Match the native drone_scene_waypoint Qwen transform, including both end tokens.
                count = len(tokenizer(answer)["input_ids"])
                assert count == 12 and ids.shape[1] <= tokenizer.model_max_length
                labels[:, : -(count + 2)] = -100
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = model(
                        input_ids=ids,
                        attention_mask=torch.ones_like(ids),
                        pixel_values=pixels,
                        labels=labels,
                        use_cache=False,
                        return_dict=True,
                    )
                    loss = result.loss / 4
                assert torch.isfinite(loss)
                loss.backward()
                loss_sum += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss_sum)
            if step % 16 == 0:
                print(
                    f"update {step + 1}/{steps}, training loss {loss_sum:.4f}",
                    flush=True,
                )
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "model"
        (target / "checkpoints").mkdir(parents=True)
        weights = torch.load(
            checkpoint, map_location="cpu", mmap=True, weights_only=True
        )
        changed = 0
        for name, param in model.llm_backbone.named_parameters():
            if param.requires_grad:
                assert name in weights["model"]["llm_backbone"]
                weights["model"]["llm_backbone"][name] = param.detach().cpu()
                changed += param.numel()
        assert changed == sum(p.numel() for p in parameters)
        torch.save(weights, target / "checkpoints" / f"step-{steps:06}.pt")
        shutil.copyfile(checkpoint.parents[1] / "config.json", target / "config.json")
        (target / "dataset_statistics.json").write_text(
            json.dumps({"drone_scene_waypoint": stats}, indent=2)
        )
        (target / "training.json").write_text(
            json.dumps(
                {
                    "source": checkpoint.name,
                    "steps": steps,
                    "examples_per_update": 4,
                    "sample_bank": len(examples),
                    "trained_parameters": changed,
                    "loss": losses,
                },
                indent=2,
            )
        )
        target.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("sample", "release", "checkpoint", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--steps", type=int, default=128)
    a = p.parse_args()
    tune(a.sample, a.release, a.checkpoint, a.output, a.steps)
