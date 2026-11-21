"""Preliminary captions grounded in accepted execution and rendered target evidence."""

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from drone_vla.episode_catalog import label_record, read_json, read_lines, write_catalog
from drone_vla.flight_media import recorded_images
from drone_vla.missions import Mission


def object_name(name: str) -> str:
    return {"christmas_dog": "the dog", "christmas_dino": "the dinosaur"}[name]


def step_text(step: dict[str, Any], turned_around: bool) -> str:
    kind = step["type"]
    if kind in ("gate", "abort_gate"):
        text = f"fly through the {step['opening']} opening of gate {step['gate']}"
        return (
            "begin a misaligned approach, back away, realign, and " + text
            if kind == "abort_gate"
            else text
        )
    if kind == "stop":
        return "move to the stop location and hover"
    target = object_name(step["target"])
    view = step.get("view", "any")
    direction = {
        "any": "",
        "front": " from the front",
        "behind": " from behind",
        "side": " from the side",
        "above": " from above",
    }[view]
    if view in ("front", "behind", "side") and step.get("elevation_deg", 0) > 20:
        direction += " at an elevated viewpoint"
    actions = {
        "approach": f"approach {target}{direction} and observe it",
        "observe": f"look at {target}{direction}",
        "orbit": f"orbit {target} while keeping it in view",
        "find": f"start facing away, turn to find {target}, and observe it",
        "leave_return": f"observe {target}, move until it is out of view, then return and observe it again",
    }
    text = actions[kind]
    if step.get("distractor"):
        text += (
            f" while {object_name(step['distractor'])} remains visible as a distractor"
        )
    if turned_around and kind in ("approach", "observe"):
        text = "turn around, then " + text
    return text


def draft_episode(
    folder: Path, entry: dict[str, Any], mission: Mission
) -> dict[str, Any]:
    record = label_record(folder, entry, mission, True)
    assert record["qualification"] == "simulation_qualified"
    meta = read_json(folder / "mission.json")
    with np.load(folder / "physx/physics.npz", allow_pickle=False) as data:
        times = data["t_sim"]
        yaw = np.unwrap(
            Rotation.from_quat(np.roll(data["orientation_wxyz"], -1, axis=1)).as_euler(
                "ZYX"
            )[:, 0]
        )
    passages = read_json(folder / "physx/validation.json")["events"]
    segments: list[dict[str, Any]] = []
    for step in meta["mission"]["steps"]:
        phases = [p for p in meta["phases"] if p["task_step"] == step["id"]]
        start, end = phases[0]["start_s"], phases[-1]["end_s"]
        first, last = np.searchsorted(times, [start, end]).clip(0, len(times) - 1)
        angle = abs(np.rad2deg(yaw[last] - yaw[first]))
        if step["type"] in ("gate", "abort_gate"):
            assert any(
                e["gate"] == step["gate"]
                and e["opening"] == step["opening"]
                and start <= e["t_sim"] <= end
                for e in passages
            )
        segments.append(
            {
                "start_s": start,
                "end_s": end,
                "text": step_text(step, 150 <= angle <= 210),
            }
        )
    instruction = "; then ".join(s["text"] for s in segments)
    record["language"].update(
        instruction=instruction[:1].upper() + instruction[1:] + ".",
        outcome_description="Executed sequence: "
        + instruction
        + "; finished in a stable hover.",
        segments=segments,
    )
    record["label_provenance"] = {
        "status": "preliminary",
        "basis": "validated executed states, actual gate crossings and rendered target-contribution checks",
        "sampled_rgb_review": "pending",
        "full_video_reviewed": False,
        "note": "These are machine-generated evidence-based drafts, not a claim that a vision model watched the full video. Manual review remains required.",
    }
    rows = read_lines(folder / "physx/frames.jsonl")
    selected = sorted(
        {
            min(len(rows) - 1, round(t * meta["mission"]["rates"]["capture_hz"]))
            for s in segments
            for t in (s["start_s"], (s["start_s"] + s["end_s"]) / 2, s["end_s"])
        }
    )
    # Every action contributes sampled RGB; timing comes from the camera index.
    sheet = Image.new("RGB", (960, 204 * ((len(selected) + 2) // 3)), (20, 25, 30))
    draw = ImageDraw.Draw(sheet)
    positions = {frame: i for i, frame in enumerate(selected)}
    record["label_provenance"]["sampled_frame_ids"] = selected
    for i, pixels in enumerate(recorded_images(folder / "physx", rows)):
        if i in positions:
            row, col = divmod(positions[i], 3)
            sheet.paste(
                Image.fromarray(pixels[:, :, ::-1]).resize((320, 180)),
                (col * 320, row * 204 + 24),
            )
            draw.text(
                (col * 320 + 4, row * 204 + 4),
                f"{entry['mission']}  {rows[i]['t_sim']:.2f}s",
                fill="white",
            )
    sheet.save(folder / "language_contact_sheet.jpg", quality=92)
    record["label_provenance"]["contact_sheet"] = str(
        (folder / "language_contact_sheet.jpg").resolve()
    )
    return record


def draft_batch(batch: Path) -> dict[str, Any]:
    info = read_json(batch / "batch_manifest.json")
    qualified = read_json(batch / "qualification.json")
    assert qualified["qualified"] == qualified["requested"] == len(info["episodes"])
    records = [
        draft_episode(
            batch / e["folder"], e, Mission.read(Path(info["suite"]), e["mission"])
        )
        for e in info["episodes"]
    ]
    output = batch / "language"
    output.mkdir(exist_ok=False)
    return write_catalog(output, records)
