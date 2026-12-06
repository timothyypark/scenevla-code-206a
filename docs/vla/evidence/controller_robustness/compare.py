"""Plot flight outcomes only after matching the evaluation protocol and controls."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

# Keep the same family order as the original controller-suite report.
FAMILIES = {
    "approach_dog": "Approach the dog",
    "approach_dino": "Approach the dinosaur",
    "approach_front": "Approach from the front",
    "approach_behind": "Approach from behind",
    "approach_side": "Approach from the side",
    "observe_above": "Observe from above",
    "observe_behind": "Observe from behind",
    "observe_side": "Observe from the side",
    "ignore_distractor": "Observe with a distractor",
    "find_dog": "Turn and find the dog",
    "orbit_dino": "Orbit the dinosaur",
    "inspect_then_side": "Inspect, then take a side view",
    "leave_and_return": "Leave and return to the dog",
    "visit_dog_then_dino": "Visit the dog, then the dinosaur",
    "gate_pass": "Pass gate 1 lower",
    "abort_and_realign": "Abort, realign and pass",
    "gate_sequence": "Gate 1 lower, then gate 2 upper",
    "gate_two_then_one": "Gate 2 upper, then gate 1 lower",
    "gate_two_then_dog": "Gate 2 lower, then the dog",
    "visit_gate_stop": "Dog, gate 1 upper, then stop",
}


def outcome(score: dict) -> int:
    if score["success"]:
        return 0
    if score.get("collision"):
        return 2
    return 1 if score.get("reason") == "duration" else 3


def paired_outcomes(codex: list[dict], openvla: list[dict]) -> np.ndarray:
    reference = {row["episode"]: row.copy() for row in openvla}
    assert len(reference) == len(codex) == len(openvla)
    pairs = {}
    for row in codex:
        original = reference.pop(row["episode"])
        other = original.pop("openvla")
        assert original == {k: v for k, v in row.items() if k != "codex"}, (
            f"Mismatched protocol or controls for {row['episode']}"
        )
        key = (row["task"], row["seed"])
        assert key not in pairs
        pairs[key] = [outcome(row["codex"]), outcome(other)]
    assert set(pairs) == {(f, seed) for f in FAMILIES for seed in (43, 79)}
    return np.array([pairs[f, 43] + pairs[f, 79] for f in FAMILIES])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codex", type=Path)
    parser.add_argument("openvla", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cells = paired_outcomes(
        json.loads(args.codex.read_text()), json.loads(args.openvla.read_text())
    )
    fig, ax = plt.subplots(figsize=(8.2, 8.7), layout="constrained")
    colors = ListedColormap(["#c8e9d9", "#efede8", "#f7c6ab", "#dccce7"])
    ax.imshow(cells, cmap=colors, vmin=-0.5, vmax=3.5, aspect="auto")
    labels = ("Pass", "Miss", "Contact", "Interrupted")
    for (row, col), value in np.ndenumerate(cells):
        ax.text(col, row, labels[value], ha="center", va="center", fontsize=9)
    ax.set_xticks(range(4), ["Codex\n43", "OpenVLA\n43", "Codex\n79", "OpenVLA\n79"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(FAMILIES)), list(FAMILIES.values()))
    ax.tick_params(length=0, pad=6)
    ax.axvline(1.5, color="white", linewidth=4)
    for boundary in (8.5, 13.5):
        ax.axhline(boundary, color="white", linewidth=4)
    ax.spines[:].set_visible(False)
    ax.set_title("Closed-loop mission outcomes by model and start seed", pad=12)
    ax.set_xlabel(
        "Miss means an unmet goal at the time limit. Contact includes clearance stops."
    )
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
