"""Check all new runs and the overhead-camera margins before encoding any feed."""

import numpy as np

from docs.vla.evidence.warehouse_prisms.course import (
    NAMES,
    PHOTO_LAYOUT,
    PROTOCOL,
    ROOT,
    STUDY,
    VERIFY,
    geometry,
    read,
    scene,
)
from docs.vla.evidence.warehouse_prisms.results import score
from drone_vla.missions import Mission
from drone_vla.trajectory import dump_json


def main() -> None:
    assert PHOTO_LAYOUT
    mission = Mission(
        {
            "camera": {"resolution": [640, 360], "hfov_deg": 90},
            "attention": {"center_margin_fraction": 0.08},
        },
        scene(),
        geometry(),
        {},
    )
    graph = read(STUDY / "scene_graph.json")
    rows = []
    for trial in read(PROTOCOL):
        for backend in NAMES:
            folder = ROOT / backend / trial["task"]
            first = read(folder / "trace.json")[0]
            error = np.linalg.norm(np.subtract(first["p"], trial["start"][:3]))
            assert first["t"] == 0 and error < 1e-5, (folder, first)
            row = score(trial, backend, mission, graph)
            events = read(folder / "decisions.json")
            assert len(events) == row["requests"]
            assert all(e["capture"] == e["stamp"] for e in events)
            rows.append(row | {"start_error_m": float(error)})
    assert len(rows) == 22
    dump_json(VERIFY / "flight_checks.json", rows)


if __name__ == "__main__":
    main()
