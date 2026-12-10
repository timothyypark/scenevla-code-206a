"""Check all new runs and the overhead-camera margins before encoding any feed."""

from docs.vla.evidence.warehouse_prisms.course import (
    NAMES,
    PHOTO_LAYOUT,
    PROTOCOL,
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
    rows = [score(t, b, mission, graph) for t in read(PROTOCOL) for b in NAMES]
    assert len(rows) == 22
    dump_json(VERIFY / "flight_checks.json", rows)


if __name__ == "__main__":
    main()
