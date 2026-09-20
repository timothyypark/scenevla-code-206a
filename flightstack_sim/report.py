"""Self-contained, offline trajectory viewer; no CDN or server required."""

import json
from pathlib import Path

from flightstack_sim.scoring import Array, Course


def write_viewer(path: Path, result: dict, traces: dict[str, Array], course: Course) -> None:
    payload = {
        "result": result,
        "gates": course.centres.tolist(),
        "normals": course.normals.tolist(),
        "names": course.names,
        "virtual": sorted(course.virtual),
        "inner": course.inner.tolist(),
        "outer": course.outer.tolist(),
        "obstacles": course.obstacles,
        **{key: traces[key][::3].round(4).tolist() for key in ("t", "position", "estimate", "reference")},
    }
    path.write_text(
        Path(__file__)
        .with_name("viewer.html")
        .read_text()
        .replace("PAYLOAD", json.dumps(payload).replace("</", "<\\/"))
    )
