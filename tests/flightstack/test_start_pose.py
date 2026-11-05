"""Survey and checkpoint courses initialize the body for a clockwise departure."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from flightstack_sim.numeric import NumericPlant
from flightstack_sim.start_pose import pad_yaw

ROOT = Path(os.environ["FLIGHTSTACK_ROOT"])


@pytest.mark.parametrize("course", ["survey", "transformer"])
def test_pad_pose_agrees_with_body_axes_and_clockwise_course(course: str) -> None:
    if course == "survey":
        data = yaml.safe_load((ROOT / "config/perception/gate_map.yaml").read_text())
        position = np.array(data["start"]["position"])
        centers = np.array([gate["center"] for gate in data["gates"]])
        first = centers[0]
        yaw = data["start"]["yaw"]
        assert yaw == pytest.approx(pad_yaw(position, first))
    else:
        bundle = ROOT / "src/ml/models/costa_mesa_transformer/contract.json"
        data = json.loads(bundle.read_text())["course"]
        position = np.array(data["robot_init_pos"])
        keys = [str(key) for key in data["lap_order"] if key != data["start_element"]]
        centers = np.array([data["gates"][key]["pos"] for key in keys])
        first = centers[0]
        yaw = pad_yaw(position, first)
    plant = NumericPlant(
        ROOT / "calibrations/aigp_drone691460/dynamics/archer_b2_hw.yaml",
        position,
        yaw,
        0.0025,
    )
    forward = plant.rotation.apply([1.0, 0.0, 0.0])
    toward_first = first - position
    toward_first[2] = 0
    toward_first /= np.linalg.norm(toward_first)
    np.testing.assert_allclose(forward, toward_first, atol=1e-10)
    np.testing.assert_array_equal(plant.p, position)
    np.testing.assert_array_equal(plant.v, np.zeros(3))
    np.testing.assert_array_equal(plant.w, np.zeros(3))
    polygon = np.vstack([position, centers])[:, :2]
    following = np.roll(polygon, -1, axis=0)
    assert np.sum(polygon[:, 0] * following[:, 1] - polygon[:, 1] * following[:, 0]) < 0
