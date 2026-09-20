# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Compare the reserved-flight observation model with compiled firmware code."""

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/validation"))
from evaluate_motor_response import accelerometer_pt2

SOURCE = Path(os.environ.get("AIGP_SITL_PATCHED", "/tmp/aigp-overnight-betaflight-443"))


@pytest.mark.skipif(not SOURCE.is_dir(), reason="requires pinned Betaflight source")
def test_acceleration_observation_matches_actual_firmware(tmp_path: Path) -> None:
    source = (SOURCE / "src/main/common/filter.c").read_text()
    header = (SOURCE / "src/main/common/filter.h").read_text()
    declaration = re.search(
        r"typedef struct pt2Filter_s \{.*?\} pt2Filter_t;", header, re.DOTALL
    )
    assert declaration
    implementation = source[
        source.index("float pt2FilterGain(") : source.index("// PT3 Low Pass filter")
    ]
    harness = r"""
int main(void) {
    pt2Filter_t filter;
    pt2FilterInit(&filter, pt2FilterGain(10.0f, 0.001f));
    filter.state = filter.state1 = 9.81f;
    float input;
    while (scanf("%f", &input) == 1) printf("%.9g\n", pt2FilterApply(&filter, input));
    return 0;
}
"""
    code = tmp_path / "filter.c"
    code.write_text(
        "#include <math.h>\n#include <stdio.h>\n#define FAST_CODE\n"
        "#define M_PIf 3.14159265358979323846f\n"
        + declaration.group()
        + "\n"
        + implementation
        + harness
    )
    executable = tmp_path / "filter"
    subprocess.run(["cc", str(code), "-lm", "-o", str(executable)], check=True)
    time = np.arange(500) * 0.001
    force = 9.81 + 3 * np.sin(2 * np.pi * 8 * time) + 2 * (time > 0.2)
    result = subprocess.run(
        [str(executable)],
        input="\n".join(map(str, force)),
        text=True,
        capture_output=True,
        check=True,
    )
    firmware = np.fromstring(result.stdout, sep="\n")
    modeled = accelerometer_pt2(force[None], np.array([9.81]), 10.0)[0]
    np.testing.assert_allclose(modeled, firmware, rtol=2e-6, atol=5e-6)
