# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Physical training command/filter boundary versus actual Betaflight C code."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from drone_racer.dynamics.physical import (
    FirmwarePT3,
    PhysicalCommandContract,
    PhysicalCommands,
)
from drone_racer.interfaces.check_sitl_clock import function

SOURCE = Path(os.environ.get("AIGP_SITL_PATCHED", "/tmp/aigp-overnight-betaflight-443"))
pytestmark = pytest.mark.skipif(
    not SOURCE.is_dir(), reason="requires pinned Betaflight source"
)


def compile_and_run(tmp_path: Path, code: str, data: str) -> np.ndarray:
    path = tmp_path / "firmware.c"
    path.write_text(code)
    executable = tmp_path / "firmware"
    subprocess.run(["cc", str(path), "-lm", "-o", str(executable)], check=True)
    result = subprocess.run(
        [str(executable)], input=data, text=True, capture_output=True, check=True
    )
    return np.fromstring(result.stdout, sep="\n")


def test_shaped_collective_matches_compiled_rc_lookup(tmp_path: Path) -> None:
    source = (SOURCE / "src/main/fc/rc.c").read_text()
    initialization = function(
        source, "for (int i = 0; i < THROTTLE_LOOKUP_LENGTH; i++)"
    )
    lookup = function(source, "static int16_t rcLookupThrottle(int32_t tmp)")
    code = (
        """#include <stdint.h>
#include <stdio.h>
#define THROTTLE_LOOKUP_LENGTH 12
#define PWM_RANGE_MIN 1000
#define PWM_RANGE 1000
static int16_t lookupThrottleRC[THROTTLE_LOOKUP_LENGTH];
static struct { int thrMid8; int thrExpo8; } profile = {54,68};
static __typeof__(profile) *currentControlRateProfile = &profile;
"""
        + lookup
        + "\nint main(void) {\n"
        + initialization
        + r"""
    int rc;
    while (scanf("%d", &rc) == 1) printf("%d\n", rcLookupThrottle((rc-1050)*1000/950));
    return 0;
}
"""
    )
    channels = torch.full((351, 4), 1500, dtype=torch.int64)
    channels[:, 2] = torch.arange(1050, 1401)
    firmware = compile_and_run(
        tmp_path, code, "\n".join(map(str, channels[:, 2].tolist()))
    )
    commands = PhysicalCommands(PhysicalCommandContract(), "cpu")
    modeled = commands.rc_to_raw_setpoint(channels)[:, 3].numpy() * 1000 + 1000
    np.testing.assert_allclose(modeled, firmware, atol=0.0002, rtol=0)


def test_physics_step_pt3_matches_eight_actual_pid_updates(tmp_path: Path) -> None:
    source = (SOURCE / "src/main/common/filter.c").read_text()
    header = (SOURCE / "src/main/common/filter.h").read_text()
    declaration = re.search(
        r"typedef struct pt3Filter_s \{.*?\} pt3Filter_t;", header, re.DOTALL
    )
    assert declaration
    functions = "\n".join(
        function(source, signature)
        for signature in [
            "float pt3FilterGain(",
            "void pt3FilterInit(",
            "FAST_CODE float pt3FilterApply(",
        ]
    )
    code = "#include <stdio.h>\n#include <math.h>\n#define FAST_CODE\n#define M_PIf 3.14159265358979323846f\n"
    code += (
        declaration.group()
        + "\n"
        + functions
        + r"""
int main(void) {
    pt3Filter_t filter;
    pt3FilterInit(&filter, pt3FilterGain(15.0f, 0.00025f));
    float input, output;
    while (scanf("%f", &input) == 1) {
        for (int i=0;i<8;i++) output = pt3FilterApply(&filter,input);
        printf("%.9g\n",output);
    }
    return 0;
}
"""
    )
    values = np.sin(2 * np.pi * 8 * np.arange(500) * 0.002)
    firmware = compile_and_run(tmp_path, code, "\n".join(map(str, values)))
    modeled = []
    response = FirmwarePT3(1, 0.002, PhysicalCommandContract(), "cpu")
    for value in values:
        modeled.append(float(response.step(torch.full((1, 4), float(value)))[0, 0]))
    np.testing.assert_allclose(modeled, firmware, atol=2e-6, rtol=3e-6)


def test_collective_boost_and_linearization_match_compiled_firmware(
    tmp_path: Path,
) -> None:
    from drone_racer.dynamics.physical_collective import FirmwareCollective

    source = (SOURCE / "src/main/common/filter.c").read_text()
    header = (SOURCE / "src/main/common/filter.h").read_text()
    declarations = []
    for kind in ["pt1", "pt3"]:
        declaration = re.search(
            rf"typedef struct {kind}Filter_s \{{.*?\}} {kind}Filter_t;",
            header,
            re.DOTALL,
        )
        assert declaration
        declarations.append(declaration.group())
    functions = "\n".join(
        function(source, signature)
        for signature in [
            "float pt3FilterGain(",
            "void pt3FilterInit(",
            "FAST_CODE float pt3FilterApply(",
            "float pt1FilterGain(",
            "void pt1FilterInit(",
            "FAST_CODE float pt1FilterApply(",
        ]
    )
    pid = (SOURCE / "src/main/flight/pid.c").read_text()
    thrust = "\n".join(
        function(pid, signature)
        for signature in [
            "float pidCompensateThrustLinearization(",
            "float pidApplyThrustLinearization(",
        ]
    )
    code = (
        """#include <stdio.h>
#include <math.h>
#define FAST_CODE
#define M_PIf 3.14159265358979323846f
#define sq(x) ((x)*(x))
static struct { float thrustLinearization; float throttleCompensateAmount; } pidRuntime = {.4f,.32f};
"""
        + "\n".join(declarations)
        + "\n"
        + functions
        + "\n"
        + thrust
        + r"""
int main(void) {
    pt3Filter_t rc;
    pt1Filter_t boost;
    pt3FilterInit(&rc,pt3FilterGain(10.f,.00025f));
    pt1FilterInit(&boost,pt1FilterGain(15.f,.00025f));
    float input,output;
    while (scanf("%f",&input)==1) {
        for (int i=0;i<8;i++) {
            float throttle=pt3FilterApply(&rc,input);
            const float throttleHpf=throttle-pt1FilterApply(&boost,throttle);
            throttle=fminf(1.f,fmaxf(0.f,throttle+.5f*throttleHpf));
            output=pidApplyThrustLinearization(pidCompensateThrustLinearization(throttle));
        }
        printf("%.9g\n",output);
    }
    return 0;
}
"""
    )
    values = np.concatenate(
        [
            np.zeros(50),
            np.full(100, 0.3),
            np.full(100, 0.5),
            np.full(100, 0.1),
            0.3 + 0.2 * np.sin(2 * np.pi * 8 * np.arange(500) * 0.002),
        ]
    )
    firmware = compile_and_run(tmp_path, code, "\n".join(map(str, values)))
    response = FirmwareCollective(1, 0.002, PhysicalCommandContract(), "cpu")
    modeled = np.array(
        [float(response.step(torch.tensor([[v]], dtype=torch.float32))) for v in values]
    )
    np.testing.assert_allclose(modeled, firmware, atol=3e-6, rtol=4e-6)
