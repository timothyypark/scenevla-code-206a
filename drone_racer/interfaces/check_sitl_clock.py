# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Compile the actual legacy and patched SITL clocks against controlled time."""

import argparse
import json
import subprocess
from pathlib import Path


def function(source: str, signature: str) -> str:
    start = source.index(signature)
    brace = source.index("{", start)
    depth = 1
    end = brace + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


def run(original: Path, patched: Path, output: Path) -> dict[str, int]:
    output.mkdir(parents=True, exist_ok=False)
    legacy = (original / "src/main/target/SITL/target.c").read_text()
    new = (patched / "src/main/target/SITL/target.c").read_text()
    prefix = """#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <pthread.h>
#include "sim_clock.h"
static uint64_t nowNs = 0;
static uint64_t nanos64_real(void) { return nowNs; }
static double legacyRate = 1.0;
static bool lockstepEnabled = false;
static sitlClockState_t simClock = { .rate = 1.0 };
static pthread_mutex_t simClockLock = PTHREAD_MUTEX_INITIALIZER;
"""
    old_functions = "\n".join(
        function(legacy, f"uint64_t {name}(void)") for name in ["micros64", "millis64"]
    )
    old_functions = (
        old_functions.replace("micros64", "legacyMicros")
        .replace("millis64", "legacyMillis")
        .replace("simRate", "legacyRate")
    )
    new_functions = "\n".join(
        function(new, signature)
        for signature in [
            "static void setSimTime(double timestamp, double interval, bool reset)\n{",
            "uint64_t micros64(void)",
            "uint64_t millis64(void)",
        ]
    )
    test = """
int main(void) {
    nowNs = 1000000;
    assert(legacyMicros() == 1000 && legacyMillis() == 1);
    assert(micros64() == 1000 && millis64() == 1);
    nowNs = 10000000;
    assert(legacyMicros() == 10000);
    legacyRate = 0.1;
    sitlClockSetRate(&simClock, nowNs, 0.1);
    nowNs = 20000000;
    uint64_t beforeUs = legacyMicros();
    uint64_t beforeMs = legacyMillis();
    uint64_t afterUs = micros64();
    uint64_t afterMs = millis64();
    assert(beforeUs == 11000);
    assert(beforeUs / 1000 != beforeMs);
    assert(afterUs == 11000 && afterMs == 11);
    sitlClockSetRate(&simClock, nowNs, 2.0);
    nowNs = 25000000;
    assert(micros64() == 21000 && millis64() == 21);
    setSimTime(100.0, 0.002, true);
    nowNs = 27000000;
    assert(micros64() == 23000);
    setSimTime(100.002, 0.002, false);
    nowNs = 27000001; // queued datagrams one nanosecond apart
    setSimTime(100.004, 0.002, false);
    assert(micros64() >= 24999 && micros64() <= 25001);
    nowNs = 100000000; // no physics packets: bounded one-step prediction
    assert(micros64() >= 26999 && micros64() <= 27001);
    assert(millis64() >= 26 && millis64() <= 27);
    lockstepEnabled = true;
    setSimTime(100.010, 0.000125, false);
    const uint64_t lockstepStart = micros64();
    nowNs += 2000000000; // wall time alone cannot advance lockstep
    assert(micros64() == lockstepStart);
    for (int i = 1; i <= 1000; ++i) {
        nowNs += 80000 + (i % 13) * 27000;
        setSimTime(100.010 + i * 0.000125, 0.000125, false);
        const int64_t error = (int64_t)micros64() - (int64_t)lockstepStart - i * 125;
        assert(error >= -1 && error <= 1);
    }
    printf("{\\"legacy_microseconds\\":%lu,\\"legacy_milliseconds\\":%lu,\\"fixed_microseconds\\":%lu,\\"fixed_milliseconds\\":%lu}\\n",beforeUs,beforeMs,afterUs,afterMs);
    return 0;
}
"""
    source = output / "clock_check.c"
    source.write_text(prefix + old_functions + "\n" + new_functions + test)
    binary = output / "clock_check"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            "-I",
            str(patched / "src/main/target/SITL"),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    result = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    report = json.loads(result.stdout)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--patched", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.original, args.patched, args.output))
