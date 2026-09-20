# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Measure first-touch recording latency under the process's NumPy page policy."""

import argparse
import gc
import json
import os
import resource
import time
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mib", type=int, default=1024)
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    widths = [1, 1, 1, 3, 3, 3, 3, 3, 1, 4, 8, 4]
    capacity = args.mib * 2**20 // (sum(widths) * 8)
    reports = []
    for trial in range(args.rounds):
        arrays = [np.empty((capacity, width)) for width in widths]
        samples = [np.arange(width, dtype=float) for width in widths]
        timings = np.empty((len(range(0, capacity, 64)), 2))
        slow = []
        gc.collect()
        before = resource.getrusage(resource.RUSAGE_SELF)
        for index, row in enumerate(range(0, capacity, 64)):
            wall, cpu = time.perf_counter(), time.thread_time()
            for array, sample in zip(arrays, samples, strict=True):
                array[row] = sample
            timings[index] = [time.perf_counter() - wall, time.thread_time() - cpu]
            if timings[index, 0] > 0.010:
                slow.append(
                    {
                        "row": row,
                        "wall_s": timings[index, 0],
                        "thread_cpu_s": timings[index, 1],
                    }
                )
        after = resource.getrusage(resource.RUSAGE_SELF)
        report = {
            "trial": trial,
            "writes": len(timings),
            "wall_s_p50_p99_max": np.percentile(timings[:, 0], [50, 99, 100]).tolist(),
            "thread_cpu_s_p50_p99_max": np.percentile(
                timings[:, 1], [50, 99, 100]
            ).tolist(),
            "minor_faults": after.ru_minflt - before.ru_minflt,
            "major_faults": after.ru_majflt - before.ru_majflt,
            "slow_writes": slow,
            "smaps_rollup": Path("/proc/self/smaps_rollup").read_text(),
        }
        reports.append(report)
        np.save(args.output / f"timings_{trial}.npy", timings)
        del arrays, array
        print(
            json.dumps({k: v for k, v in report.items() if k != "smaps_rollup"}),
            flush=True,
        )
    report = {
        "scope": "First-touch NumPy recording microbenchmark; no simulation, firmware or hardware. Twelve preallocated arrays match flight-record widths; every64th row is written to exercise page faults with bounded Python overhead.",
        "numpy": np.__version__,
        "kernel": os.uname().release,
        "numpy_madvise_hugepage": os.environ.get("NUMPY_MADVISE_HUGEPAGE", "default"),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "mib": args.mib,
        "widths": widths,
        "rounds": reports,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
