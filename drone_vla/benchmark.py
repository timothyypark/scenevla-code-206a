"""Repeat fixed RC flights in one loaded splat scene; never pilot acceptance.

No waypoint controller or aircraft connection. A background publisher maintains
100 Hz while the benchmark samples GPU utilization and simulator telemetry.
"""

import argparse
import json
import logging
import os
import platform
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from drone_vla.inspect import validate
from drone_vla.transport import IDLE, Publisher


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--powered-seconds", type=float, default=65)
    parser.add_argument("--flight-seconds", type=float, default=2)
    parser.add_argument("--throttle", type=int, default=1320)
    parser.add_argument("--display-hz", type=float, default=25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--gate-layout", type=Path, help="Fixed PVC YAML for later matched GPU A/B runs"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.output.mkdir(parents=True, exist_ok=False)
    publisher = Publisher("external", 19610, 19611)
    halt = threading.Event()
    frame = IDLE.copy()
    state: dict[str, Any] = {}
    reset_requested = threading.Event()
    error: list[str] = []

    def publish() -> None:
        nonlocal state
        deadline = time.monotonic()
        try:
            while not halt.is_set():
                reset = reset_requested.is_set()
                if reset:
                    reset_requested.clear()
                publisher.send(
                    frame.copy(), reset=reset, input_state="automated_benchmark"
                )
                state = publisher.receive() or state
                deadline += 0.01
                halt.wait(max(0, deadline - time.monotonic()))
        except Exception as exc:
            logging.getLogger(__name__).exception("Benchmark publisher failed")
            error.append(repr(exc))

    thread = threading.Thread(target=publish, daemon=True)
    gpu_samples = []
    started = time.monotonic()
    powered = 0.0
    with (args.output / "simulator.log").open("w") as log:
        process = subprocess.Popen(
            [
                str(root / "scripts/run_vla.sh"),
                "--headless",
                "--pilot-camera",
                "--uptilt",
                "20",
                "--rates-config",
                "configs/vla/open_drone_rates.yaml",
                "--device",
                args.device,
                "--display-hz",
                str(args.display_hz),
                "--output",
                str(args.output / "run"),
                *(
                    ["--gate-layout", str(args.gate_layout.resolve())]
                    if args.gate_layout
                    else []
                ),
            ],
            cwd=root,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "SIM_STATE_PORT": "19610",
                "SIM_COMMAND_PORT": "19611",
                "PYTHONUNBUFFERED": "1",
            },
        )
        thread.start()
        next_gpu = started
        last_stamp = 0.0
        flight_started = 0.0
        reset_pending = False
        try:
            while powered < args.powered_seconds:
                now = time.monotonic()
                assert process.poll() is None, (
                    args.output / "simulator.log"
                ).read_text()
                assert not error, error
                assert now - started < 300 + 5 * args.powered_seconds, (
                    "Benchmark exceeded its wall-time budget"
                )
                if state.get("released") and now - state.get("wall", 0) < 0.2:
                    powered += max(0, state["stamp"] - last_stamp)
                    if not flight_started:
                        flight_started = now
                last_stamp = state.get("stamp", 0)
                if state.get("phase") == "waiting" and not state.get("arming_flags"):
                    reset_pending = False
                    frame[4] = 1800
                if state.get("armed") and not flight_started:
                    frame[2] = args.throttle
                if flight_started and now - flight_started >= args.flight_seconds:
                    frame[:] = IDLE
                if state.get("phase") == "ended":
                    frame[:] = IDLE
                    flight_started = 0.0
                    if not reset_pending:
                        reset_requested.set()
                        reset_pending = True
                if now >= next_gpu:
                    result = subprocess.run(
                        [
                            "nvidia-smi",
                            "--query-gpu=name,driver_version,memory.used,utilization.gpu",
                            "--format=csv,noheader,nounits",
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    parent = psutil.Process(process.pid)
                    memory = sum(
                        child.memory_info().rss
                        for child in [parent, *parent.children(recursive=True)]
                    )
                    gpu_samples.append(
                        {
                            "wall": now,
                            "data": result.stdout.strip(),
                            "process_tree_rss_mib": memory / 1024**2,
                        }
                    )
                    print(
                        f"Powered simulation {powered:.1f}/{args.powered_seconds:.1f}s; {state.get('fps', 0):.1f} FPS; {state.get('rtf', 0):.3f}x",
                        flush=True,
                    )
                    next_gpu = now + 5
                time.sleep(0.01)
        finally:
            frame[:] = IDLE
            time.sleep(0.15)
            halt.set()
            thread.join(timeout=2)
            publisher.close()
            process.send_signal(signal.SIGINT)
            process.wait(timeout=45)
    run = args.output / "run"
    reports = {
        episode.name: validate(episode)
        for episode in sorted(run.glob("episode_*"))
        if json.loads((episode / "summary.json").read_text())["samples"] > 1
    }
    result = {
        "scope": "Automated fixed-stick repeated flights, not human acceptance or USB verification",
        "platform": platform.platform(),
        "processor": platform.processor(),
        "gpu_samples": gpu_samples,
        "requested_powered_sim_s": args.powered_seconds,
        "observed_powered_sim_s": powered,
        "session": json.loads((run / "session.json").read_text()),
        "episodes": reports,
        "verdict": "NO-GO: physical transmitter, external display latency and human signoff remain required",
    }
    (args.output / "benchmark.json").write_text(json.dumps(result, indent=2))
    assert process.returncode == 0 and not result["session"]["error"]
    print(
        json.dumps(
            {
                "episodes": len(reports),
                "powered_sim_s": powered,
                "timing": result["session"]["timing"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
