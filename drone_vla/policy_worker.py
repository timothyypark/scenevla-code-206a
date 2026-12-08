"""File IPC keeps model dependencies and blocking inference outside the flight loop."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from drone_vla.waypoint_execution import Snapshot
from drone_vla.waypoint_policy import atomic_json


class PolicyWorker:
    def __init__(self, folder: Path, process: subprocess.Popen):
        self.folder, self.process = folder, process

    @classmethod
    @contextmanager
    def start(
        cls, args: argparse.Namespace, folder: Path
    ) -> Generator["PolicyWorker", None, None]:
        folder.mkdir()
        env = os.environ.copy()
        interpreter = sys.executable
        if args.backend == "openvla":
            runtime = Path("outputs/openvla-runtime").resolve()
            interpreter = env.get("OPENVLA_PYTHON") or str(runtime / "venv/bin/python")
            assert Path(interpreter).is_file(), (
                "Run scripts/setup_openvla_inference.sh or set OPENVLA_PYTHON"
            )
            env.setdefault("PRISMATIC_DATA_ROOT", str(args.release.resolve().parent))
            if Path(interpreter) == runtime / "venv/bin/python":
                env.setdefault("HF_HUB_CACHE", str(runtime / "hub"))
                env.setdefault("HF_HUB_OFFLINE", "1")
                env.setdefault("OMP_NUM_THREADS", "4")
            # Isaac, USD and ROS libraries must not leak into the trainer interpreter.
            env.pop("LD_LIBRARY_PATH", None)
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        if args.backend != "gpt":
            env.pop("OPENAI_API_KEY", None)
        if args.backend == "codex":
            env.pop("CODEX_API_KEY", None)
            env.pop("CODEX_CI_API_KEY", None)
        command = [
            "uv",
            "run",
            "--no-project",
            "--python",
            interpreter,
            "python",
            "-m",
            "drone_vla.waypoint_policy",
            "--backend",
            args.backend,
            "--delay",
            str(args.delay),
            "--release",
            str(args.release),
            "--recording",
            str(args.recording),
            "--model",
            args.model,
            "--timeout",
            str(args.timeout),
            "--model-device",
            args.model_device,
            "--mailbox",
            str(folder),
        ]
        if args.backend == "openvla" and args.checkpoint:
            command.extend(["--checkpoint", str(args.checkpoint)])
        if args.backend == "codex":
            command.extend(["--codex-prompt", args.codex_prompt])
        with (folder / "worker.log").open("w") as log:
            process = subprocess.Popen(
                command, env=env, stdout=log, stderr=log, start_new_session=True
            )
            try:
                deadline = time.monotonic() + 180
                while not (folder / "ready.json").exists():
                    assert process.poll() is None, (folder / "worker.log").read_text()[
                        -1500:
                    ]
                    assert time.monotonic() < deadline, "Model startup timed out"
                    time.sleep(0.05)
                yield cls(folder, process)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(3)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()

    def submit(
        self, snapshot: Snapshot, rgb: np.ndarray, instruction: str, replay_s: float
    ) -> None:
        prefix = self.folder / f"{snapshot.index:06d}"
        image = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        assert cv2.imwrite(
            str(prefix.with_suffix(".png")), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        )
        atomic_json(
            prefix.with_suffix(".request.json"),
            {
                **asdict(snapshot),
                "pose": snapshot.pose.tolist(),
                "instruction": instruction,
                "replay_s": replay_s,
            },
        )

    def poll(self, index: int) -> dict | None:
        assert self.process.poll() is None, "Inference worker exited"
        path = self.folder / f"{index:06d}.reply.json"
        return json.loads(path.read_text()) if path.exists() else None
