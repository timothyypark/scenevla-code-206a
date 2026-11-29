"""Bounded asynchronous RGB recording with original state and input timestamps."""

import json
import logging
import queue
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np


class ImageWriter:
    """Shared bounded frame writer; synthetic callers wait, manual callers may drop."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.queue_peak = 0
        self.images: queue.Queue[tuple[np.ndarray, dict[str, Any]] | None] = (
            queue.Queue(maxsize=8)
        )
        self.frame_id = 0
        self.dropped = 0
        self.written = 0
        self.error = ""
        self.worker = threading.Thread(target=self.write_images, daemon=True)
        self.worker.start()

    def enqueue(self, rgb: np.ndarray, metadata: dict[str, Any]) -> None:
        item = (rgb.copy(), metadata.copy())
        while self.worker.is_alive():
            assert not self.error, self.error
            try:
                self.images.put(item, timeout=0.1)
                self.queue_peak = max(self.queue_peak, self.images.qsize())
                return
            except queue.Full:
                continue
        assert False, self.error or "Image writer stopped"

    def finish_images(self) -> None:
        while self.worker.is_alive():
            try:
                self.images.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        self.worker.join()

    def write_frame(self, rgb: np.ndarray, metadata: dict[str, Any]) -> None:
        import cv2

        assert cv2.imwrite(
            str(self.folder / metadata["image"]), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        )

    def write_images(self) -> None:
        try:
            with (self.folder / "frames.jsonl").open("w") as frames:
                while True:
                    item = self.images.get()
                    if item is None:
                        return
                    rgb, metadata = item
                    started = time.monotonic()
                    self.write_frame(rgb, metadata)
                    metadata["encode_write_s"] = time.monotonic() - started
                    metadata["written_wall"] = time.monotonic()
                    frames.write(json.dumps(metadata) + "\n")
                    frames.flush()
                    self.written += 1
        except Exception as exc:
            logging.getLogger(__name__).exception("recording failed")
            self.error = repr(exc)


class Episode(ImageWriter):
    def __init__(self, folder: Path, manifest: dict[str, Any]) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "images").mkdir()
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
        self.events = (folder / "events.jsonl").open("w")
        self.inputs = (folder / "inputs.jsonl").open("w")
        self.samples: list[dict[str, Any]] = []
        super().__init__(folder)

    def event(self, name: str, stamp: float, **details: Any) -> None:
        self.events.write(
            json.dumps(
                {"event": name, "t_sim": stamp, "t_wall": time.monotonic(), **details}
            )
            + "\n"
        )
        self.events.flush()

    def input(self, message: dict[str, Any], stamp: float, received_at: float) -> None:
        self.inputs.write(
            json.dumps({"t_sim": stamp, "t_wall": received_at, "packet": message})
            + "\n"
        )

    def sample(
        self,
        state: Any,
        specific_force: np.ndarray,
        rc: list[int],
        motors: np.ndarray,
        *,
        input_seq: int = -1,
        input_age_s: float = -1,
        motor_age_s: float = -1,
    ) -> None:
        self.samples.append(
            {
                "t_sim": state.stamp,
                "t_wall": time.monotonic(),
                "position": state.position.copy(),
                "orientation_wxyz": state.orientation.copy(),
                "velocity": state.velocity.copy(),
                "body_rates": state.body_rates.copy(),
                "specific_force": specific_force.copy(),
                "rc": rc.copy(),
                "motors": motors.copy(),
                "input_seq": input_seq,
                "input_age_s": input_age_s,
                "motor_age_s": motor_age_s,
            }
        )

    def frame(
        self,
        rgb: np.ndarray,
        stamp: float,
        pose: np.ndarray,
        elapsed: float,
        *,
        camera: dict[str, Any] | None = None,
        mount: np.ndarray | None = None,
        input_seq: int = -1,
    ) -> None:
        metadata = {
            "frame_id": self.frame_id,
            "t_sim": stamp,
            "t_wall": time.monotonic(),
            "T_world_camera_optical": pose.tolist(),
            "capture_duration_s": elapsed,
            "image": f"images/{self.frame_id:08d}.png",
            "input_seq": input_seq,
        }
        if camera is not None and mount is not None:
            metadata.update(
                camera=deepcopy(camera), T_body_camera_optical=mount.tolist()
            )
        self.frame_id += 1
        try:
            self.images.put_nowait((rgb.copy(), metadata))
        except queue.Full:
            self.dropped += 1
            self.event(
                "frame_dropped",
                stamp,
                frame_id=metadata["frame_id"],
                reason="encoder_queue_full",
            )

    def close(self, outcome: str, stamp: float) -> dict[str, Any]:
        self.event("episode_end", stamp, outcome=outcome)
        self.finish_images()
        self.events.close()
        self.inputs.close()
        arrays = (
            {
                key: np.asarray([sample[key] for sample in self.samples])
                for key in self.samples[0]
            }
            if self.samples
            else {}
        )
        np.savez_compressed(self.folder / "telemetry.npz", **arrays)
        summary = {
            "outcome": outcome,
            "duration_sim_s": stamp,
            "samples": len(self.samples),
            "frames": self.written,
            "dropped_frames": self.dropped,
            "recording_error": self.error,
        }
        (self.folder / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary
