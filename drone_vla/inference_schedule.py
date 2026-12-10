"""Own request timing, reply identity and the finite reference horizon for one episode."""

import time
from collections.abc import Callable

import numpy as np

from drone_vla.policy_worker import PolicyWorker
from drone_vla.waypoint_execution import Executor, Snapshot


class InferenceSchedule:
    def __init__(
        self,
        executor: Executor,
        worker: PolicyWorker,
        episode: str,
        instruction: str,
        mode: str,
        timeout: float,
        recording_end: float,
        min_query_period: float = 0.0,
    ):
        self.executor, self.worker, self.episode = executor, worker, episode
        self.instruction, self.mode, self.timeout = instruction, mode, timeout
        self.min_query_period = min_query_period
        self.recording_end = recording_end
        self.progress = self.sent_at = 0.0
        self.index = 0
        self.next_query = 1.0
        self.events: list[dict] = []
        self.error = ""
        self.finish_at = float("inf")

    def tick(
        self,
        now: float,
        pose: np.ndarray,
        speed: float,
        capture: Callable[[], np.ndarray],
    ) -> str:
        if now >= self.finish_at:
            return self.error or "recording complete"
        if self.error or self.progress >= self.recording_end:
            return ""
        snap = self.executor.pending
        if (
            snap is None
            and now + 1e-9 >= self.next_query
            and (self.mode == "continuous" or speed < 0.12)
        ):
            snap = Snapshot(self.episode, self.index, now, pose.copy())
            self.worker.submit(snap, capture(), self.instruction, self.progress)
            self.sent_at = time.monotonic()
            self.index += 1
            self.executor.pending = snap
        if snap is None:
            return ""
        reply = self.worker.poll(snap.index)
        # The caller owns *all* simulation ticks. Pausing here freezes the
        # controller, estimator, sensors, plant and FC while the worker lives on.
        while (
            reply is None
            and self.mode == "pause"
            and time.monotonic() - self.sent_at < self.timeout
        ):
            time.sleep(0.005)
            reply = self.worker.poll(snap.index)
        latency = time.monotonic() - self.sent_at
        if latency >= self.timeout:
            self.error = "inference timeout"
        elif reply is None:
            return ""
        else:
            self.error = reply.get("error", "")
        event = {
            "index": snap.index,
            "capture": snap.stamp,
            "stamp": now,
            "wall_latency_s": latency,
        }
        if self.error:
            self.executor.pending = None
            self.events.append({**event, "status": self.error})
            # Finish any accepted trajectory, brake to its endpoint and hold
            # for one sim second before ending the failed episode.
            self.finish_at = max(now, self.executor.end) + 1.0
            return ""
        assert reply is not None
        status = self.executor.accept(
            reply["episode"],
            reply["index"],
            np.asarray(reply["rows"]),
            now,
            pose,
            self.mode,
        )
        self.events.append({**event, "status": status, "rows": reply["rows"]})
        if status == "superseded":
            # Mailboxes deliver exactly one reply per request. A mismatched
            # envelope cannot be retried by polling the same file again.
            self.executor.pending = None
            self.error = "reply identity mismatch"
            self.finish_at = max(now, self.executor.end) + 1.0
            return ""
        stride = 1 / 3 if self.mode == "continuous" else 1.5
        if status == "accepted":
            self.progress += stride
            if self.progress >= self.recording_end - 1e-6:
                self.finish_at = self.executor.end + 1.0
                self.progress = self.recording_end
        self.next_query = (
            snap.stamp + stride
            if self.mode == "continuous"
            else max(
                max(now, self.executor.end) + 0.2, snap.stamp + self.min_query_period
            )
        )
        return ""
