"""Loopback JSON/UDP, one owner, sample expiry and persistent stop/reset events.

Wire-compatible with the pinned sim.transport.Datagram. New publishers add a
monotonic clock, sequence and cumulative event counters; legacy external RC is
accepted only in auto/external mode. Ownership lasts until release or timeout.
"""

import json
import math
import os
import socket
import time
from typing import Any
from uuid import uuid4

IDLE = [1500, 1500, 1000, 1500, 1000, 1000, 1000, 1000]
COMMAND_PORT = int(os.environ.get("SIM_COMMAND_PORT", "9011"))
STATE_PORT = int(os.environ.get("SIM_STATE_PORT", "9010"))


class Publisher:
    def __init__(
        self, source: str, receive_port: int = STATE_PORT, send_port: int = COMMAND_PORT
    ) -> None:
        self.source, self.identity = source, uuid4().hex
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.1", receive_port))
        self.socket.setblocking(False)
        self.destination = ("127.0.0.1", send_port)
        self.seq, self.disarm_id, self.reset_id = 0, 0, 0
        self.was_armed = False

    def send(
        self, frame: list[int], *, reset: bool = False, **details: Any
    ) -> dict[str, Any]:
        if self.was_armed and frame[4] < 1600:
            self.disarm_id += 1
        self.was_armed = frame[4] >= 1600
        self.reset_id += int(reset)
        self.seq += 1
        packet = {
            "rc": frame,
            "source": self.source,
            "owner": self.identity,
            "seq": self.seq,
            "sample_wall": time.monotonic(),
            "disarm_id": self.disarm_id,
            "reset_id": self.reset_id,
            **details,
        }
        self.socket.sendto(
            json.dumps(packet, allow_nan=False).encode(), self.destination
        )
        return packet

    def receive(self) -> dict[str, Any]:
        latest = {}
        for _ in range(256):
            try:
                data, address = self.socket.recvfrom(65535)
            except BlockingIOError:
                break
            if address != self.destination:
                continue
            latest = json.loads(data)
        return latest

    def close(self) -> None:
        for _ in range(3):
            self.send(IDLE, release=True)
        self.socket.close()


class Receiver:
    def __init__(
        self,
        source: str = "auto",
        timeout: float = 0.2,
        port: int = COMMAND_PORT,
        state_port: int = STATE_PORT,
    ) -> None:
        self.source, self.timeout = source, timeout
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.1", port))
        self.socket.setblocking(False)
        self.destination = ("127.0.0.1", state_port)
        self.owner = ""
        self.address = ("", 0)
        self.seq = -1
        self.sample_at = float("-inf")
        self.received_at = float("-inf")
        self.disarm_id = self.reset_id = 0
        self.frame = IDLE.copy()
        self.packet: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        self.saw_low = False
        self.warning = "Waiting for a disarmed publisher"
        self.counts = {
            "received": 0,
            "superseded": 0,
            "rejected": 0,
            "competing": 0,
            "stale": 0,
        }

    def current(self, now: float) -> list[int]:
        return (
            self.frame.copy() if now - self.sample_at <= self.timeout else IDLE.copy()
        )

    def receive(self) -> dict[str, Any]:
        newest: dict[str, Any] = {}
        stop, reset = False, False
        for _ in range(256):
            try:
                payload, address = self.socket.recvfrom(65535)
            except BlockingIOError:
                break
            now = time.monotonic()
            self.counts["received"] += 1
            try:
                packet = json.loads(payload)
                assert isinstance(packet, dict)
                frame = packet["rc"]
                assert isinstance(frame, list) and 5 <= len(frame) <= 8
                assert all(type(v) is int and 1000 <= v <= 2000 for v in frame)
                source = packet.get("source", "external")
                assert source in ("hid", "keyboard", "external")
                assert self.source in ("auto", source)
                modern = "owner" in packet
                assert modern or source == "external"
                identity = packet["owner"] if modern else f"external:{address[1]}"
                assert isinstance(identity, str) and 0 < len(identity) <= 128
                stamp = packet["sample_wall"] if modern else now
                seq = packet["seq"] if modern else self.seq + 1
                assert type(stamp) in (int, float) and math.isfinite(stamp)
                assert type(seq) is int and seq >= 0
                disarm_id, reset_id = (
                    packet.get("disarm_id", 0),
                    packet.get("reset_id", 0),
                )
                assert all(type(v) is int and v >= 0 for v in (disarm_id, reset_id))
                assert isinstance(packet.get("metadata", {}), dict)
                if not 0 <= now - stamp <= self.timeout:
                    self.counts["stale"] += 1
                    continue
                expired = now - self.sample_at > self.timeout
                if (
                    self.owner
                    and (identity != self.owner or address != self.address)
                    and not expired
                ):
                    self.counts["competing"] += 1
                    continue
                if identity != self.owner or address != self.address:
                    assert frame[4] < 1600, "Acquire control with ARM off"
                    self.owner, self.address, self.seq = identity, address, -1
                    self.disarm_id, self.reset_id = disarm_id, 0
                    self.metadata = {}
                    self.saw_low = False
                assert (
                    seq > self.seq and stamp >= self.sample_at
                    if not expired
                    else seq > self.seq
                )
                if expired:
                    self.saw_low = False
                if frame[4] < 1600:
                    self.saw_low = True
                if frame[4] >= 1600 and not self.saw_low:
                    self.warning = "Move ARM off before arming"
                    frame = IDLE.copy()
                stop |= disarm_id > self.disarm_id or (
                    self.frame[4] >= 1600 and frame[4] < 1600
                )
                reset |= (
                    reset_id > self.reset_id or bool(packet.get("reset"))
                ) and frame[4] < 1600
                self.disarm_id, self.reset_id = (
                    max(disarm_id, self.disarm_id),
                    max(reset_id, self.reset_id),
                )
                self.seq, self.sample_at, self.received_at = seq, stamp, now
                self.frame = [*frame[:5], 1000, 1000, 1000]
                if "metadata" in packet:
                    self.metadata = packet["metadata"]
                self.packet = packet
                if newest:
                    self.counts["superseded"] += 1
                newest = {**packet, "received_wall": now, "sample_age_s": now - stamp}
                if packet.get("release") and frame[4] < 1600:
                    self.owner, self.saw_low = "", False
                    stop = True
            except (ValueError, TypeError, KeyError, AssertionError, OverflowError):
                self.counts["rejected"] += 1
        if stop:
            self.frame = IDLE.copy()
            self.saw_low = self.packet["rc"][4] < 1600
        if newest:
            newest.update(rc=self.frame.copy(), stop=stop, reset=reset)
        return newest

    def send(self, state: dict[str, Any]) -> None:
        state.update(
            owner=self.owner,
            applied_seq=self.seq,
            reset_ack=self.reset_id,
            input_age_s=max(0, time.monotonic() - self.sample_at)
            if self.seq >= 0
            else None,
            transport_counts=self.counts,
            verification_wall=self.metadata.get("live_verified_wall", 0),
        )
        self.socket.sendto(
            json.dumps(state, allow_nan=False).encode(), self.destination
        )

    def close(self) -> None:
        self.socket.close()
