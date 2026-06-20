#!/usr/bin/env python3
"""Export the live AI Grand Prix track as a 106B/OmniDrones `track_config`.

Coordinate conventions (verified against the live simulator on 2026-06-09 by
dumping raw track packets + telemetry side by side, see dump_track_raw.py):

  * Drone telemetry (LOCAL_POSITION_NED / ATTITUDE) is genuine NED
    (x north, y east, z DOWN — a parked drone reports z ~ +0.02).
  * Track-packet gate positions are FULL NED including z (down-positive).
    LIVE-PROBE VERIFIED 2026-06-10 (probe_obstacles.py g2hunt): gate 2
    credits at z_enu = -3.9 (= -packet_z + outer_h/2), NOT at +6.4. The
    Q1 course DESCENDS ~26 m into the city canyon. The previous "z is
    already up / the track climbs" reading was an unverified assumption
    that gate 1 (z ~ 0, where both signs coincide) could never falsify.
  * Vertical convention: packet position = bottom of the OUTER 2.7 m frame;
    the opening centre is z + 1.35 and the flyable INNER opening is only
    1.5 x 1.5 m (spec VADR-TS-002 3.7). LIVE-PROBE VERIFIED 2026-06-10
    (probe_obstacles.py convention/convention2): gate-1 frame hits at
    packet+0.05/+0.28/+2.37/+2.44, clean credits at +0.50..+1.66.
    Do NOT use --gate-z-bias at deployment; it aims into the frame.
  * The gate's THROUGH axis (flight direction) is its local +y axis, NOT
    +x: every Q1 gate quat is a +90 deg z-rotation and the rotated local
    +y points exactly along the start->gates direction the parked drone
    faces (ATTITUDE yaw = pi).

Output frame: proper z-up ENU via (x_ned, y_ned) -> (east=y_ned,
north=x_ned), z kept as-is. This is a PROPER rotation (det=+1, no
mirroring), so the trainer world frame is exactly the simulator world
frame and runtime telemetry converts with pos_enu = (y, x, -z)_ned.

The trainer treats the LAST configured gate as the finish line, so the
point-to-point qualifier track is emitted as-is (no loop closure) by
default.
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import time
from dataclasses import dataclass

from pymavlink import mavutil

ENCAPSULATED_TRACK_INFO_MSG_ID = 2
GATE_RECORD_FORMAT = "<Hfffffffff"
GATE_RECORD_SIZE = struct.calcsize(GATE_RECORD_FORMAT)
MAVLINK_CMD_SIM_RESET = 31000


@dataclass(frozen=True)
class GateInfo:
    gate_id: int
    position_raw: tuple[float, float, float]
    orientation_wxyz: tuple[float, float, float, float]
    width: float
    height: float


def quat_multiply(lhs, rhs):
    lw, lx, ly, lz = lhs
    rw, rx, ry, rz = rhs
    return (
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    )


def quat_rotate(quat, vec):
    pure = (0.0, vec[0], vec[1], vec[2])
    w, x, y, z = quat
    rotated = quat_multiply(quat_multiply(quat, pure), (w, -x, -y, -z))
    return (rotated[1], rotated[2], rotated[3])


def gate_position_enu(gate: GateInfo, gate_z_is_up: bool) -> tuple[float, float, float]:
    px, py, pz = gate.position_raw
    z_up = pz if gate_z_is_up else -pz
    return (py, px, z_up)


def gate_yaw_enu(gate: GateInfo, through_axis: str) -> float:
    axis = (0.0, 1.0, 0.0) if through_axis == "y" else (1.0, 0.0, 0.0)
    dx_ned, dy_ned, _ = quat_rotate(gate.orientation_wxyz, axis)
    # ENU direction components: east = d_y_ned, north = d_x_ned.
    return math.atan2(dx_ned, dy_ned)


def wait_for_heartbeat(connection, timeout_s: float) -> None:
    print("Waiting for simulator heartbeat...", file=sys.stderr, flush=True)
    heartbeat = connection.wait_heartbeat(timeout=timeout_s)
    if heartbeat is None:
        raise TimeoutError(
            "Timed out waiting for simulator heartbeat. If the simulator is "
            "running in the Wine/Podman container, run this exporter in the "
            "same network namespace, e.g. `make export-track`."
        )
    print(
        f"Connected to system {connection.target_system}, waiting for track packets...",
        file=sys.stderr,
        flush=True,
    )


def send_sim_reset(connection) -> None:
    """Restart the race session; the sim re-broadcasts track info on reset."""
    connection.mav.command_long_send(
        connection.target_system,
        connection.target_component,
        MAVLINK_CMD_SIM_RESET,
        0, 0, 0, 0, 0, 0, 0, 0,
    )
    print("Sent sim reset to trigger track broadcast.", file=sys.stderr, flush=True)


def receive_track_payload(connection, timeout_s: float) -> bytes:
    deadline = time.monotonic() + timeout_s
    track_chunks: dict[int, dict[int, bytes]] = {}
    expected_packets: dict[int, int] = {}

    while time.monotonic() < deadline:
        msg = connection.recv_match(blocking=False)
        if msg is None:
            time.sleep(0.01)
            continue

        msg_type = msg.get_type()
        if msg_type == "BAD_DATA":
            continue

        if msg_type == "DATA_TRANSMISSION_HANDSHAKE":
            transfer_id = int(msg.width)
            track_chunks[transfer_id] = {}
            expected_packets[transfer_id] = int(msg.packets)
            continue

        if msg_type != "ENCAPSULATED_DATA":
            continue

        raw_payload = bytes(msg.data)
        if not raw_payload:
            continue
        if raw_payload[0] != ENCAPSULATED_TRACK_INFO_MSG_ID:
            continue

        _, transfer_id = struct.unpack_from("<BH", raw_payload)
        if transfer_id not in expected_packets:
            continue

        track_chunks[transfer_id][int(msg.seqnr)] = raw_payload[3:]
        if len(track_chunks[transfer_id]) != expected_packets[transfer_id]:
            continue

        ordered = [
            track_chunks[transfer_id][i]
            for i in range(expected_packets[transfer_id])
        ]
        return b"".join(ordered)

    raise TimeoutError(
        "Timed out waiting for simulator track packets. Make sure the simulator is "
        "running and you have entered the qualifier/race session. The track is "
        "broadcast at session start; pass --send-reset to restart the session."
    )


def parse_track_payload(payload: bytes) -> list[GateInfo]:
    num_gates, = struct.unpack_from("<H", payload, 0)
    gates: list[GateInfo] = []
    offset = 2

    for _ in range(num_gates):
        unpacked = struct.unpack_from(GATE_RECORD_FORMAT, payload, offset)
        offset += GATE_RECORD_SIZE
        gates.append(
            GateInfo(
                gate_id=int(unpacked[0]),
                position_raw=tuple(float(v) for v in unpacked[1:4]),
                orientation_wxyz=tuple(float(v) for v in unpacked[4:8]),
                width=float(unpacked[8]),
                height=float(unpacked[9]),
            )
        )

    gates.sort(key=lambda g: g.gate_id)
    return gates


def render_track_yaml(
    gates: list[GateInfo],
    loop_close: bool,
    through_axis: str,
    gate_z_is_up: bool,
    pos_is_bottom_middle: bool,
) -> str:
    if not gates:
        raise ValueError("No gates were decoded from the simulator payload.")

    gate_height = sum(g.height for g in gates) / len(gates)
    gate_width = sum(g.width for g in gates) / len(gates)

    entries = [
        (gate_position_enu(g, gate_z_is_up), gate_yaw_enu(g, through_axis))
        for g in gates
    ]
    if loop_close and entries[0] != entries[-1]:
        entries.append(entries[0])

    lines = [
        "# Generated from the live AI Grand Prix simulator MAVLink track packets.",
        "# Frame: proper z-up ENU == the simulator world frame (no mirroring).",
        "#   gate pos = bottom-middle of the opening (trainer lifts by height/2)",
        f"#   gate yaw = heading of the fly-through direction (gate local +{through_axis} axis)",
        "# Telemetry converts as: pos_enu = (y, x, -z)_ned; yaw_enu = pi/2 - yaw_ned.",
        f"gate_width: {gate_width:.3f}",
        f"gate_height: {gate_height:.3f}",
        # Flyable INNER opening (official spec VADR-TS-002 3.7: 0.6 m solid
        # band inside the outer frame). The bridge's crossing/DSQ/trim
        # windows fall back to the OUTER dims when these keys are absent —
        # a regenerated YAML without them silently widens the credit window
        # from 1.5 m to the full frame.
        "gate_opening_width: 1.5",
        "gate_opening_height: 1.5",
        f"track_config_pos_is_bottom_middle: {'true' if pos_is_bottom_middle else 'false'}",
        "track_config:",
    ]

    for one_based_idx, ((x, y, z), yaw) in enumerate(entries, start=1):
        lines.extend(
            [
                f'  "{one_based_idx}":',
                f"    pos: [{x:.3f}, {y:.3f}, {z:.3f}]",
                f"    yaw: {yaw:.6f}",
            ]
        )

    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Listen to the official AI Grand Prix simulator and print a "
            "106B/OmniDrones-compatible track_config snippet."
        )
    )
    parser.add_argument("--host", default="127.0.0.1", help="Simulator UDP host.")
    parser.add_argument("--port", type=int, default=14550, help="Simulator MAVLink UDP port.")
    parser.add_argument(
        "--heartbeat-timeout",
        type=float,
        default=30.0,
        help="Seconds to wait for the initial simulator heartbeat.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Seconds to wait for track packets after heartbeat.",
    )
    parser.add_argument(
        "--send-reset",
        action="store_true",
        help="Restart the race session after connecting; the sim broadcasts "
        "the track at session start, so use this when the race is already "
        "running and no packets arrive.",
    )
    parser.add_argument(
        "--loop-close",
        action="store_true",
        help="Append a duplicate first gate at the end (circular tracks only; "
        "the Q1 qualifier is point-to-point so this is OFF by default).",
    )
    parser.add_argument(
        "--through-axis",
        choices=("y", "x"),
        default="y",
        help="Gate-local axis that points along the flight direction "
        "(verified 'y' for the Q1 simulator).",
    )
    parser.add_argument(
        "--gate-z",
        choices=("up", "down"),
        default="down",
        help="Whether the raw track-packet z is already up or true NED down. "
        "LIVE-PROBE VERIFIED 2026-06-10 (probe_obstacles.py g2hunt): it is "
        "NED DOWN — gate 2 credits at z_enu -3.9, not +6.4; the Q1 course "
        "DESCENDS ~26 m into the city canyon. The old 'up' default came "
        "from assuming the track climbs; gate 1 sits at z~0 where both "
        "signs coincide, which masked the error.",
    )
    parser.add_argument(
        "--pos-convention",
        choices=("bottom", "center"),
        default="bottom",
        help="What the raw gate position refers to. LIVE-PROBE VERIFIED "
        "2026-06-10 (probe_obstacles.py convention/convention2): bottom of "
        "the OUTER frame (opening centre = z + outer_height/2; frame hits "
        "at z+0.05/+0.28/+2.37, credits at +0.50..+1.66 on gate 1). "
        "Controls the emitted track_config_pos_is_bottom_middle flag.",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    connection = mavutil.mavlink_connection(f"udpin:{args.host}:{args.port}")
    wait_for_heartbeat(connection, timeout_s=args.heartbeat_timeout)
    if args.send_reset:
        send_sim_reset(connection)
    payload = receive_track_payload(connection, timeout_s=args.timeout)
    gates = parse_track_payload(payload)
    sys.stdout.write(
        render_track_yaml(
            gates,
            loop_close=args.loop_close,
            through_axis=args.through_axis,
            gate_z_is_up=args.gate_z == "up",
            pos_is_bottom_middle=args.pos_convention == "bottom",
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
