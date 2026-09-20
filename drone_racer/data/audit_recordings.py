# Copyright (c) 2026, C.K. Wolfe
# All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Read-only MCAP integrity and signal audit for the AIGP validation campaign.

Uses the upstream MCAP reader and ROS2 schema decoder. Incomplete recordings
retain explicitly quarantined prefixes; no repairs or interpolation occur.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from mcap.exceptions import McapError
from mcap.records import Channel, Chunk, DataEnd, Footer, Message, Schema
from mcap.stream_reader import CRCValidationError, StreamReader, breakup_chunk
from mcap_ros2.decoder import DecoderFactory, McapROS2DecodeError


def numeric_fields(value: Any, prefix: str = "") -> dict[str, float]:
    """Preserve numeric fields and array order without guessing units or frames."""
    if isinstance(value, (bool, int, float)):
        return {prefix: float(value)}
    if isinstance(value, (list, tuple, np.ndarray)):
        result = {}
        for index, item in enumerate(value):
            result.update(numeric_fields(item, f"{prefix}[{index}]"))
        return result
    result = {}
    if hasattr(value, "__slots__"):
        for key in value.__slots__:
            if key != "header" and not key.startswith("_"):
                result.update(
                    numeric_fields(getattr(value, key), f"{prefix}.{key}".lstrip("."))
                )
    return result


def percentiles(values: np.ndarray) -> dict[str, float | int]:
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {"finite_count": 0}
    return {
        "finite_count": len(finite),
        **dict(
            zip(
                ("min", "p01", "p50", "p95", "p99", "max"),
                np.percentile(finite, [0, 1, 50, 95, 99, 100]).tolist(),
                strict=True,
            )
        ),
    }


def audit(path: Path, output: Path) -> dict[str, Any]:
    started = time.monotonic()
    before = path.stat()
    schemas: dict[int, Schema] = {}
    channels: dict[int, Channel] = {}
    counts: Counter[int] = Counter()
    timestamps: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    payloads: dict[int, list[dict[str, float]]] = defaultdict(list)
    frames: dict[int, set[str]] = defaultdict(set)
    factory = DecoderFactory()
    chunks = checksummed_chunks = 0
    data_end_seen = footer_seen = data_crc_present = False
    errors: list[str] = []
    decode_errors: Counter[str] = Counter()
    last_progress = started

    def consume(record: Any) -> None:
        if isinstance(record, Schema):
            schemas[record.id] = record
        elif isinstance(record, Channel):
            channels[record.id] = record
        elif isinstance(record, Message):
            channel = channels[record.channel_id]
            schema = schemas[channel.schema_id]
            counts[channel.id] += 1
            stamp = 0
            # The upstream decoder represents image uint8 arrays as bytes. Read
            # headers through that decoder, then discard the pixels unchanged.
            try:
                decoder = factory.decoder_for(channel.message_encoding, schema)
                assert decoder is not None, f"no decoder for {schema.name}"
                message = decoder(record.data)
                if hasattr(message, "header"):
                    header = message.header
                    stamp = int(header.stamp.sec) * 10**9 + int(header.stamp.nanosec)
                    frames[channel.id].add(header.frame_id)
                if "Image" not in schema.name:
                    payloads[channel.id].append(numeric_fields(message))
            except (McapROS2DecodeError, ValueError, struct.error) as exc:
                decode_errors[f"{channel.topic}: {type(exc).__name__}: {exc}"] += 1
                if "Image" not in schema.name:
                    payloads[channel.id].append({})
            timestamps[channel.id].append(
                (record.log_time, record.publish_time, stamp, record.sequence)
            )

    with path.open("rb") as stream:
        reader = StreamReader(
            stream,
            emit_chunks=True,
            validate_crcs=True,
            record_size_limit=256 * 1024**2,
        )
        try:
            for record in reader.records:
                if isinstance(record, Chunk):
                    # breakup_chunk checks the complete chunk before consuming
                    # any of its records. A failing chunk is never admitted.
                    records = breakup_chunk(record, validate_crc=True)
                    chunks += 1
                    checksummed_chunks += int(record.uncompressed_crc != 0)
                    for member in records:
                        consume(member)
                elif isinstance(record, DataEnd):
                    data_end_seen = True
                    data_crc_present = record.data_section_crc != 0
                elif isinstance(record, Footer):
                    footer_seen = True
                else:
                    consume(record)
                now = time.monotonic()
                if now - last_progress >= 25:
                    print(
                        f"{path.parent.name}: {stream.tell() / before.st_size:.1%}, "
                        f"{sum(counts.values())} messages",
                        flush=True,
                    )
                    last_progress = now
        except (
            McapError,
            CRCValidationError,
            OSError,
            ValueError,
            struct.error,
        ) as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
        bytes_scanned = stream.tell()
    with path.open("rb") as stream:
        hasher = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            hasher.update(block)
        digest = hasher.hexdigest()
    after = path.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), (
        f"source changed during audit: {path}"
    )
    arrays: dict[str, np.ndarray] = {}
    topics: dict[str, Any] = {}
    for cid, channel in sorted(channels.items()):
        if not counts[cid]:
            continue
        key = f"channel_{cid}"
        clock = np.asarray(timestamps[cid], dtype=np.int64)
        arrays[f"{key}_timestamps_ns"] = clock
        columns = sorted({name for row in payloads[cid] for name in row})
        entry = {
            "schema": schemas[channel.schema_id].name,
            "messages": counts[cid],
            "array_key": key,
            "columns": columns,
            "frame_ids": sorted(frames[cid]),
            "log_interval_ms": percentiles(np.diff(clock[:, 0]) / 1e6),
            "log_reversals": int(np.sum(np.diff(clock[:, 0]) < 0)),
            "header_count": int(np.sum(clock[:, 2] > 0)),
        }
        header = clock[clock[:, 2] > 0]
        if len(header):
            entry["header_interval_ms"] = percentiles(np.diff(header[:, 2]) / 1e6)
            entry["record_age_ms"] = percentiles((header[:, 0] - header[:, 2]) / 1e6)
            entry["header_nonincreasing"] = int(np.sum(np.diff(header[:, 2]) <= 0))
        if columns:
            values = np.asarray(
                [
                    [row.get(col, float("nan")) for col in columns]
                    for row in payloads[cid]
                ],
                dtype=np.float64,
            )
            assert len(values) == len(clock)
            arrays[f"{key}_values"] = values
            entry["values"] = {
                col: percentiles(values[:, index]) for index, col in enumerate(columns)
            }
        topics[channel.topic] = entry
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / f"{path.parent.name}.npz", allow_pickle=False, **arrays
    )
    report = {
        "source": str(path),
        "bag": path.parent.name,
        "size_bytes": before.st_size,
        "sha256": digest,
        "audited_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": time.monotonic() - started,
        "bytes_scanned": bytes_scanned,
        "complete": data_end_seen and footer_seen and not errors,
        "quarantined": not (data_end_seen and footer_seen and not errors),
        "data_end_seen": data_end_seen,
        "footer_seen": footer_seen,
        "complete_chunks": chunks,
        "checksummed_chunks": checksummed_chunks,
        "data_section_crc_present_and_checked": data_crc_present,
        "summary_crc_checked": False,
        "errors": errors,
        "decode_errors": dict(decode_errors),
        "topics": topics,
        "timestamp_columns": [
            "log_time_ns",
            "publish_time_ns",
            "header_time_ns",
            "sequence",
        ],
        "image_header_decoded": True,
    }
    (output / f"{path.parent.name}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"DONE {path.parent.name}: complete={report['complete']}, "
        f"messages={sum(counts.values())}, errors={errors}",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--bags", nargs="+", help="Only audit these bag-directory names."
    )
    args = parser.parse_args()
    paths = sorted(
        args.root.glob("*/*.mcap"),
        key=lambda path: (not path.parent.name.startswith("sysid"), path.parent.name),
    )
    paths = [path for path in paths if not path.parent.name.startswith("_")]
    if args.bags:
        paths = [path for path in paths if path.parent.name in args.bags]
        assert set(args.bags) == {path.parent.name for path in paths}
    assert paths, f"no primary MCAP recordings under {args.root}"
    reports = []
    for path in paths:
        reports.append(audit(path, args.output))
        (args.output / "inventory.json").write_text(
            json.dumps(
                {"schema": "aigp.empirical-audit/1", "bags": reports},
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
