#!/usr/bin/env python3
"""Create and verify a separate PointCloud2-only MCAP without changing its source."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import struct
import time

import rosbag2_py
import yaml

from apps.road_db.main import POINTCLOUD_TOPIC, load_bag_contract, resolve_bag_path


def input_snapshot(folder: Path, filenames: list[str]) -> dict:
    files = {}
    for name in ["metadata.yaml", *filenames]:
        stat = (folder / name).stat()
        files[name] = {
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns,
            "inode": stat.st_ino,
        }
    return {
        "metadata_sha256": hashlib.sha256((folder / "metadata.yaml").read_bytes()).hexdigest(),
        "files": files,
    }


def open_reader(folder: Path, topic: str):
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(folder), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    return reader


def add_digest(digest, timestamp: int, data: bytes) -> None:
    # The lengths make the timestamp/payload sequence unambiguous.
    digest.update(struct.pack("<QQ", timestamp, len(data)))
    digest.update(data)


def extract(source: Path, output: Path, topic: str, max_size: int) -> dict:
    contract = load_bag_contract(source, topic)
    source_info = yaml.safe_load((source / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    before = input_snapshot(source, contract["relative_files"])
    if output.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {output}")
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and output must be separate bag directories")
    output.parent.mkdir(parents=True, exist_ok=True)
    reader = open_reader(source, topic)
    topic_metadata = next(item for item in reader.get_all_topics_and_types() if item.name == topic)
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(
            uri=str(output), storage_id="mcap", max_bagfile_size=max_size, max_cache_size=0
        ),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    writer.create_topic(topic_metadata)
    digest = hashlib.sha256()
    count = payload_bytes = 0
    first_timestamp = last_timestamp = None
    started = last_progress = time.monotonic()
    status_path = output / "conversion_status.json"

    def progress(phase: str, processed: int, size: int, force: bool = False):
        nonlocal last_progress
        now = time.monotonic()
        if not force and now - last_progress < 10:
            return
        status = {
            "phase": phase,
            "frames": processed,
            "expected_frames": contract["message_count"],
            "payload_bytes": size,
            "elapsed_seconds": now - started,
        }
        temporary = status_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(status, indent=2) + "\n")
        temporary.replace(status_path)
        print(
            f"[INFO] {phase}: {processed:,}/{contract['message_count']:,} frames "
            f"({processed * 100 / max(contract['message_count'], 1):.1f}%), "
            f"{size / 1024**3:.2f} GiB, elapsed {now - started:.1f}s",
            flush=True,
        )
        last_progress = now

    try:
        progress("extract", 0, 0, True)
        try:
            while reader.has_next():
                name, data, timestamp = reader.read_next()
                if name != topic:
                    raise RuntimeError(f"Unexpected topic after filtering: {name}")
                writer.write(name, data, timestamp)
                add_digest(digest, timestamp, data)
                count += 1
                payload_bytes += len(data)
                first_timestamp = timestamp if first_timestamp is None else min(first_timestamp, timestamp)
                last_timestamp = timestamp if last_timestamp is None else max(last_timestamp, timestamp)
                progress("extract", count, payload_bytes)
        finally:
            writer.close()
            del writer
            del reader
        progress("extract", count, payload_bytes, True)
        if count != contract["message_count"]:
            raise RuntimeError(f"Frame count mismatch: expected {contract['message_count']}, read {count}")

        output_contract = load_bag_contract(output, topic)
        output_info = yaml.safe_load((output / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
        topics = output_info["topics_with_message_count"]
        if len(topics) != 1 or topics[0]["topic_metadata"]["name"] != topic:
            raise RuntimeError("Output contains unexpected topics")
        source_topic = next(item for item in source_info["topics_with_message_count"] if item["topic_metadata"]["name"] == topic)
        if source_topic != topics[0]:
            raise RuntimeError("Topic type, serialization, QoS or metadata count changed")
        if output_contract["message_count"] != count:
            raise RuntimeError("Output metadata frame count differs from the actual input count")
        if output_contract["start_ns"] != first_timestamp or output_contract["duration_ns"] != last_timestamp - first_timestamp:
            raise RuntimeError("Output metadata time range differs from copied timestamps")

        verify_reader = open_reader(output, topic)
        verified_digest = hashlib.sha256()
        verified_count = verified_bytes = 0
        for_topic = {item.name for item in verify_reader.get_all_topics_and_types()}
        if for_topic != {topic}:
            raise RuntimeError("Stored MCAP channel list contains unexpected topics")
        progress("verify", 0, 0, True)
        while verify_reader.has_next():
            name, data, timestamp = verify_reader.read_next()
            if name != topic:
                raise RuntimeError(f"Unexpected output topic: {name}")
            add_digest(verified_digest, timestamp, data)
            verified_count += 1
            verified_bytes += len(data)
            progress("verify", verified_count, verified_bytes)
        del verify_reader
        if (verified_count, verified_bytes, verified_digest.hexdigest()) != (count, payload_bytes, digest.hexdigest()):
            raise RuntimeError("Serialized-message/timestamp SHA-256 verification failed")
        if before != input_snapshot(source, contract["relative_files"]):
            raise RuntimeError("Source metadata or file identity/stat information changed during extraction")
        progress("verified", verified_count, verified_bytes, True)
        report = {
            "status": "verified",
            "created_at": datetime.now().astimezone().isoformat(),
            "source_bag": str(source),
            "output_bag": str(output),
            "operation": "copy only PointCloud2 serialized bytes and original bag timestamps",
            "topic": topic,
            "source_message_count": source_info["message_count"],
            "output_message_count": count,
            "excluded_topics": [item["topic_metadata"]["name"] for item in source_info["topics_with_message_count"] if item["topic_metadata"]["name"] != topic],
            "payload_bytes": payload_bytes,
            "first_timestamp_ns": first_timestamp,
            "last_timestamp_ns": last_timestamp,
            "duration_ns": last_timestamp - first_timestamp,
            "source_snapshot": before,
            "source_serialized_timestamps_sha256": digest.hexdigest(),
            "output_serialized_timestamps_sha256": verified_digest.hexdigest(),
            "output_files": output_contract["relative_files"],
            "verification": {
                "all_serialized_payloads_and_log_timestamps_match": True,
                "topic_type_serialization_qos_and_count_match": True,
                "only_requested_topic_present": True,
                "metadata_time_range_matches": True,
                "source_metadata_hash_and_file_stats_unchanged": True,
            },
            "elapsed_seconds": time.monotonic() - started,
        }
        (output / "topic_filter_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        (output / "README.md").write_text(
            "# LiDAR-only replay DB\n\n"
            f"Source: `{source}` (preserved).\n\n"
            f"Only `{topic}` is retained. All {count:,} serialized PointCloud2 messages and "
            "their original bag timestamps passed a complete SHA-256 reread verification. "
            "No point sampling or deserialization/re-encoding is performed. "
            "See `topic_filter_report.json` for provenance and verification.\n"
        )
        print(f"[OK] {count:,} unchanged LiDAR frames verified: {output}", flush=True)
        return report
    except BaseException as exc:
        if output.is_dir():
            status_path.write_text(json.dumps({"phase": "failed", "error": str(exc)}, indent=2) + "\n")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--topic", default=POINTCLOUD_TOPIC)
    parser.add_argument("--max-bag-size-gib", type=float, default=20)
    args = parser.parse_args()
    if args.max_bag_size_gib <= 0:
        parser.error("--max-bag-size-gib must be positive")
    extract(resolve_bag_path(str(args.source)), args.output.expanduser().resolve(), args.topic, round(args.max_bag_size_gib * 1024**3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
