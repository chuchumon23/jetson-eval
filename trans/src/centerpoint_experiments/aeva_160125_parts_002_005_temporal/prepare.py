#!/usr/bin/env python3
"""Freeze 160125 Parts 2-5 into a chronological 60/20/20 cohort.

Part 1 is deliberately out of scope.  The complete Parts 2-5 source timeline
is split 60/20/20 before exclusions.  A frame missing any of the three target
classes is retained for audit but excluded from every loader so an occluded
Sign cannot silently become a negative training example.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np


CLASSES = ["Car", "Pedestrian", "Sign"]
FEATURES = ["x", "y", "z", "intensity", "velocity"]
BOX_KEYS = ["x", "y", "z", "length", "width", "height", "yaw"]
SPLITS = ["train", "val", "test"]
ALL_ROLES = [*SPLITS, "ignore_occluded"]
PARTS = {
    "part_002": (1000, 1999),
    "part_003": (2000, 2999),
    "part_004": (3000, 3999),
    "part_005": (4000, 4581),
}
EXPECTED_FRAME_COUNT = 3582
TRAIN_LAST = 3148
VAL_LAST = 3864


def nominal_split(frame_id: str) -> str:
    numeric = int(frame_id)
    if numeric <= TRAIN_LAST:
        return "train"
    if numeric <= VAL_LAST:
        return "val"
    return "test"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def read_pcd(path: Path) -> np.ndarray:
    """Read binary scalar PCD and return Nx5 [x,y,z,intensity,velocity]."""
    with path.open("rb") as stream:
        header = {}
        for _ in range(80):
            parts = stream.readline().decode("ascii").strip().split()
            if not parts or parts[0].startswith("#"):
                continue
            header[parts[0]] = parts[1:]
            if parts[0] == "DATA":
                break
        else:
            raise ValueError(f"PCD DATA header missing: {path}")
        if header["DATA"] != ["binary"] or any(int(v) != 1 for v in header["COUNT"]):
            raise ValueError(f"Only binary scalar PCD fields are supported: {path}")
        kinds = {"F": "f", "I": "i", "U": "u"}
        dtype = np.dtype([
            (name, "<" + kinds[kind] + size)
            for name, kind, size in zip(header["FIELDS"], header["TYPE"], header["SIZE"])
        ])
        count = int(header["POINTS"][0])
        payload = stream.read()
    if len(payload) != count * dtype.itemsize:
        raise ValueError(f"PCD payload size mismatch: {path}")
    records = np.frombuffer(payload, dtype=dtype)
    points = np.column_stack([records[name] for name in FEATURES]).astype(np.float32)
    if not np.isfinite(points).all():
        raise ValueError(f"Non-finite selected point feature: {path}")
    return points


def load_rows(source: Path):
    rows = []
    source_datasets = {}
    original_fields = None
    for part_name, (first, last) in PARTS.items():
        part = source / part_name
        dataset = json.loads((part / "dataset.json").read_text(encoding="utf-8"))
        source_datasets[part_name] = dataset["dataset_id"]
        fields = dataset["sensors"][0]["point_columns"]
        if original_fields is None:
            original_fields = fields
        elif fields != original_fields:
            raise ValueError(f"Point field contract differs in {part_name}")
        expected_ids = [f"{value:06d}" for value in range(first, last + 1)]
        pcds = sorted((part / "lidar").glob("*.pcd"))
        if [path.stem for path in pcds] != expected_ids:
            raise ValueError(f"Unexpected PCD coverage in {part_name}")
        provenance = {}
        with (part / "provenance/frames.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                provenance[row["frame_id"]] = row
        if set(provenance) != set(expected_ids):
            raise ValueError(f"Provenance does not cover {part_name}")
        for fid in expected_ids:
            label_path = part / "annotations/lidar_label_tool" / f"{fid}.json"
            if not label_path.is_file():
                raise ValueError(f"Missing saved label: {fid}")
            label = json.loads(label_path.read_text(encoding="utf-8"))
            if label.get("frame_id") != fid or label.get("dataset_id") != dataset["dataset_id"]:
                raise ValueError(f"Label/source binding mismatch: {fid}")
            objects = label.get("objects", [])
            names = Counter(obj.get("class_name") for obj in objects)
            exclusions = label.get("annotation_exclusions", []) or []
            nominal = nominal_split(fid)
            if names == Counter(CLASSES):
                split = nominal
            elif names == Counter({"Car": 1, "Pedestrian": 1}):
                split = "ignore_occluded"
            else:
                raise ValueError(f"Unsupported incomplete label pattern: {fid} {names}")
            for obj in objects:
                box = obj.get("box3d", {})
                for key in BOX_KEYS:
                    value = box.get(key)
                    if not isinstance(value, (int, float)) or not math.isfinite(value):
                        raise ValueError(f"Invalid {key} in {fid}")
                if any(float(box[key]) <= 0 for key in ("length", "width", "height")):
                    raise ValueError(f"Non-positive box dimension in {fid}")
            source_meta = provenance[fid]
            pcd = part / source_meta["path"]
            if sha(pcd) != source_meta["pcd_sha256"]:
                raise ValueError(f"PCD hash mismatch: {fid}")
            boxes = {obj["class_name"]: obj["box3d"] for obj in objects}
            rows.append(dict(
                frame_id=fid, part=part_name, split=split,
                nominal_split=nominal,
                original_dataset_id=dataset["dataset_id"],
                objects=objects, exclusions=exclusions,
                distances_m={
                    name: math.hypot(float(box["x"]), float(box["y"]))
                    for name, box in boxes.items()
                },
                header_stamp_ns=int(source_meta["header_stamp_ns"]),
                source_pcd=pcd,
                source_pcd_relative=f"{part_name}/{source_meta['path']}",
                source_pcd_sha256=source_meta["pcd_sha256"],
                source_label=label_path,
                source_label_sha256=sha(label_path),
            ))
    if len(rows) != EXPECTED_FRAME_COUNT:
        raise ValueError(f"Expected {EXPECTED_FRAME_COUNT} frames, got {len(rows)}")
    expected_all = [f"{value:06d}" for value in range(1000, 4582)]
    if [row["frame_id"] for row in rows] != expected_all:
        raise ValueError("Parts 2-5 are not a contiguous 001000..004581 sequence")
    return source_datasets, original_fields, rows


def distribution(rows, role: str) -> dict:
    selected = [row for row in rows if row["split"] == role]
    return {
        "frame_count": len(selected),
        "first_frame": selected[0]["frame_id"] if selected else None,
        "last_frame": selected[-1]["frame_id"] if selected else None,
        "class_counts": dict(Counter(
            obj["class_name"] for row in selected for obj in row["objects"]
        )),
        "distance_m": {
            cls: ({
                "min": min(values), "max": max(values),
                "mean": float(np.mean(values)),
            } if (values := [row["distances_m"][cls] for row in selected
                             if cls in row["distances_m"]]) else None)
            for cls in CLASSES
        },
    }


def prepare(source: Path, output: Path, plan_only: bool = False) -> None:
    source_datasets, original_fields, rows = load_rows(source)
    summary = {role: distribution(rows, role) for role in ALL_ROLES}
    print(json.dumps({"source_frames": len(rows), "usable": summary},
                     ensure_ascii=False, indent=2), flush=True)
    if plan_only:
        return
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name + ".preparing-", dir=output.parent))
    try:
        for name in ("points", "labels", "source_labels", "original_labels", "ImageSets"):
            (staging / name).mkdir()
        split_ids = {role: [] for role in ALL_ROLES}
        class_counts = {role: Counter() for role in ALL_ROLES}
        records = []
        source_label_hashes = {row["frame_id"]: row["source_label_sha256"] for row in rows}
        for number, row in enumerate(rows, 1):
            fid, role = row["frame_id"], row["split"]
            points = read_pcd(row["source_pcd"])
            np.save(staging / f"points/{fid}.npy", points, allow_pickle=False)
            objects = [dict(
                id=obj["id"], class_name=obj["class_name"], box3d=obj["box3d"],
                attributes=obj.get("attributes", {}),
            ) for obj in row["objects"]]
            write_json(staging / f"source_labels/{fid}.json", dict(
                frame_id=fid, reference_frame="aeva", objects=objects,
                annotation_exclusions=row["exclusions"],
                original_dataset_id=row["original_dataset_id"],
                source_label_sha256=row["source_label_sha256"],
            ))
            shutil.copyfile(row["source_label"], staging / f"original_labels/{fid}.json")
            with (staging / f"labels/{fid}.txt").open("x", encoding="utf-8") as stream:
                for obj in objects:
                    stream.write(" ".join(
                        f"{float(obj['box3d'][key]):.12g}" for key in BOX_KEYS
                    ) + f" {obj['class_name']}\n")
            split_ids[role].append(fid)
            class_counts[role].update(obj["class_name"] for obj in objects)
            records.append(dict(
                frame_id=fid, source_part=row["part"], split=role,
                nominal_split=row["nominal_split"], distances_m=row["distances_m"],
                header_stamp_ns=row["header_stamp_ns"], point_count=len(points),
                source_pcd_path=row["source_pcd_relative"],
                source_pcd_sha256=row["source_pcd_sha256"],
                source_label_sha256=row["source_label_sha256"],
                points_sha256=sha(staging / f"points/{fid}.npy"),
                label_txt_sha256=sha(staging / f"labels/{fid}.txt"),
                canonical_label_sha256=sha(staging / f"source_labels/{fid}.json"),
                object_counts=dict(Counter(obj["class_name"] for obj in objects)),
                annotation_exclusion_count=len(row["exclusions"]),
            ))
            if number % 100 == 0 or number == len(rows):
                print(f"Frozen {number}/{len(rows)} frames", flush=True)
        for role, ids in split_ids.items():
            (staging / f"ImageSets/{role}.txt").write_text(
                "\n".join(ids) + ("\n" if ids else ""), encoding="utf-8"
            )
        (staging / "ImageSets/all.txt").write_text(
            "\n".join(row["frame_id"] for row in rows) + "\n", encoding="utf-8"
        )
        for row in rows:
            if sha(row["source_label"]) != source_label_hashes[row["frame_id"]]:
                raise ValueError(f"Source label changed during conversion: {row['frame_id']}")
        split_plan = dict(
            policy=("chronological 60/20/20 over all 3,582 source frames; "
                    "incomplete Sign-occlusion frames excluded"),
            source_frame_count=len(rows),
            source_parts={name: {"first": first, "last": last}
                          for name, (first, last) in PARTS.items()},
            nominal_boundaries={
                "train": {"first": "001000", "last": "003148", "count": 2149},
                "val": {"first": "003149", "last": "003864", "count": 716},
                "test": {"first": "003865", "last": "004581", "count": 717},
            },
            distribution=summary,
            frame_assignments={row["frame_id"]: row["split"] for row in rows},
        )
        write_json(staging / "split_plan.json", split_plan)
        manifest = dict(
            status="complete", source=str(source), source_dataset_ids=source_datasets,
            source_frame_count=len(rows), frame_count=len(rows),
            eligible_labeled_frame_count=sum(len(split_ids[x]) for x in SPLITS),
            ignore_occluded_frame_count=len(split_ids["ignore_occluded"]),
            operation=("freeze 160125 Parts 2-5; Part 1 excluded; chronological "
                       "60/20/20 split; incomplete Sign frames excluded"),
            split_policy="temporal_60_20_20_v2",
            nominal_split_counts={"train": 2149, "val": 716, "test": 717},
            class_names=CLASSES, feature_order=FEATURES,
            class_counts={role: dict(class_counts[role]) for role in ALL_ROLES},
            split_counts={role: len(split_ids[role]) for role in ALL_ROLES},
            split_plan_sha256=sha(staging / "split_plan.json"),
            point_transform="none; Nx5 [x,y,z,intensity,velocity]; no deskew/normalization",
            original_pcd_fields=original_fields,
            original_labels_unchanged=True,
            evaluation_warning=("One recording with the same three physical objects. "
                                "Chronological 60/20/20 holdout measures later-time "
                                "within-sequence generalization, not new-scene/object "
                                "generalization."),
            frames=records,
        )
        write_json(staging / "manifest.json", manifest)
        (staging / "README.md").write_text(
            "# Aeva 160125 Parts 2-5 — chronological 60/20/20 cohort\n\n"
            "Part 1은 제외합니다. 전체 시간축을 Train 60%, Validation 20%, Test 20%로 "
            "고정합니다. 세 클래스가 모두 있지 않은 가림 프레임은 감사용으로 "
            "보존하지만 학습·모델 선택·시험에는 제공하지 않습니다.\n",
            encoding="utf-8",
        )
        staging.rename(output)
        print(f"Dataset ready: {output}", flush=True)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    prepare(args.source.resolve(), args.output.resolve(), args.plan_only)
