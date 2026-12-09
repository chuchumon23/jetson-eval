#!/usr/bin/env python3
"""Freeze the merged 154119 Parts 2-5 labels into a chronological split.

The split boundary is calculated from all 3,547 source frames so the temporal
contract remains explicit: first 60% train, next 20% validation, last 20% test.
Frames without all three target objects are retained for audit as
``ignore_occluded`` but are never presented to the detector as negative data.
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
SOURCE_FIRST_ID = 1000
SOURCE_FRAME_COUNT = 3547
TRAIN_END_INDEX = int(SOURCE_FRAME_COUNT * 0.60)
VAL_END_INDEX = int(SOURCE_FRAME_COUNT * 0.80)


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
    """Read declared binary PCD fields and select the five model features."""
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


def raw_split(index: int) -> str:
    if index < TRAIN_END_INDEX:
        return "train"
    if index < VAL_END_INDEX:
        return "val"
    return "test"


def load_source(source: Path):
    dataset = json.loads((source / "dataset.json").read_text(encoding="utf-8"))
    expected_ids = [
        f"{value:06d}"
        for value in range(SOURCE_FIRST_ID, SOURCE_FIRST_ID + SOURCE_FRAME_COUNT)
    ]
    pcds = sorted((source / "lidar").glob("*.pcd"))
    if [path.stem for path in pcds] != expected_ids:
        raise ValueError("Expected contiguous source IDs 001000..004546")
    provenance = {}
    with (source / "provenance/frames.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            provenance[row["frame_id"]] = row
    if set(provenance) != set(expected_ids):
        raise ValueError("Provenance does not cover the complete merged source")

    rows = []
    labels = source / "annotations/lidar_label_tool"
    for index, fid in enumerate(expected_ids):
        label_path = labels / f"{fid}.json"
        if not label_path.exists():
            raise ValueError(f"Missing source label: {fid}")
        label = json.loads(label_path.read_text(encoding="utf-8"))
        if label.get("frame_id") != fid or label.get("dataset_id") != dataset["dataset_id"]:
            raise ValueError(f"Label/source binding mismatch: {fid}")
        objects = label.get("objects", [])
        names = Counter(obj.get("class_name") for obj in objects)
        exclusions = label.get("annotation_exclusions", []) or []
        complete = names == Counter(CLASSES)
        if not complete:
            # The user-confirmed policy is to omit frames where Sign is occluded.
            # Three old frames lack the explicit i-key marker, so the object pattern
            # is the canonical criterion and the source labels remain untouched.
            if names != Counter({"Car": 1, "Pedestrian": 1}):
                raise ValueError(f"Unsupported incomplete label pattern: {fid} {names}")
            role = "ignore_occluded"
        else:
            role = raw_split(index)
        source_meta = provenance[fid]
        pcd = source / source_meta["path"]
        if sha(pcd) != source_meta["pcd_sha256"]:
            raise ValueError(f"PCD hash mismatch: {fid}")
        boxes = {obj["class_name"]: obj["box3d"] for obj in objects}
        distances = {
            name: math.hypot(float(box["x"]), float(box["y"]))
            for name, box in boxes.items()
        }
        rows.append(dict(
            index=index, frame_id=fid, split=role, nominal_split=raw_split(index),
            label=label, objects=objects, exclusions=exclusions,
            distances_m=distances, source_label=label_path,
            source_label_sha256=sha(label_path), source_pcd=pcd,
            source_pcd_sha256=source_meta["pcd_sha256"],
            header_stamp_ns=int(source_meta["header_stamp_ns"]),
        ))
    return dataset, rows


def distribution(rows, role: str) -> dict:
    selected = [row for row in rows if row["split"] == role]
    distances = {
        cls: [row["distances_m"][cls] for row in selected if cls in row["distances_m"]]
        for cls in CLASSES
    }
    return dict(
        frame_count=len(selected),
        first_frame=selected[0]["frame_id"] if selected else None,
        last_frame=selected[-1]["frame_id"] if selected else None,
        class_counts=dict(Counter(
            obj["class_name"] for row in selected for obj in row["objects"]
        )),
        distance_m={
            cls: dict(min=min(values), max=max(values), mean=float(np.mean(values)))
            if values else None
            for cls, values in distances.items()
        },
    )


def prepare(source: Path, output: Path, plan_only: bool = False) -> None:
    source_dataset, rows = load_source(source)
    summary = {role: distribution(rows, role) for role in ALL_ROLES}
    nominal = {
        split: dict(
            frame_count=sum(row["nominal_split"] == split for row in rows),
            first_frame=next(row["frame_id"] for row in rows if row["nominal_split"] == split),
            last_frame=next(row["frame_id"] for row in reversed(rows)
                            if row["nominal_split"] == split),
        )
        for split in SPLITS
    }
    print(json.dumps(dict(nominal_ranges=nominal, usable=summary),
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
        source_hashes = {row["frame_id"]: row["source_label_sha256"] for row in rows}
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
                original_dataset_id=source_dataset["dataset_id"],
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
                frame_id=fid, source_index_0based=row["index"], split=role,
                nominal_split=row["nominal_split"], distances_m=row["distances_m"],
                header_stamp_ns=row["header_stamp_ns"], point_count=len(points),
                source_pcd_path=row["source_pcd"].relative_to(source).as_posix(),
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
            (staging / f"ImageSets/{role}.txt").write_text("\n".join(ids) + "\n")
        (staging / "ImageSets/all.txt").write_text(
            "\n".join(row["frame_id"] for row in rows) + "\n"
        )
        for row in rows:
            if sha(row["source_label"]) != source_hashes[row["frame_id"]]:
                raise ValueError(f"Source label changed during conversion: {row['frame_id']}")
        split_plan = dict(
            policy=("chronological source-index split: first 60% train, next 20% "
                    "validation, final 20% test; incomplete Sign-occlusion frames excluded"),
            source_frame_count=len(rows), boundaries_0based=[0, TRAIN_END_INDEX,
                                                           VAL_END_INDEX, len(rows)],
            nominal_ranges=nominal, usable_distribution=summary,
            frame_assignments={row["frame_id"]: row["split"] for row in rows},
        )
        write_json(staging / "split_plan.json", split_plan)
        manifest = dict(
            status="complete", source=str(source),
            source_dataset_id=source_dataset["dataset_id"],
            source_frame_count=len(rows), frame_count=len(rows),
            eligible_labeled_frame_count=sum(len(split_ids[x]) for x in SPLITS),
            ignore_occluded_frame_count=len(split_ids["ignore_occluded"]),
            operation=("freeze merged Parts 2-5; chronological 60/20/20 split; "
                       "exclude incomplete Sign-occlusion frames from loaders"),
            class_names=CLASSES, feature_order=FEATURES,
            class_counts={role: dict(class_counts[role]) for role in ALL_ROLES},
            split_counts={role: len(split_ids[role]) for role in ALL_ROLES},
            split_plan_sha256=sha(staging / "split_plan.json"),
            point_transform="none; Nx5 [x,y,z,intensity,velocity]; no deskew/normalization",
            original_pcd_fields=source_dataset["sensors"][0]["point_columns"],
            original_labels_unchanged=True,
            evaluation_warning=("One recording with the same three physical objects. "
                                "Chronological holdout measures later-time within-sequence "
                                "generalization, not new-scene/object generalization."),
            frames=records,
        )
        write_json(staging / "manifest.json", manifest)
        (staging / "README.md").write_text(
            "# Aeva 154119 Parts 2-5 — chronological CenterPoint cohort\n\n"
            "전체 3,547프레임의 앞 60%/다음 20%/마지막 20%를 각각 "
            "Train/Validation/Test 시간 구간으로 고정합니다. 세 클래스가 모두 있는 "
            "프레임만 모델에 제공하며 Sign 가림 프레임은 감사용으로 보존하되 "
            "학습·선택·시험에서 제외합니다.\n",
            encoding="utf-8",
        )
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(f"Dataset ready: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    prepare(args.source.resolve(), args.output.resolve(), args.plan_only)
