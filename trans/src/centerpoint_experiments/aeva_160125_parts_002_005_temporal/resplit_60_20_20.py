#!/usr/bin/env python3
"""Safely update the frozen 160125 Parts 2-5 cohort to temporal 60/20/20.

Point arrays and annotation boxes are immutable.  Only split declarations,
ImageSets, manifests, and derived OpenPCDet info/config files are changed.
The prior part-boundary split metadata is archived inside the dataset first.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


CLASSES = ("Car", "Pedestrian", "Sign")
ROLES = ("train", "val", "test", "ignore_occluded")
FIRST_FRAME = 1000
LAST_FRAME = 4581
FRAME_COUNT = 3582
TRAIN_NOMINAL_COUNT = 2149
VAL_NOMINAL_COUNT = 716
TRAIN_LAST = FIRST_FRAME + TRAIN_NOMINAL_COUNT - 1  # 003148
VAL_LAST = TRAIN_LAST + VAL_NOMINAL_COUNT          # 003864
POLICY_ID = "temporal_60_20_20_v2"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        stream.write(value)
        temporary = Path(stream.name)
    temporary.replace(path)


def nominal_role(frame_id: str) -> str:
    numeric = int(frame_id)
    if numeric <= TRAIN_LAST:
        return "train"
    if numeric <= VAL_LAST:
        return "val"
    return "test"


def simplified_objects(label: dict) -> list[dict]:
    return sorted(
        [
            {
                "id": obj.get("id"),
                "class_name": obj.get("class_name"),
                "box3d": obj.get("box3d"),
            }
            for obj in label.get("objects", [])
        ],
        key=lambda value: (str(value["class_name"]), str(value["id"])),
    )


def distribution(records: list[dict], role: str) -> dict:
    selected = [record for record in records if record["split"] == role]
    distances = {}
    for cls in CLASSES:
        values = [
            record.get("distances_m", {}).get(cls)
            for record in selected
            if record.get("distances_m", {}).get(cls) is not None
        ]
        distances[cls] = (
            {"min": min(values), "max": max(values), "mean": sum(values) / len(values)}
            if values else None
        )
    return {
        "frame_count": len(selected),
        "first_frame": selected[0]["frame_id"] if selected else None,
        "last_frame": selected[-1]["frame_id"] if selected else None,
        "class_counts": dict(
            Counter(
                cls
                for record in selected
                for cls, count in record["object_counts"].items()
                for _ in range(count)
            )
        ),
        "distance_m": distances,
    }


def archive_split_state(dataset: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive = dataset / "split_history" / f"part_boundary_56_28_16_{stamp}"
    archive.mkdir(parents=True, exist_ok=False)
    names = [
        "manifest.json", "split_plan.json", "README.md", "config.yaml",
        "configuration_manifest.json", "custom_infos_train.pkl",
        "custom_infos_val.pkl", "custom_infos_test.pkl",
    ]
    for name in names:
        source = dataset / name
        if source.exists():
            shutil.copy2(source, archive / name)
    if (dataset / "ImageSets").is_dir():
        shutil.copytree(dataset / "ImageSets", archive / "ImageSets")
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--labeling", type=Path, required=True)
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    labeling = args.labeling.resolve()

    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest["frames"]
    expected_ids = [f"{value:06d}" for value in range(FIRST_FRAME, LAST_FRAME + 1)]
    if manifest.get("frame_count") != FRAME_COUNT:
        raise ValueError("Unexpected frozen frame count")
    if [record["frame_id"] for record in records] != expected_ids:
        raise ValueError("Frozen frame order/coverage mismatch")
    if manifest.get("split_policy") == POLICY_ID:
        raise ValueError(f"Dataset already uses {POLICY_ID}")

    label_ids = sorted(path.stem for path in (labeling / "annotations/lidar_label_tool").glob("*.json"))
    pcd_ids = sorted(path.stem for path in (labeling / "lidar").glob("*.pcd"))
    if label_ids != expected_ids or pcd_ids != expected_ids:
        raise ValueError("Consolidated labeling dataset coverage mismatch")

    # Verify that the consolidated labeling copy and the frozen training labels
    # describe identical boxes before changing any split metadata.
    for index, record in enumerate(records, 1):
        fid = record["frame_id"]
        consolidated = json.loads(
            (labeling / f"annotations/lidar_label_tool/{fid}.json").read_text(encoding="utf-8")
        )
        frozen = json.loads((dataset / f"source_labels/{fid}.json").read_text(encoding="utf-8"))
        if simplified_objects(consolidated) != simplified_objects(frozen):
            raise ValueError(f"Label geometry differs between labeling/frozen dataset: {fid}")
        if index % 500 == 0:
            print(f"Verified labels {index}/{FRAME_COUNT}", flush=True)

    archive = archive_split_state(dataset)
    split_ids = {role: [] for role in ROLES}
    class_counts = {role: Counter() for role in ROLES}
    for record in records:
        fid = record["frame_id"]
        names = record["object_counts"]
        nominal = nominal_role(fid)
        if names == {cls: 1 for cls in CLASSES}:
            role = nominal
        elif names == {"Car": 1, "Pedestrian": 1}:
            role = "ignore_occluded"
        else:
            raise ValueError(f"Unsupported object pattern: {fid} {names}")
        record["split"] = role
        record["nominal_split"] = nominal
        record["split_policy"] = POLICY_ID
        split_ids[role].append(fid)
        class_counts[role].update(names)

    expected_counts = {"train": 2146, "val": 716, "test": 717, "ignore_occluded": 3}
    actual_counts = {role: len(split_ids[role]) for role in ROLES}
    if actual_counts != expected_counts:
        raise ValueError(f"Unexpected 60/20/20 counts: {actual_counts}")

    plan = {
        "policy_id": POLICY_ID,
        "policy": (
            "chronological 60/20/20 over all 3,582 source frames; boundaries are "
            "computed before exclusions; incomplete Sign-occlusion frames are ignored"
        ),
        "source_frame_count": FRAME_COUNT,
        "nominal_boundaries": {
            "train": {"first": "001000", "last": "003148", "count": 2149},
            "val": {"first": "003149", "last": "003864", "count": 716},
            "test": {"first": "003865", "last": "004581", "count": 717},
        },
        "actual_counts": actual_counts,
        "distribution": {role: distribution(records, role) for role in ROLES},
        "frame_assignments": {record["frame_id"]: record["split"] for record in records},
    }
    atomic_json(dataset / "split_plan.json", plan)
    for role, ids in split_ids.items():
        atomic_text(dataset / f"ImageSets/{role}.txt", "\n".join(ids) + ("\n" if ids else ""))
    atomic_text(dataset / "ImageSets/all.txt", "\n".join(expected_ids) + "\n")

    manifest.update({
        "source": str(labeling),
        "operation": (
            "freeze 160125 Parts 2-5; Part 1 excluded; chronological 60/20/20; "
            "incomplete Sign frames excluded"
        ),
        "split_policy": POLICY_ID,
        "nominal_split_counts": {"train": 2149, "val": 716, "test": 717},
        "class_counts": {role: dict(class_counts[role]) for role in ROLES},
        "split_counts": actual_counts,
        "split_plan_sha256": sha(dataset / "split_plan.json"),
        "previous_split_archive": str(archive.relative_to(dataset)),
        "evaluation_warning": (
            "One recording with the same three physical objects. Chronological 60/20/20 "
            "measures later-time within-sequence generalization, not new-scene/object generalization."
        ),
    })
    atomic_json(manifest_path, manifest)

    active_dir = labeling / "ml_splits" / "centerpoint_temporal_60_20_20_v2"
    active_dir.mkdir(parents=True, exist_ok=False)
    for role, ids in split_ids.items():
        atomic_text(active_dir / f"{role}.txt", "\n".join(ids) + ("\n" if ids else ""))
    atomic_json(active_dir / "split_plan.json", plan)
    declaration = {
        "policy_id": POLICY_ID,
        "created_at": datetime.now().astimezone().isoformat(),
        "annotation_geometry_changed": False,
        "source_frame_count": FRAME_COUNT,
        "nominal_split_counts": {"train": 2149, "val": 716, "test": 717},
        "actual_split_counts": actual_counts,
        "split_plan": str(active_dir / "split_plan.json"),
        "split_plan_sha256": sha(active_dir / "split_plan.json"),
        "training_dataset": str(dataset),
    }
    atomic_json(labeling / "ml_split_active.json", declaration)

    # These are derived from the split.  Preserve copies in the archive, then
    # remove them so experiment.py setup can regenerate internally consistent files.
    for name in (
        "config.yaml", "configuration_manifest.json", "custom_infos_train.pkl",
        "custom_infos_val.pkl", "custom_infos_test.pkl",
    ):
        path = dataset / name
        if path.exists():
            path.unlink()
    atomic_text(
        dataset / "README.md",
        "# Aeva 160125 Parts 2–5 — chronological 60/20/20 CenterPoint cohort\n\n"
        "Part 1은 제외합니다. 전체 3,582프레임의 시간축을 먼저 Train 60%, "
        "Validation 20%, Test 20%로 나눕니다. Sign이 가려진 3프레임은 "
        "ignore_occluded로 보존하되 모든 loader에서 제외합니다. 원본 PCD와 3D 박스는 "
        "변경하지 않았습니다.\n",
    )
    print(json.dumps({
        "policy": POLICY_ID,
        "archive": str(archive),
        "nominal": {"train": 2149, "val": 716, "test": 717},
        "actual": actual_counts,
        "labeling_split": str(active_dir),
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

