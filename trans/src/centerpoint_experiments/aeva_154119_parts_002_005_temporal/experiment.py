#!/usr/bin/env python3
"""CenterPoint training/evaluation for the chronological Parts 2-5 cohort."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aeva_154119_part2_1000 import experiment as base


SPLITS = ("train", "val", "test")
ALL_ROLES = (*SPLITS, "ignore_occluded")
EXPECTED_FIRST = 1000
EXPECTED_COUNT = 3547
EXPECTED_SPLIT_COUNTS = {
    "train": 2021,
    "val": 691,
    "test": 691,
    "ignore_occluded": 144,
}


def verify_cohort(data: Path, verify_splits=ALL_ROLES):
    manifest = json.loads((data / "manifest.json").read_text())
    plan = json.loads((data / "split_plan.json").read_text())
    if manifest["status"] != "complete" or manifest["frame_count"] != EXPECTED_COUNT:
        raise ValueError("Incomplete/non-3547-frame cohort")
    if base.sha(data / "split_plan.json") != manifest["split_plan_sha256"]:
        raise ValueError("Split plan hash mismatch")
    records = manifest["frames"]
    expected_ids = [
        f"{value:06d}"
        for value in range(EXPECTED_FIRST, EXPECTED_FIRST + EXPECTED_COUNT)
    ]
    if [record["frame_id"] for record in records] != expected_ids:
        raise ValueError("Merged source frame order/coverage mismatch")
    if manifest["split_counts"] != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Unexpected split counts: {manifest['split_counts']}")
    if sum(manifest["split_counts"].values()) != EXPECTED_COUNT:
        raise ValueError("Split roles do not cover the frozen cohort")
    sets = {
        role: {record["frame_id"] for record in records if record["split"] == role}
        for role in ALL_ROLES
    }
    if set().union(*sets.values()) != set(expected_ids):
        raise ValueError("Split sets do not cover all source IDs")
    for left_index, left in enumerate(ALL_ROLES):
        for right in ALL_ROLES[left_index + 1:]:
            if sets[left] & sets[right]:
                raise ValueError(f"Overlapping split roles: {left}, {right}")
    for record in records:
        fid, role = record["frame_id"], record["split"]
        if plan["frame_assignments"][fid] != role:
            raise ValueError(f"Manifest/plan role mismatch: {fid}")
        index = record["source_index_0based"]
        nominal = "train" if index < 2128 else "val" if index < 2837 else "test"
        if record["nominal_split"] != nominal:
            raise ValueError(f"Nominal chronological split mismatch: {fid}")
        if role == "ignore_occluded":
            if record["object_counts"] != {"Car": 1, "Pedestrian": 1}:
                raise ValueError(f"Invalid occlusion frame: {fid}")
        elif role != nominal or record["object_counts"] != {cls: 1 for cls in base.CLASSES}:
            raise ValueError(f"Invalid eligible frame assignment: {fid}")
    for role in verify_splits:
        expected = [record["frame_id"] for record in records if record["split"] == role]
        actual = (data / f"ImageSets/{role}.txt").read_text().splitlines()
        if actual != expected:
            raise ValueError(f"ImageSets mismatch: {role}")
        for record in records:
            if record["split"] != role:
                continue
            fid = record["frame_id"]
            checks = (
                (data / f"points/{fid}.npy", record["points_sha256"]),
                (data / f"labels/{fid}.txt", record["label_txt_sha256"]),
                (data / f"source_labels/{fid}.json", record["canonical_label_sha256"]),
                (data / f"original_labels/{fid}.json", record["source_label_sha256"]),
            )
            for path, digest in checks:
                if base.sha(path) != digest:
                    raise ValueError(f"Frozen artifact hash mismatch: {path}")
    return manifest


# Reuse the already tested CenterPoint loop while replacing only its dataset
# contract and human-readable split declaration.
base.verify_cohort = verify_cohort
base.ALL_ROLES = ALL_ROLES
base.SPLIT_DESCRIPTION = (
    "chronological source sequence: first 60% train, next 20% validation, "
    "final 20% test; incomplete Sign-occlusion frames excluded"
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["setup", "smoke", "train", "evaluate"])
    parser.add_argument("--data", type=Path, default=Path(
        "/datasets/aeva_20260912_154119_parts_002_005_temporal_v1"
    ))
    parser.add_argument("--run", type=Path, default=Path(
        "/results/centerpoint_nuvo/aeva_154119_parts_002_005_temporal_30ep_seed666_v1"
    ))
    parser.add_argument("--epochs", type=int, default=30)
    arguments = parser.parse_args()
    if arguments.epochs <= 0:
        raise ValueError("epochs must be positive")
    getattr(base, arguments.action)(arguments)
