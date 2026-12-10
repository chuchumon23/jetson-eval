"""Dataset contract and frame readers that never modify evaluation inputs."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_CONTRACT = PROJECT_ROOT / "config" / "dataset_contract.yaml"


class DatasetError(RuntimeError):
    """Invalid or incomplete evaluation dataset."""


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    condition: str
    root: Path
    model_path: Path
    baseline_path: Path
    classes: tuple[str, ...]
    split_counts: dict[str, int]
    selected_epoch: int
    baseline_map: float
    evaluation_iou: float
    accuracy_target_percent: float


def data_root() -> Path:
    return Path(os.environ.get("JETSON_DATA_ROOT", "/mnt/ssd/jetson_eval/datasets"))


def load_contract(path: Path = DATASET_CONTRACT) -> dict[str, Any]:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise DatasetError(f"cannot read dataset contract {path}: {exc}") from exc


def load_spec(dataset_id: str, contract_path: Path = DATASET_CONTRACT) -> DatasetSpec:
    contract = load_contract(contract_path)
    try:
        entry = contract["datasets"][str(dataset_id)]
    except (KeyError, TypeError) as exc:
        raise DatasetError(f"unknown dataset: {dataset_id}") from exc
    root = data_root()
    dataset_root = (root / entry["data_path"]).resolve()
    if not dataset_root.is_dir():
        raise DatasetError(f"dataset directory is missing: {dataset_root}")
    return DatasetSpec(
        dataset_id=str(dataset_id),
        condition=str(entry["condition"]),
        root=dataset_root,
        model_path=(root / entry["model_path"]).resolve(),
        baseline_path=(root / entry["baseline_path"]).resolve(),
        classes=tuple(entry["classes"]),
        split_counts={str(key): int(value) for key, value in entry["split_counts"].items()},
        selected_epoch=int(entry["selected_epoch"]),
        baseline_map=float(entry["baseline_map_iou_050"]),
        evaluation_iou=float(entry["evaluation_iou"]),
        accuracy_target_percent=float(entry["accuracy_target_percent"]),
    )


def load_frame_ids(spec: DatasetSpec, split: str) -> list[str]:
    filename = "ignore_occluded.txt" if split == "ignore_occluded" else f"{split}.txt"
    path = spec.root / "ImageSets" / filename
    if not path.is_file():
        raise DatasetError(f"split file is missing: {path}")
    frame_ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not frame_ids:
        raise DatasetError(f"split is empty: {path}")
    if len(frame_ids) != len(set(frame_ids)):
        raise DatasetError(f"split contains duplicate frame IDs: {path}")
    return frame_ids


def load_points(spec: DatasetSpec, frame_id: str) -> np.ndarray:
    path = spec.root / "points" / f"{frame_id}.npy"
    try:
        points = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise DatasetError(f"cannot read points {path}: {exc}") from exc
    if points.ndim != 2 or points.shape[1] != 5 or points.dtype != np.float32:
        raise DatasetError(f"expected Nx5 float32 points, got {points.shape} {points.dtype}: {path}")
    return np.ascontiguousarray(points)


def load_labels(spec: DatasetSpec, frame_id: str) -> dict[str, Any]:
    path = spec.root / "source_labels" / f"{frame_id}.json"
    try:
        label = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"cannot read labels {path}: {exc}") from exc
    if str(label.get("frame_id")) != frame_id:
        raise DatasetError(f"label frame mismatch in {path}")
    if label.get("reference_frame") != "aeva":
        raise DatasetError(f"unexpected reference frame in {path}: {label.get('reference_frame')!r}")
    for obj in label.get("objects", []):
        if obj.get("class_name") not in spec.classes:
            raise DatasetError(f"unexpected class in {path}: {obj.get('class_name')!r}")
        box = obj.get("box3d", {})
        required = {"x", "y", "z", "length", "width", "height", "yaw"}
        if not required <= box.keys():
            raise DatasetError(f"incomplete box in {path}")
    return label


def box_corners(box: dict[str, float]) -> np.ndarray:
    center = np.asarray([box["x"], box["y"], box["z"]], dtype=np.float32)
    dimensions = np.asarray(
        [box["length"], box["width"], box["height"]], dtype=np.float32
    )
    local = np.asarray(
        [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        ],
        dtype=np.float32,
    ) * dimensions / 2.0
    cosine, sine = np.cos(float(box["yaw"])), np.sin(float(box["yaw"]))
    rotation = np.asarray(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return local @ rotation.T + center


def validate_dataset(spec: DatasetSpec) -> dict[str, Any]:
    split_report: dict[str, int] = {}
    for split in ("all", "train", "val", "test", "ignore_occluded"):
        split_report[split] = len(load_frame_ids(spec, split))
    expected = {
        "train": spec.split_counts["train"],
        "val": spec.split_counts["validation"],
        "test": spec.split_counts["test"],
        "ignore_occluded": spec.split_counts["excluded_occluded"],
    }
    for split, count in expected.items():
        if split_report[split] != count:
            raise DatasetError(
                f"{spec.dataset_id} {split} count: expected {count}, got {split_report[split]}"
            )
    eligible = split_report["train"] + split_report["val"] + split_report["test"]
    if split_report["all"] != eligible + split_report["ignore_occluded"]:
        raise DatasetError(f"{spec.dataset_id} split totals do not match all.txt")

    first_id = load_frame_ids(spec, "all")[0]
    points = load_points(spec, first_id)
    label = load_labels(spec, first_id)
    return {
        "dataset": spec.dataset_id,
        "condition": spec.condition,
        "root": str(spec.root),
        "classes": list(spec.classes),
        "split_counts": split_report,
        "first_frame": first_id,
        "first_point_count": int(points.shape[0]),
        "point_features": int(points.shape[1]),
        "first_gt_count": len(label.get("objects", [])),
        "reference_frame": label["reference_frame"],
    }
