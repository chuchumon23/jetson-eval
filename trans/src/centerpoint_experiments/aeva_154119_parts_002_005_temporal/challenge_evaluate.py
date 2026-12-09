#!/usr/bin/env python3
"""Evaluate the frozen model on the final 100 chronological test frames.

This is a secondary stress test. It reuses cached predictions from the primary
691-frame test and never changes training, checkpoint selection, or the primary
reported metric.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aeva_154119_part2_1000 import experiment as base


def point_support(points: np.ndarray, box: dict) -> int:
    dx = points[:, 0] - box["x"]
    dy = points[:, 1] - box["y"]
    dz = points[:, 2] - box["z"]
    cosine, sine = np.cos(box["yaw"]), np.sin(box["yaw"])
    local_x = cosine * dx + sine * dy
    local_y = -sine * dx + cosine * dy
    inside = (
        (np.abs(local_x) <= box["length"] / 2)
        & (np.abs(local_y) <= box["width"] / 2)
        & (np.abs(dz) <= box["height"] / 2)
    )
    return int(inside.sum())


def main(data: Path, run: Path, count: int) -> None:
    output = run / f"test_challenge_last{count}"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    primary = json.loads((run / "test/metrics.json").read_text())
    complete = json.loads((run / "training_complete.json").read_text())
    checkpoint = run / complete["checkpoint"]
    if base.sha(checkpoint) != complete["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    all_test_ids = (data / "ImageSets/test.txt").read_text().splitlines()
    if count <= 0 or count > len(all_test_ids):
        raise ValueError("Invalid challenge frame count")
    selected_ids = all_test_ids[-count:]
    selected = set(selected_ids)

    with (data / "custom_infos_test.pkl").open("rb") as stream:
        infos = pickle.load(stream)
    info_by_id = {str(value["point_cloud"]["lidar_idx"]): value for value in infos}
    gt = [info_by_id[fid] for fid in selected_ids]
    if len(gt) != count:
        raise ValueError("Challenge GT coverage mismatch")

    cached = json.loads((run / "test/predictions.json").read_text())
    frames = {str(value["frame_id"]): value for value in cached["frames"]}
    if not selected.issubset(frames):
        raise ValueError("Cached prediction coverage mismatch")
    predictions = []
    for fid in selected_ids:
        frame = frames[fid]
        labels = np.asarray(frame["labels"], dtype=np.int64)
        predictions.append(dict(
            frame_id=fid,
            name=np.asarray([base.CLASSES[index - 1] for index in labels]),
            score=np.asarray(frame["scores"], dtype=np.float32),
            boxes_lidar=np.asarray(frame["boxes"], dtype=np.float32),
        ))
    description, metrics = base.evaluate_3d_map(
        predictions, gt, base.CLASSES, 0.5
    )

    distances = {name: [] for name in base.CLASSES}
    supports = {name: [] for name in base.CLASSES}
    for fid in selected_ids:
        points = np.load(data / f"points/{fid}.npy", mmap_mode="r")[:, :3]
        label = json.loads((data / f"source_labels/{fid}.json").read_text())
        for obj in label["objects"]:
            name, box = obj["class_name"], obj["box3d"]
            distances[name].append(float(np.hypot(box["x"], box["y"])))
            supports[name].append(point_support(points, box))

    difficulty = {}
    for name in base.CLASSES:
        difficulty[name] = dict(
            distance_m=dict(min=min(distances[name]), mean=float(np.mean(distances[name])),
                            max=max(distances[name])),
            points_in_gt_box=dict(min=min(supports[name]), mean=float(np.mean(supports[name])),
                                  max=max(supports[name])),
        )
    output.mkdir()
    base.write_json(output / "metrics.json", dict(
        status="secondary_exploratory_stress_test",
        primary_result_unchanged=str(run / "test/metrics.json"),
        selection=("final 100 consecutive frames of the already frozen chronological "
                   "test split; source order only; no prediction-based selection"),
        frame_count=count, first_frame=selected_ids[0], last_frame=selected_ids[-1],
        iou_threshold=0.5, metric="3-class yaw-oriented 3D AP_R40 macro mean",
        metrics=metrics, difficulty=difficulty,
        checkpoint=complete["checkpoint"],
        checkpoint_sha256=complete["checkpoint_sha256"],
        primary_test_map_iou_0_50=primary["metrics"]["mAP_3d_R40_iou_0.50"],
        warning=("Subset of the original same-recording Test, not an independent scene. "
                 "Report together with, never instead of, the frozen 691-frame result."),
    ))
    (output / "metrics.txt").write_text(description + "\n")
    print(description)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    main(args.data, args.run, args.count)
