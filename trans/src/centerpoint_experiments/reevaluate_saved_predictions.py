#!/usr/bin/env python3
"""Re-evaluate a frozen CenterPoint Test prediction file at more IoU thresholds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from aeva_labeled150.pipeline import CLASSES, evaluate_3d_map, sha, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--thresholds", nargs="+", type=float, required=True)
    args = parser.parse_args()

    saved = json.loads((args.run / "test/predictions.json").read_text(encoding="utf-8"))
    complete = json.loads((args.run / "training_complete.json").read_text(encoding="utf-8"))
    checkpoint = args.run / complete["checkpoint"]
    if sha(checkpoint) != complete["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint hash mismatch")
    if saved["checkpoint_sha256"] != complete["checkpoint_sha256"]:
        raise ValueError("Prediction/checkpoint hash mismatch")
    with (args.data / "custom_infos_test.pkl").open("rb") as stream:
        infos = pickle.load(stream)
    info_ids = [str(info["point_cloud"]["lidar_idx"]) for info in infos]
    prediction_ids = [str(frame["frame_id"]) for frame in saved["frames"]]
    if prediction_ids != info_ids:
        raise ValueError("Prediction and Test info order/coverage mismatch")

    predictions = []
    for frame in saved["frames"]:
        labels = np.asarray(frame["labels"], dtype=np.int64)
        predictions.append({
            "frame_id": str(frame["frame_id"]),
            "name": np.asarray([CLASSES[index - 1] for index in labels]),
            "score": np.asarray(frame["scores"], dtype=np.float32),
            "boxes_lidar": np.asarray(frame["boxes"], dtype=np.float32),
        })

    rows = []
    for threshold in args.thresholds:
        _, metrics = evaluate_3d_map(predictions, infos, CLASSES, threshold)
        key = f"mAP_3d_R40_iou_{threshold:.2f}"
        rows.append({
            "iou": threshold,
            "mAP_3d_R40": metrics[key],
            "class_AP_R40": {
                cls: metrics[f"{cls}_3d_iou_{threshold:.2f}/AP_R40"]
                for cls in CLASSES
            },
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, {
        "metric": "custom 3-class yaw-oriented 3D AP_R40; percent",
        "test_frames": len(infos),
        "classes": CLASSES,
        "checkpoint": complete["checkpoint"],
        "checkpoint_sha256": complete["checkpoint_sha256"],
        "predictions_sha256": sha(args.run / "test/predictions.json"),
        "custom_infos_test_sha256": sha(args.data / "custom_infos_test.pkl"),
        "thresholds": rows,
    })


if __name__ == "__main__":
    main()

