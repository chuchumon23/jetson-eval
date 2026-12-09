#!/usr/bin/env python3
"""Evaluate the frozen 154119 model on the independent 160125 recording."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml
from easydict import EasyDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aeva_154119_part2_1000 import experiment as base


def main(external_data: Path, run: Path) -> None:
    output = run / "test_external_160125"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    manifest = json.loads((external_data / "manifest.json").read_text())
    if manifest["split_counts"]["test"] != 150:
        raise ValueError("Expected the frozen 150-frame 160125 test split")
    if manifest["class_counts"]["test"] != {cls: 150 for cls in base.CLASSES}:
        raise ValueError("External test must have one GT of each class per frame")

    complete = json.loads((run / "training_complete.json").read_text())
    checkpoint = run / complete["checkpoint"]
    if base.sha(checkpoint) != complete["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint hash mismatch")
    cfg = EasyDict(yaml.safe_load((run / "config.yaml").read_text()))
    cfg.DATA_CONFIG.DATA_PATH = str(external_data)
    dataset, loader = base.loader_for(cfg, "test", workers=0)
    if len(dataset) != 150:
        raise ValueError("External loader coverage mismatch")
    model = base.build_network(
        model_cfg=cfg.MODEL, num_class=len(base.CLASSES), dataset=dataset
    ).cuda()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state"])
    predictions, cached, timings = base.infer(
        model, loader, set(dataset.sample_id_list)
    )
    description, metrics = base.evaluate_3d_map(
        predictions, dataset.custom_infos, base.CLASSES, 0.5
    )
    output.mkdir()
    base.write_json(output / "predictions.json", dict(
        classes=base.CLASSES, checkpoint_sha256=base.sha(checkpoint), frames=cached
    ))
    base.write_json(output / "metrics.json", dict(
        status="external_cross_sequence_test",
        training_recording="aeva_dataset_20260912_154119",
        test_recording="aeva_dataset_20260912_160125",
        split="frozen original IDs 000850-000999; never used by the 154119 model",
        frame_count=len(dataset), gt_per_class=manifest["class_counts"]["test"],
        iou_threshold=0.5,
        metric="3-class yaw-oriented 3D AP_R40 macro mean",
        metrics=metrics,
        model_point_cloud_range=cfg.DATA_CONFIG.POINT_CLOUD_RANGE,
        mean_model_inference_ms_excluding_first=float(np.mean(timings[1:])),
        checkpoint=complete["checkpoint"],
        checkpoint_sha256=complete["checkpoint_sha256"],
        external_manifest_sha256=base.sha(external_data / "manifest.json"),
        warning=("Different recording and ego-motion condition, but still the same "
                 "controlled environment and physical object set; not cross-object or "
                 "cross-site generalization."),
    ))
    (output / "metrics.txt").write_text(description + "\n")
    print(description)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    main(args.external_data, args.run)
