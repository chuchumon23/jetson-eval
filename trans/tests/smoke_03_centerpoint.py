#!/usr/bin/env python3
"""Validate the two complete Jetson CenterPoint evaluation artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = Path(os.environ.get("JETSON_RESULT_ROOT", str(ROOT.parent / "results")))
EXPECTED = {
    "119": {"frames": 691, "map": 86.18577135509884, "iou": 0.73, "target": 80.0},
    "125": {"frames": 717, "map": 74.15524642059951, "iou": 0.68, "target": 70.0},
}


def main() -> int:
    rows = []
    for dataset_id, expected in EXPECTED.items():
        report_path = RESULT_ROOT / "centerpoint" / dataset_id / "evaluation.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["status"] == "complete"
        assert report["precision"] == "fp32"
        assert report["test_frames"] == expected["frames"]
        assert report["expected_test_frames"] == expected["frames"]
        assert report["evaluation_iou"] == expected["iou"]
        # Repeated GPU inference can vary by a tiny fraction of a percentage point.
        assert abs(report["primary_map"] - expected["map"]) < 0.01
        assert report["accuracy_target_percent"] == expected["target"]
        assert report["accuracy_target_met"] is True
        assert report["map_difference"] is None
        assert report["warmup_frames"] == 50
        assert report["warmup_included_in_fps"] is False
        assert report["timing"]["model"]["fps"] >= 4.0
        assert report["timing"]["pipeline"]["fps"] >= 4.0
        assert report["timing"]["end_to_end"]["fps"] >= 4.0
        assert report["telemetry"]["status"] == "ok"
        assert report["telemetry"]["samples"] > 0
        assert report["prediction_comparison"]["high_confidence_count_mismatch_frames"] == 0
        assert report["prediction_comparison"]["unmatched_high_confidence_predictions"] == 0
        assert Path(report["predictions_path"]).is_file()
        rows.append(
            f"{dataset_id}: mAP@{report['evaluation_iou']:.2f}={report['primary_map']:.4f}, "
            f"model={report['timing']['model']['fps']:.2f} FPS, "
            f"e2e={report['timing']['end_to_end']['fps']:.2f} FPS"
        )
    print("[OK] CenterPoint complete artifacts: " + "; ".join(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

