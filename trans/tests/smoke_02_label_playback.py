#!/usr/bin/env python3
"""Non-GUI contract smoke test for both GT playback datasets."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apps.common.dataset import load_spec
from apps.label_playback.main import load_playable_frame_ids, pack_points_for_ros


def main() -> int:
    synthetic = np.arange(50, dtype=np.float32).reshape(10, 5)
    display, packed, payload = pack_points_for_ros(synthetic, 1)
    assert len(display) == len(synthetic)
    assert packed.shape == (10, 4)
    assert len(payload) == len(synthetic) * 16
    assert payload.typecode == "B"

    env = os.environ.copy()
    env.setdefault("JETSON_DATA_ROOT", str(ROOT.parent / "datasets"))
    result = subprocess.run(
        [str(ROOT / "bin" / "02_label_dataset_playback.sh"), "--check-all"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    reports = {entry["dataset"]: entry for entry in json.loads(result.stdout)}
    assert reports["119"]["split_counts"] == {
        "all": 3547, "ignore_occluded": 144, "test": 691, "train": 2021, "val": 691
    }
    assert reports["125"]["split_counts"] == {
        "all": 3582, "ignore_occluded": 3, "test": 717, "train": 2146, "val": 716
    }
    assert all(report["point_features"] == 5 for report in reports.values())
    assert all(report["reference_frame"] == "aeva" for report in reports.values())
    assert reports["119"]["playback_counts"]["all"] == 3403
    assert reports["125"]["playback_counts"]["all"] == 3579
    assert len(load_playable_frame_ids(load_spec("119"), "test")) == 691
    assert len(load_playable_frame_ids(load_spec("125"), "test")) == 717
    print("[OK] label datasets: 119 and 125 points/GT/splits validated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
