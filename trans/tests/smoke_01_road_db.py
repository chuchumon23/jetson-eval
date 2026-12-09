#!/usr/bin/env python3
"""Non-GUI smoke test for the exported road DB reader."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    env = os.environ.copy()
    env.setdefault("JETSON_DATA_ROOT", str(ROOT.parent / "datasets"))
    result = subprocess.run(
        [str(ROOT / "bin" / "01_road_db_replay.sh"), "--check"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    report = json.loads(result.stdout)
    assert report["storage_id"] == "mcap"
    assert report["topic_type"] == "sensor_msgs/msg/PointCloud2"
    assert report["message_count"] == 1043
    cloud = report["first_cloud"]
    assert cloud["frame_id"] == "aeva"
    assert cloud["point_count"] > 0
    assert {"x", "y", "z", "intensity", "velocity"} <= set(cloud["fields"])
    print(
        "[OK] road DB MCAP: "
        f"{report['message_count']} clouds, first frame {cloud['point_count']} points"
    )
    long_bag = (
        Path(env["JETSON_DATA_ROOT"])
        / "road_db"
        / "aeva_dataset_20260811_afternoon_lidar_only"
    )
    if long_bag.is_dir():
        long_result = subprocess.run(
            [str(ROOT / "bin" / "01_road_db_replay.sh"), str(long_bag), "--check"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        long_report = json.loads(long_result.stdout)
        assert long_report["storage_id"] == "mcap"
        assert long_report["message_count"] == 27273
        assert len(long_report["relative_files"]) == 5
        assert long_report["first_cloud"]["frame_id"] == "aeva"
        assert long_report["first_cloud"]["point_count"] > 0
        print(
            "[OK] long road DB MCAP: "
            f"{long_report['message_count']} clouds, "
            f"{long_report['duration_ns'] / 1e9:.2f} seconds"
        )
    night_bag = (
        Path(env["JETSON_DATA_ROOT"])
        / "road_db"
        / "aeva_dataset_20260811_night_lidar_only"
    )
    if night_bag.is_dir():
        night_result = subprocess.run(
            [str(ROOT / "bin" / "01_road_db_replay.sh"), str(night_bag), "--check"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        night_report = json.loads(night_result.stdout)
        assert night_report["message_count"] == 30949
        assert night_report["first_cloud"]["frame_id"] == "aeva"
        assert night_report["first_cloud"]["point_count"] == 134046
        assert {"x", "y", "z", "intensity", "velocity"} <= set(night_report["first_cloud"]["fields"])
        import yaml
        metadata = yaml.safe_load((night_bag / "metadata.yaml").read_text())
        topic_names = {
            item["topic_metadata"]["name"]
            for item in metadata["rosbag2_bagfile_information"]["topics_with_message_count"]
        }
        assert topic_names == {"/aeva/point_cloud_raw"}
        print(
            "[OK] night LiDAR-only MCAP: "
            f"{night_report['message_count']} clouds, "
            f"{night_report['duration_ns'] / 1e9:.2f} seconds"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
