#!/usr/bin/env python3
"""ROS2/RViz playback of Aeva points and GT 3D boxes."""

from __future__ import annotations

import argparse
import array
import json
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any

import numpy as np

from apps.common.dataset import (
    DatasetError,
    box_corners,
    load_frame_ids,
    load_labels,
    load_points,
    load_spec,
    validate_dataset,
)


POINT_TOPIC = "/jetson_eval/points"
GT_TOPIC = "/jetson_eval/gt_boxes"
EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
CLASS_COLORS = {
    "Car": (0.2, 1.0, 0.25),
    "Pedestrian": (1.0, 0.35, 0.15),
    "Sign": (0.15, 0.75, 1.0),
}


def pack_points_for_ros(
    points: np.ndarray, stride: int
) -> tuple[np.ndarray, np.ndarray, array.array]:
    """Pack XYZ+intensity through the ROS array('B') fast path."""
    if stride not in (1, 2, 4, 8):
        raise ValueError(f"unsupported point stride: {stride}")
    display_points = points[::stride]
    packed_points = np.ascontiguousarray(display_points[:, :4], dtype="<f4")
    payload = array.array("B")
    payload.frombytes(memoryview(packed_points).cast("B"))
    return display_points, packed_points, payload


def load_playable_frame_ids(spec, split: str) -> list[str]:
    """Return split frames after removing the authoritative occlusion list."""
    excluded = set(load_frame_ids(spec, "ignore_occluded"))
    frame_ids = [
        frame_id for frame_id in load_frame_ids(spec, split)
        if frame_id not in excluded
    ]
    if not frame_ids:
        raise DatasetError(
            f"no playable frames remain after occlusion filtering: "
            f"dataset={spec.dataset_id} split={split}"
        )
    return frame_ids


def check_report(dataset: str | None) -> list[dict[str, Any]]:
    selected = (dataset,) if dataset else ("119", "125")
    reports = []
    for name in selected:
        spec = load_spec(name)
        report = validate_dataset(spec)
        report["playback_counts"] = {
            split: len(load_playable_frame_ids(spec, split))
            for split in ("all", "train", "val", "test")
        }
        reports.append(report)
    return reports


def run_gui(args: argparse.Namespace) -> int:
    try:
        import rclpy
        from geometry_msgs.msg import Point
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import PointCloud2, PointField
        from visualization_msgs.msg import Marker, MarkerArray
        from PyQt5.QtCore import QProcess, QTimer, Qt
        from PyQt5.QtWidgets import (
            QApplication,
            QComboBox,
            QHBoxLayout,
            QLabel,
            QMainWindow,
            QPushButton,
            QSlider,
            QVBoxLayout,
            QWidget,
        )
    except ImportError as exc:
        raise DatasetError(f"GUI/ROS dependency is unavailable: {exc}") from exc

    class PlaybackWindow(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("119/125 GT 3D Dataset Playback")
            self.resize(940, 230)
            self.node = rclpy.create_node("label_dataset_playback")
            # RViz only needs the newest display frame. BEST_EFFORT + depth 1
            # prevents a slow renderer from applying back-pressure to the Qt
            # thread while TRANSIENT_LOCAL still supplies the latest paused
            # frame to a newly started RViz process.
            qos = QoSProfile(depth=1)
            qos.reliability = ReliabilityPolicy.BEST_EFFORT
            qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
            self.point_publisher = self.node.create_publisher(PointCloud2, POINT_TOPIC, qos)
            self.marker_publisher = self.node.create_publisher(MarkerArray, GT_TOPIC, qos)
            self.rviz = QProcess(self)
            self.rviz.setProcessChannelMode(QProcess.MergedChannels)
            self.rviz_ready = bool(args.no_rviz)
            self.rviz_wait_attempts = 0
            self.pending_autoplay = bool(args.autoplay)
            self.index = 0
            self.frame_ids: list[str] = []
            self.spec = load_spec(args.dataset)
            self.last_points = 0
            self.last_display_points = 0
            self.last_objects = 0
            self.play_anchor_time = time.perf_counter()
            self.play_anchor_index = 0
            self.skipped_frames = 0
            self.publish_count = 0
            self.publish_started = time.perf_counter()
            self.phase_ms = {"load": 0.0, "pack": 0.0, "publish": 0.0, "markers": 0.0}

            root = QWidget()
            layout = QVBoxLayout(root)
            selection = QHBoxLayout()
            selection.addWidget(QLabel("Dataset"))
            self.dataset_combo = QComboBox()
            self.dataset_combo.addItem("119 · stationary", "119")
            self.dataset_combo.addItem("125 · moving", "125")
            self.dataset_combo.setCurrentIndex(self.dataset_combo.findData(args.dataset))
            self.dataset_combo.currentIndexChanged.connect(self.reload_dataset)
            selection.addWidget(self.dataset_combo)
            selection.addWidget(QLabel("Split"))
            self.split_combo = QComboBox()
            for name in ("all", "train", "val", "test"):
                self.split_combo.addItem(name, name)
            self.split_combo.setCurrentIndex(self.split_combo.findData(args.split))
            self.split_combo.currentIndexChanged.connect(self.reload_dataset)
            selection.addWidget(self.split_combo)
            selection.addWidget(QLabel("Speed"))
            self.speed_combo = QComboBox()
            for speed in (1, 2, 5):
                self.speed_combo.addItem(f"{speed}×", speed)
            self.speed_combo.setCurrentIndex(self.speed_combo.findData(args.speed))
            self.speed_combo.currentIndexChanged.connect(self.update_interval)
            selection.addWidget(self.speed_combo)
            selection.addWidget(QLabel("Display"))
            self.stride_combo = QComboBox()
            for label, stride in (
                ("Full", 1), ("Balanced", 2), ("Fast", 4), ("Maximum speed", 8)
            ):
                self.stride_combo.addItem(label, stride)
            self.stride_combo.setCurrentIndex(
                max(0, self.stride_combo.findData(args.point_stride))
            )
            self.stride_combo.currentIndexChanged.connect(self.redisplay_current)
            selection.addWidget(self.stride_combo)
            selection.addStretch(1)
            layout.addLayout(selection)

            self.info = QLabel()
            layout.addWidget(self.info)
            timeline = QHBoxLayout()
            previous = QPushButton("Previous")
            previous.clicked.connect(lambda: self.set_frame(self.index - 1))
            timeline.addWidget(previous)
            self.slider = QSlider(Qt.Horizontal)
            self.slider.valueChanged.connect(self.set_frame)
            timeline.addWidget(self.slider, 1)
            following = QPushButton("Next")
            following.clicked.connect(lambda: self.set_frame(self.index + 1))
            timeline.addWidget(following)
            layout.addLayout(timeline)

            controls = QHBoxLayout()
            self.play_button = QPushButton("Play")
            self.play_button.setEnabled(self.rviz_ready)
            self.play_button.clicked.connect(self.toggle_play)
            controls.addWidget(self.play_button)
            reset = QPushButton("First frame")
            reset.clicked.connect(lambda: self.set_frame(0))
            controls.addWidget(reset)
            controls.addStretch(1)
            controls.addWidget(QLabel("GT Car=green · Pedestrian=orange · Sign=cyan"))
            layout.addLayout(controls)
            layout.addWidget(QLabel(
                f"ROS topics: {POINT_TOPIC} + {GT_TOPIC} | fixed frame: aeva"
            ))
            self.setCentralWidget(root)

            self.timer = QTimer(self)
            self.timer.setTimerType(Qt.PreciseTimer)
            self.timer.timeout.connect(self.advance_playback)
            self.rviz_wait_timer = QTimer(self)
            self.rviz_wait_timer.setInterval(100)
            self.rviz_wait_timer.timeout.connect(self.wait_for_rviz_subscribers)
            self.update_interval()
            self.reload_dataset(publish=False)
            if not args.no_rviz:
                self.play_button.setText("Waiting for RViz")
                self.info.setText("RViz 포인트/GT 박스 구독 연결 대기 중...")
                self.rviz.start("rviz2", ["-d", str(Path(__file__).with_name("label_playback.rviz"))])
                self.rviz_wait_timer.start()
            else:
                self.activate_playback()
            if args.smoke_seconds:
                QTimer.singleShot(round(args.smoke_seconds * 1000), self.close)

        def reload_dataset(self, *_args: Any, publish: bool = True) -> None:
            dataset_id = str(self.dataset_combo.currentData())
            split = str(self.split_combo.currentData())
            self.spec = load_spec(dataset_id)
            self.frame_ids = load_playable_frame_ids(self.spec, split)
            self.slider.blockSignals(True)
            self.slider.setRange(0, len(self.frame_ids) - 1)
            self.slider.setValue(0)
            self.slider.blockSignals(False)
            self.index = 0
            if publish and self.rviz_ready:
                self.set_frame(0)
            else:
                excluded_count = len(load_frame_ids(self.spec, "ignore_occluded"))
                self.info.setText(
                    f"{self.spec.dataset_id} · {split} · 재생 {len(self.frame_ids):,} frames · "
                    f"가림 제외 {excluded_count:,} frames · RViz 연결 대기 중"
                )
            self.reset_playback_clock()

        def activate_playback(self) -> None:
            self.rviz_ready = True
            self.play_button.setEnabled(True)
            self.update_play_button()
            self.set_frame(self.index)
            if self.pending_autoplay and not self.timer.isActive():
                self.pending_autoplay = False
                self.toggle_play()

        def wait_for_rviz_subscribers(self) -> None:
            self.rviz_wait_attempts += 1
            points_ready = self.point_publisher.get_subscription_count() > 0
            boxes_ready = self.marker_publisher.get_subscription_count() > 0
            if points_ready and boxes_ready:
                self.rviz_wait_timer.stop()
                self.activate_playback()
                return
            if self.rviz_wait_attempts >= 100:
                self.rviz_wait_timer.stop()
                print(
                    "[WARN] RViz subscriptions were not both ready after 10 seconds; "
                    "starting playback anyway",
                    file=sys.stderr,
                    flush=True,
                )
                self.activate_playback()

        def update_interval(self) -> None:
            speed = int(self.speed_combo.currentData() or args.speed)
            frame_interval_ms = 1000.0 / args.base_fps / speed
            self.timer.setInterval(max(5, min(50, round(frame_interval_ms / 2))))
            self.reset_playback_clock()
            if hasattr(self, "play_button"):
                self.update_play_button()

        def reset_playback_clock(self) -> None:
            self.play_anchor_time = time.perf_counter()
            self.play_anchor_index = self.index

        def advance_playback(self) -> None:
            if not self.frame_ids:
                return
            speed = int(self.speed_combo.currentData() or args.speed)
            elapsed = time.perf_counter() - self.play_anchor_time
            offset = int(elapsed * args.base_fps * speed)
            target = (self.play_anchor_index + offset) % len(self.frame_ids)
            if target == self.index:
                return
            expected_next = (self.index + 1) % len(self.frame_ids)
            if target != expected_next:
                self.skipped_frames += (target - expected_next) % len(self.frame_ids)
            self.set_frame(target, from_timer=True)

        def redisplay_current(self) -> None:
            self.set_frame(self.index)

        def update_play_button(self) -> None:
            speed = int(self.speed_combo.currentData())
            self.play_button.setText("Pause" if self.timer.isActive() else f"Play ({speed}×)")

        def toggle_play(self) -> None:
            if self.timer.isActive():
                self.timer.stop()
            else:
                self.reset_playback_clock()
                self.timer.start()
            self.update_play_button()

        def set_frame(self, index: int, from_timer: bool = False) -> None:
            if not self.frame_ids:
                return
            self.index = int(index) % len(self.frame_ids)
            if not self.rviz_ready:
                return
            if self.timer.isActive() and not from_timer:
                self.reset_playback_clock()
            self.slider.blockSignals(True)
            self.slider.setValue(self.index)
            self.slider.blockSignals(False)
            frame_id = self.frame_ids[self.index]
            phase_start = time.perf_counter()
            points = load_points(self.spec, frame_id)
            label = load_labels(self.spec, frame_id)
            loaded_at = time.perf_counter()
            stride = int(self.stride_combo.currentData() or args.point_stride)
            display_points, packed_points, payload = pack_points_for_ros(points, stride)
            stamp = self.node.get_clock().now().to_msg()

            cloud = PointCloud2()
            cloud.header.stamp = stamp
            cloud.header.frame_id = "aeva"
            cloud.height = 1
            cloud.width = display_points.shape[0]
            cloud.fields = [
                PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
                PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
                PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
                PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
            ]
            cloud.is_bigendian = False
            # RViz uses XYZ + intensity only. Omitting the unused velocity
            # channel preserves every point while cutting display traffic by
            # 20% (20 -> 16 bytes/point).
            cloud.point_step = 16
            cloud.row_step = cloud.point_step * cloud.width
            # Assign an array('B') so the generated ROS setter takes its fast
            # path. Assigning bytes makes the debug setter validate every one
            # of ~2.3 million bytes in Python (about 290 ms/frame on Orin).
            cloud.data = payload
            cloud.is_dense = bool(np.isfinite(packed_points).all())
            packed_at = time.perf_counter()
            self.point_publisher.publish(cloud)
            published_at = time.perf_counter()

            markers = MarkerArray()
            clear = Marker()
            clear.action = Marker.DELETEALL
            markers.markers.append(clear)
            for marker_id, obj in enumerate(label.get("objects", [])):
                color = CLASS_COLORS[obj["class_name"]]
                box = obj["box3d"]
                corners = box_corners(box)
                lines = Marker()
                lines.header.stamp = stamp
                lines.header.frame_id = "aeva"
                lines.ns = "gt_boxes"
                lines.id = marker_id
                lines.type = Marker.LINE_LIST
                lines.action = Marker.ADD
                lines.pose.orientation.w = 1.0
                lines.scale.x = 0.08
                lines.color.r, lines.color.g, lines.color.b = color
                lines.color.a = 1.0
                for start, end in EDGES:
                    for corner in (corners[start], corners[end]):
                        lines.points.append(Point(x=float(corner[0]), y=float(corner[1]), z=float(corner[2])))
                markers.markers.append(lines)

                text = Marker()
                text.header = lines.header
                text.ns = "gt_labels"
                text.id = marker_id + 10_000
                text.type = Marker.TEXT_VIEW_FACING
                text.action = Marker.ADD
                text.pose.position.x = float(box["x"])
                text.pose.position.y = float(box["y"])
                text.pose.position.z = float(box["z"] + box["height"] / 2 + 0.5)
                text.pose.orientation.w = 1.0
                text.scale.z = 0.6
                text.color.r, text.color.g, text.color.b = color
                text.color.a = 1.0
                text.text = f"GT {obj['class_name']}"
                markers.markers.append(text)
            self.marker_publisher.publish(markers)
            markers_at = time.perf_counter()
            self.last_points = int(points.shape[0])
            self.last_display_points = int(display_points.shape[0])
            self.last_objects = len(label.get("objects", []))
            self.publish_count += 1
            self.phase_ms["load"] += (loaded_at - phase_start) * 1000.0
            self.phase_ms["pack"] += (packed_at - loaded_at) * 1000.0
            self.phase_ms["publish"] += (published_at - packed_at) * 1000.0
            self.phase_ms["markers"] += (markers_at - published_at) * 1000.0
            elapsed = max(time.perf_counter() - self.publish_started, 1e-6)
            self.info.setText(
                f"{self.spec.dataset_id} · {self.spec.condition} · {self.split_combo.currentData()}  |  "
                f"frame {self.index + 1:,}/{len(self.frame_ids):,} · ID {frame_id}  |  "
                f"points {len(display_points):,}/{self.last_points:,} · GT {self.last_objects} · "
                f"publish {self.publish_count / elapsed:.1f} FPS · skipped {self.skipped_frames:,}"
            )

        def keyPressEvent(self, event: Any) -> None:
            if event.key() == Qt.Key_Space:
                self.toggle_play()
                event.accept()
            elif event.key() == Qt.Key_Left:
                self.set_frame(self.index - 1)
                event.accept()
            elif event.key() == Qt.Key_Right:
                self.set_frame(self.index + 1)
                event.accept()
            else:
                super().keyPressEvent(event)

        def closeEvent(self, event: Any) -> None:
            self.timer.stop()
            self.rviz_wait_timer.stop()
            if self.rviz.state() != QProcess.NotRunning:
                self.rviz.terminate()
                if not self.rviz.waitForFinished(2000):
                    self.rviz.kill()
                    self.rviz.waitForFinished(1000)
            self.node.destroy_node()
            rclpy.shutdown()
            if args.smoke_seconds:
                elapsed = max(time.perf_counter() - self.publish_started, 1e-6)
                count = max(self.publish_count, 1)
                print(
                    "[OK] label GUI smoke: "
                    f"dataset={self.spec.dataset_id} "
                    f"display_points={self.last_display_points}/{self.last_points} "
                    f"gt={self.last_objects} publish_fps={self.publish_count / elapsed:.2f} "
                    f"elapsed={elapsed:.2f}s frames={self.publish_count} "
                    f"skipped={self.skipped_frames}"
                )
                print(
                    "[INFO] mean phase ms: "
                    + " ".join(
                        f"{name}={total / count:.2f}"
                        for name, total in self.phase_ms.items()
                    )
                )
            event.accept()

    rclpy.init(args=None)
    app = QApplication([sys.argv[0]])
    app.setApplicationName("Jetson GT Dataset Playback")
    window = PlaybackWindow()
    window.show()
    signal.signal(signal.SIGINT, lambda *_: window.close())
    interrupt_timer = QTimer()
    interrupt_timer.timeout.connect(lambda: None)
    interrupt_timer.start(250)
    return app.exec_()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", nargs="?", choices=("119", "125"),
        default=os.environ.get("DEFAULT_DETECTION_DATASET", "119"),
    )
    parser.add_argument(
        "--split", choices=("all", "train", "val", "test"), default="all"
    )
    parser.add_argument("--speed", type=int, choices=(1, 2, 5), default=1)
    parser.add_argument("--base-fps", type=float, default=10.0)
    parser.add_argument(
        "--point-stride", type=int, choices=(1, 2, 4, 8), default=1,
        help="display every Nth point (default: 1/all points; source data is unchanged)",
    )
    parser.add_argument("--autoplay", action="store_true")
    parser.add_argument("--no-rviz", action="store_true")
    parser.add_argument("--check", action="store_true", help="validate dataset files and exit")
    parser.add_argument("--check-all", action="store_true", help="validate both 119 and 125 and exit")
    parser.add_argument("--smoke-seconds", type=float, metavar="SECONDS", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.base_fps <= 0:
        parser.error("--base-fps must be greater than zero")
    if args.smoke_seconds is not None and args.smoke_seconds <= 0:
        parser.error("--smoke-seconds must be greater than zero")
    return args


def main() -> int:
    args = parse_args()
    try:
        if args.check or args.check_all:
            print(json.dumps(check_report(None if args.check_all else args.dataset), indent=2, sort_keys=True))
            return 0
        return run_gui(args)
    except (DatasetError, FileNotFoundError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
