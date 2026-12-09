#!/usr/bin/env python3
"""PointCloud2-only MCAP player for the Jetson evaluation package."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
from typing import Any

import yaml


POINTCLOUD_TOPIC = "/aeva/point_cloud_raw"
PLAYER_NODE = "/rosbag2_player"


class ValidationError(RuntimeError):
    """A user-facing bag validation error."""


def default_bag_path() -> Path:
    data_root = Path(os.environ.get("JETSON_DATA_ROOT", "/mnt/ssd/jetson_eval/datasets"))
    bag_name = os.environ.get("ROAD_DB_NAME", "aeva_dataset_20261015_164017")
    return data_root / "road_db" / bag_name


def resolve_bag_path(value: str | None) -> Path:
    path = Path(value).expanduser() if value else default_bag_path()
    path = path.resolve(strict=True)
    if path.is_file() and path.suffix == ".mcap":
        path = path.parent
    if not path.is_dir():
        raise ValidationError(f"bag path is not a directory: {path}")
    if not (path / "metadata.yaml").is_file():
        raise ValidationError(f"metadata.yaml is missing: {path}")
    return path


def load_bag_contract(bag_path: Path, topic: str) -> dict[str, Any]:
    try:
        metadata = yaml.safe_load((bag_path / "metadata.yaml").read_text(encoding="utf-8"))
        info = metadata["rosbag2_bagfile_information"]
    except (OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        raise ValidationError(f"invalid rosbag metadata: {exc}") from exc

    if info.get("storage_identifier") != "mcap":
        raise ValidationError(
            f"expected MCAP storage, got {info.get('storage_identifier')!r}")
    topics = {
        entry["topic_metadata"]["name"]: entry
        for entry in info.get("topics_with_message_count", [])
    }
    if topic not in topics:
        raise ValidationError(f"PointCloud2 topic not found: {topic}")
    topic_info = topics[topic]
    topic_type = topic_info["topic_metadata"].get("type")
    if topic_type != "sensor_msgs/msg/PointCloud2":
        raise ValidationError(f"{topic} has unexpected type {topic_type!r}")

    relative_files = info.get("relative_file_paths", [])
    missing = [name for name in relative_files if not (bag_path / name).is_file()]
    if missing:
        raise ValidationError(f"MCAP payload is missing: {', '.join(missing)}")

    return {
        "bag_path": str(bag_path),
        "storage_id": "mcap",
        "topic": topic,
        "topic_type": topic_type,
        "message_count": int(topic_info.get("message_count", 0)),
        "duration_ns": int(info["duration"]["nanoseconds"]),
        "start_ns": int(info["starting_time"]["nanoseconds_since_epoch"]),
        "relative_files": relative_files,
    }


def inspect_first_cloud(bag_path: Path, topic: str) -> dict[str, Any]:
    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from sensor_msgs.msg import PointCloud2
    except ImportError as exc:
        raise ValidationError(
            "ROS 2 Python modules are unavailable; run through bin/01_road_db_replay.sh"
        ) from exc

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_path), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    if not reader.has_next():
        raise ValidationError(f"no messages found on {topic}")
    read_topic, serialized, timestamp_ns = reader.read_next()
    cloud = deserialize_message(serialized, PointCloud2)
    return {
        "first_timestamp_ns": timestamp_ns,
        "frame_id": cloud.header.frame_id,
        "width": cloud.width,
        "height": cloud.height,
        "point_count": cloud.width * cloud.height,
        "point_step": cloud.point_step,
        "data_bytes": len(cloud.data),
        "fields": [field.name for field in cloud.fields],
        "read_topic": read_topic,
    }


def format_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    minutes, sec = divmod(seconds, 60.0)
    hours, minutes = divmod(int(minutes), 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{sec:05.2f}"
    return f"{minutes:02d}:{sec:05.2f}"


def run_gui(args: argparse.Namespace, contract: dict[str, Any]) -> int:
    try:
        import rclpy
        from builtin_interfaces.msg import Time
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from rosgraph_msgs.msg import Clock
        from rosbag2_interfaces.srv import IsPaused, Pause, Resume, Seek, SetRate
        from sensor_msgs.msg import PointCloud2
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
        raise ValidationError(f"GUI/ROS dependency is unavailable: {exc}") from exc

    class ReplayWindow(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("Aeva Road DB PointCloud2 Replay")
            self.resize(900, 190)
            self.duration_ns = contract["duration_ns"]
            self.start_ns = contract["start_ns"]
            self.current_ns = self.start_ns
            self.dragging = False
            self.cloud_count = 0
            self.player_ready = False
            self.paused = False

            self.node = rclpy.create_node("road_db_replay_gui")
            clock_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=10,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
            )
            self.node.create_subscription(Clock, "/clock", self.on_clock, clock_qos)
            self.node.create_subscription(PointCloud2, args.topic, self.on_cloud, 10)
            self.clients = {
                "pause": self.node.create_client(Pause, f"{PLAYER_NODE}/pause"),
                "resume": self.node.create_client(Resume, f"{PLAYER_NODE}/resume"),
                "seek": self.node.create_client(Seek, f"{PLAYER_NODE}/seek"),
                "rate": self.node.create_client(SetRate, f"{PLAYER_NODE}/set_rate"),
                "paused": self.node.create_client(IsPaused, f"{PLAYER_NODE}/is_paused"),
            }

            self.player = QProcess(self)
            self.player.setProcessChannelMode(QProcess.MergedChannels)
            self.player.readyReadStandardOutput.connect(self.consume_player_output)
            self.player.finished.connect(self.player_finished)
            self.rviz = QProcess(self)
            self.rviz.setProcessChannelMode(QProcess.MergedChannels)

            layout = QVBoxLayout()
            header = QHBoxLayout()
            self.state_label = QLabel("Starting rosbag player…")
            self.cloud_label = QLabel("clouds: 0")
            header.addWidget(self.state_label, 1)
            header.addWidget(self.cloud_label)
            layout.addLayout(header)

            controls = QHBoxLayout()
            self.play_button = QPushButton("Pause")
            self.play_button.setEnabled(False)
            self.play_button.clicked.connect(self.toggle_pause)
            controls.addWidget(self.play_button)
            controls.addWidget(QLabel("Rate"))
            self.rate_combo = QComboBox()
            for rate in (1.0, 2.0, 5.0):
                self.rate_combo.addItem(f"{rate:g}×", rate)
            initial_index = max(0, self.rate_combo.findData(float(args.rate)))
            self.rate_combo.setCurrentIndex(initial_index)
            self.rate_combo.currentIndexChanged.connect(self.change_rate)
            controls.addWidget(self.rate_combo)
            self.restart_button = QPushButton("Restart")
            self.restart_button.clicked.connect(lambda: self.seek_relative(0.0))
            controls.addWidget(self.restart_button)
            controls.addStretch(1)
            layout.addLayout(controls)

            timeline = QHBoxLayout()
            self.elapsed_label = QLabel("00:00.00")
            self.slider = QSlider(Qt.Horizontal)
            self.slider.setRange(0, 100_000)
            self.slider.sliderPressed.connect(self.slider_pressed)
            self.slider.sliderReleased.connect(self.slider_released)
            self.total_label = QLabel(format_time(self.duration_ns / 1e9))
            timeline.addWidget(self.elapsed_label)
            timeline.addWidget(self.slider, 1)
            timeline.addWidget(self.total_label)
            layout.addLayout(timeline)

            note = QLabel(
                f"PointCloud2 only: {args.topic}  |  camera topics are not replayed"
            )
            layout.addWidget(note)
            central = QWidget()
            central.setLayout(layout)
            self.setCentralWidget(central)

            self.spin_timer = QTimer(self)
            self.spin_timer.timeout.connect(lambda: rclpy.spin_once(self.node, timeout_sec=0.0))
            self.spin_timer.start(10)
            self.service_timer = QTimer(self)
            self.service_timer.timeout.connect(self.check_services)
            self.service_timer.start(200)

            self.start_processes()
            if args.smoke_seconds:
                QTimer.singleShot(round(args.smoke_seconds * 1000), self.close)

        def start_processes(self) -> None:
            player_args = [
                "bag", "play", str(args.bag_path), "--storage", "mcap",
                "--rate", str(args.rate), "--clock", "30",
                "--read-ahead-queue-size", "30", "--disable-keyboard-controls",
                "--topics", args.topic,
            ]
            if args.loop:
                player_args.append("--loop")
            self.player.start("ros2", player_args)
            if not args.no_rviz:
                rviz_config = Path(__file__).with_name("road_db.rviz")
                self.rviz.start("rviz2", ["-d", str(rviz_config)])

        def consume_player_output(self) -> None:
            output = bytes(self.player.readAllStandardOutput()).decode(errors="replace").strip()
            if output:
                self.state_label.setToolTip(output[-4000:])

        def player_finished(self, code: int, _status: Any) -> None:
            self.player_ready = False
            self.play_button.setEnabled(False)
            self.state_label.setText(f"Player stopped (exit {code})")

        def check_services(self) -> None:
            if self.clients["pause"].service_is_ready():
                self.player_ready = True
                self.play_button.setEnabled(True)
                self.state_label.setText("Playing")
                self.service_timer.stop()

        def on_clock(self, message: Any) -> None:
            self.current_ns = message.clock.sec * 1_000_000_000 + message.clock.nanosec
            relative_ns = min(max(self.current_ns - self.start_ns, 0), self.duration_ns)
            if not self.dragging and self.duration_ns:
                self.slider.setValue(round(relative_ns * 100_000 / self.duration_ns))
                self.elapsed_label.setText(format_time(relative_ns / 1e9))

        def on_cloud(self, message: Any) -> None:
            self.cloud_count += 1
            points = message.width * message.height
            self.cloud_label.setText(
                f"clouds: {self.cloud_count:,}  points: {points:,}  frame: {message.header.frame_id}"
            )

        def toggle_pause(self) -> None:
            if not self.player_ready:
                return
            if self.paused:
                self.clients["resume"].call_async(Resume.Request())
                self.paused = False
                self.play_button.setText("Pause")
                self.state_label.setText("Playing")
            else:
                self.clients["pause"].call_async(Pause.Request())
                self.paused = True
                self.play_button.setText("Resume")
                self.state_label.setText("Paused")

        def change_rate(self) -> None:
            if not self.player_ready:
                return
            request = SetRate.Request()
            request.rate = float(self.rate_combo.currentData())
            self.clients["rate"].call_async(request)

        def slider_pressed(self) -> None:
            self.dragging = True

        def slider_released(self) -> None:
            self.dragging = False
            self.seek_relative(self.slider.value() * self.duration_ns / 100_000 / 1e9)

        def seek_relative(self, seconds: float) -> None:
            if not self.player_ready:
                return
            target_ns = self.start_ns + round(seconds * 1e9)
            request = Seek.Request()
            request.time = Time(sec=target_ns // 1_000_000_000, nanosec=target_ns % 1_000_000_000)
            self.clients["seek"].call_async(request)

        def closeEvent(self, event: Any) -> None:
            self.spin_timer.stop()
            for process in (self.player, self.rviz):
                if process.state() != QProcess.NotRunning:
                    process.terminate()
                    if not process.waitForFinished(2000):
                        process.kill()
                        process.waitForFinished(1000)
            self.node.destroy_node()
            rclpy.shutdown()
            if args.smoke_seconds:
                print(f"[OK] road DB GUI smoke: received_clouds={self.cloud_count}")
            event.accept()

    rclpy.init(args=None)
    app = QApplication([sys.argv[0]])
    app.setApplicationName("Jetson Road DB Replay")
    window = ReplayWindow()
    window.show()
    signal.signal(signal.SIGINT, lambda *_: window.close())
    interrupt_timer = QTimer()
    interrupt_timer.timeout.connect(lambda: None)
    interrupt_timer.start(250)
    return app.exec_()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay only the Aeva PointCloud2 topic from a ROS2 MCAP bag."
    )
    parser.add_argument(
        "bag", nargs="?", help="rosbag directory or its .mcap file (default: config/env path)"
    )
    parser.add_argument("--topic", default=POINTCLOUD_TOPIC)
    parser.add_argument("--rate", type=float, default=float(os.environ.get("DEFAULT_PLAYBACK_RATE", "1")))
    parser.add_argument("--loop", action="store_true", help="loop when the end is reached")
    parser.add_argument("--no-rviz", action="store_true", help="run controls without starting RViz")
    parser.add_argument(
        "--check", action="store_true", help="open the MCAP and decode one PointCloud2, then exit"
    )
    parser.add_argument(
        "--smoke-seconds", type=float, metavar="SECONDS", help=argparse.SUPPRESS
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.rate <= 0:
        parser.error("--rate must be greater than zero")
    if args.smoke_seconds is not None and args.smoke_seconds <= 0:
        parser.error("--smoke-seconds must be greater than zero")
    try:
        args.bag_path = resolve_bag_path(args.bag)
        contract = load_bag_contract(args.bag_path, args.topic)
        if args.check:
            contract["first_cloud"] = inspect_first_cloud(args.bag_path, args.topic)
            print(json.dumps(contract, indent=2, sort_keys=True))
            return 0
        return run_gui(args, contract)
    except (ValidationError, FileNotFoundError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
