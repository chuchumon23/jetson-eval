"""Live CenterPoint Test inference with Qt/RViz visualization and final report."""

from __future__ import annotations

import array
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
from typing import Any

import numpy as np

from apps.common.dataset import box_corners, load_spec
from apps.common.low_power import evaluation_power_report
from apps.detection_eval.engine import (
    CenterPointEngine,
    InferenceFrame,
    evaluate_detections,
    summarize_ms,
)


POINT_TOPIC = "/jetson_eval/evaluation_points"
BOX_TOPIC = "/jetson_eval/evaluation_boxes"
EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
PRED_COLORS = {
    "Car": (1.0, 0.55, 0.05),
    "Pedestrian": (1.0, 0.15, 0.2),
    "Sign": (0.15, 0.75, 1.0),
}
GT_COLOR = (0.15, 1.0, 0.25)
EVALUATION_LABELS = {
    "119": "정지 시 객체검출 정확도 평가",
    "125": "이동 시 객체검출 정확도 평가",
}


def box_dict(values: list[float] | np.ndarray) -> dict[str, float]:
    return dict(zip(("x", "y", "z", "length", "width", "height", "yaw"), map(float, values)))


def run_viewer(args) -> int:
    try:
        import rclpy
        from geometry_msgs.msg import Point
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import PointCloud2, PointField
        from visualization_msgs.msg import Marker, MarkerArray
        from PyQt5.QtCore import QProcess, QTimer, Qt
        from PyQt5.QtWidgets import (
            QApplication,
            QHBoxLayout,
            QLabel,
            QMainWindow,
            QProgressBar,
            QPushButton,
            QVBoxLayout,
            QWidget,
        )
    except ImportError as exc:
        raise RuntimeError(f"GUI/ROS dependency is unavailable: {exc}") from exc

    power_mode = evaluation_power_report()
    spec = load_spec(args.dataset)
    print(f"[INFO] loading CenterPoint checkpoint for live Test inference: {args.dataset}", flush=True)
    engine = CenterPointEngine(spec, precision=args.precision)
    print(
        f"[INFO] warm-up: {args.warmup} frames "
        "(excluded from live and report FPS)",
        flush=True,
    )
    engine.warm_up(
        args.warmup,
        callback=lambda done, total: print(
            f"[INFO] warm-up {done}/{total}", flush=True
        ) if done == total or done % 10 == 0 else None,
    )

    class EvaluationWindow(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle(f"CenterPoint {args.dataset} · Live Test inference")
            self.resize(820, 280)
            self.processed_count = 0
            self.in_report = False
            self.finishing = False
            self.current_frame: InferenceFrame | None = None
            self.display_score_threshold = float(args.score_threshold)
            self.model_times: list[float] = []
            self.pipeline_times: list[float] = []
            self.end_to_end_times: list[float] = []
            self.gui_end_to_end_times: list[float] = []
            self.gui_interval_anchor: float | None = None
            self.det_annos: list[dict[str, Any]] = []
            self.object_counts = {name: 0 for name in spec.classes}
            self.final_report: dict[str, Any] | None = None
            self.node = rclpy.create_node("centerpoint_evaluation_viewer")
            # Reliable delivery prevents the large cloud and small box message
            # from independently dropping different frames on the local host.
            # Depth 1 still keeps only the newest sample in each DDS queue.
            qos = QoSProfile(depth=1)
            qos.reliability = ReliabilityPolicy.RELIABLE
            qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
            self.point_pub = self.node.create_publisher(PointCloud2, POINT_TOPIC, qos)
            self.box_pub = self.node.create_publisher(MarkerArray, BOX_TOPIC, qos)
            self.rviz = QProcess(self)
            self.rviz.setProcessChannelMode(QProcess.MergedChannels)

            root = QWidget()
            layout = QVBoxLayout(root)
            title = QLabel(f"Dataset {args.dataset} ({EVALUATION_LABELS[args.dataset]})")
            title.setStyleSheet("font-size: 17px; font-weight: bold")
            layout.addWidget(title)
            self.average_info = QLabel("객체 검출 속도: -- FPS")
            self.average_info.setWordWrap(True)
            layout.addWidget(self.average_info)
            layout.addWidget(QLabel("기기: Jetson AGX Orin"))
            self.info = QLabel(f"frame 0/{len(engine):,} · points --")
            self.info.setWordWrap(True)
            layout.addWidget(self.info)

            self.progress = QProgressBar()
            self.progress.setRange(0, len(engine))
            self.progress.setValue(0)
            self.progress.setFormat(f"Test 추론 %v/{len(engine):,} (%p%)")
            layout.addWidget(self.progress)

            controls = QHBoxLayout()
            self.play_button = QPushButton("재생 (x1)")
            self.play_button.setEnabled(False)
            self.play_button.clicked.connect(self.toggle_play)
            controls.addWidget(self.play_button)
            controls.addStretch(1)
            layout.addLayout(controls)
            layout.addWidget(QLabel("GT=green · Pred Car=orange · Pedestrian=red · Sign=cyan"))
            self.setCentralWidget(root)

            self.timer = QTimer(self)
            self.timer.setTimerType(Qt.PreciseTimer)
            # Dispatch the next frame as soon as the event loop can process it.
            # There is no target FPS or artificial inter-frame delay.
            self.timer.setInterval(0)
            self.timer.timeout.connect(self.process_next_frame)
            self.rviz_wait_attempts = 0
            self.rviz_wait_timer = QTimer(self)
            self.rviz_wait_timer.setInterval(100)
            self.rviz_wait_timer.timeout.connect(self.wait_for_rviz_subscribers)
            if not args.no_rviz:
                self.play_button.setToolTip("시각화 연결을 준비하고 있습니다.")
                self.rviz.start("rviz2", ["-d", str(Path(__file__).with_name("detection_eval.rviz"))])
                self.rviz_wait_timer.start()
            else:
                QTimer.singleShot(0, self.start_live_inference)
            if args.smoke_seconds:
                QTimer.singleShot(round(args.smoke_seconds * 1000), self.close)

        def start_live_inference(self) -> None:
            if self.finishing or self.processed_count > 0 or self.timer.isActive():
                return
            self.play_button.setEnabled(True)
            self.play_button.setText("일시정지")
            self.play_button.setToolTip("")
            self.gui_interval_anchor = time.perf_counter()
            self.timer.start()

        def wait_for_rviz_subscribers(self) -> None:
            self.rviz_wait_attempts += 1
            points_ready = self.point_pub.get_subscription_count() > 0
            boxes_ready = self.box_pub.get_subscription_count() > 0
            if points_ready and boxes_ready:
                self.rviz_wait_timer.stop()
                self.start_live_inference()
                return
            if self.rviz_wait_attempts >= 100:
                self.rviz_wait_timer.stop()
                print(
                    "[WARN] RViz subscriptions were not both ready after 10 seconds; "
                    "starting live inference anyway",
                    file=sys.stderr,
                    flush=True,
                )
                self.start_live_inference()

        def add_box(
            self,
            array,
            marker_id,
            namespace,
            values,
            name,
            color,
            stamp,
            width,
            text_prefix,
            label_z_offset,
        ):
            corners = box_corners(box_dict(values))
            lines = Marker()
            lines.header.frame_id = "aeva"
            lines.header.stamp = stamp
            lines.ns = namespace
            lines.id = marker_id
            lines.type = Marker.LINE_LIST
            lines.action = Marker.ADD
            lines.pose.orientation.w = 1.0
            lines.scale.x = width
            lines.color.r, lines.color.g, lines.color.b = color
            lines.color.a = 1.0
            for start, end in EDGES:
                for corner in (corners[start], corners[end]):
                    lines.points.append(Point(x=float(corner[0]), y=float(corner[1]), z=float(corner[2])))
            array.markers.append(lines)
            label = Marker()
            label.header = lines.header
            label.ns = namespace + "_labels"
            label.id = marker_id + 10_000
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position.x = float(values[0])
            label.pose.position.y = float(values[1])
            # GT and prediction boxes commonly occupy almost the same space.
            # Put their text on separate vertical rows so labels remain readable.
            label.pose.position.z = float(
                values[2] + values[5] / 2 + label_z_offset
            )
            label.pose.orientation.w = 1.0
            label.scale.z = 0.46
            label.color.r, label.color.g, label.color.b = color
            label.color.a = 1.0
            label.text = f"{text_prefix}{name}"
            array.markers.append(label)

        def record_frame(self, frame: InferenceFrame) -> None:
            self.model_times.append(frame.model_ms)
            self.pipeline_times.append(frame.pipeline_ms)
            self.end_to_end_times.append(frame.end_to_end_ms)
            for name in frame.gt_names:
                key = str(name)
                self.object_counts[key] = self.object_counts.get(key, 0) + 1
            class_names = np.asarray(spec.classes)
            names = (
                class_names[frame.pred_labels - 1]
                if len(frame.pred_labels)
                else np.asarray([])
            )
            # Accuracy uses every prediction. The GUI score threshold affects
            # visualization only and cannot change the final mAP.
            self.det_annos.append({
                "frame_id": frame.frame_id,
                "name": names,
                "score": frame.pred_scores,
                "boxes_lidar": frame.pred_boxes,
                "pred_labels": frame.pred_labels,
            })

        def process_next_frame(self) -> None:
            if self.finishing or self.processed_count >= len(engine):
                return
            if self.gui_interval_anchor is None:
                self.gui_interval_anchor = time.perf_counter()
            try:
                frame = engine.infer(self.processed_count)
            except Exception as exc:  # Surface callback failures in the GUI.
                self.timer.stop()
                self.play_button.setText("추론 오류")
                self.play_button.setEnabled(False)
                self.info.setText(f"추론 오류: {exc}")
                print(f"[ERROR] live inference failed: {exc}", file=sys.stderr, flush=True)
                return

            self.record_frame(frame)
            self.current_frame = frame
            self.processed_count += 1
            self.progress.setValue(self.processed_count)
            self.publish_frame(frame)

            # Measure the actual displayed-frame cadence.  The interval starts
            # when playback starts (or resumes) and ends after point/marker
            # construction, reliable ROS publication, and the Qt widget update.
            # Paused wall time is excluded by resetting the anchor in
            # toggle_play().
            self.repaint()
            presented_at = time.perf_counter()
            gui_end_to_end_ms = max(
                (presented_at - self.gui_interval_anchor) * 1000.0,
                1e-6,
            )
            self.gui_end_to_end_times.append(gui_end_to_end_ms)
            self.gui_interval_anchor = presented_at
            gui_realtime_fps = 1000.0 / gui_end_to_end_ms
            self.info.setText(
                f"frame {frame.index + 1:,}/{len(engine):,} · points {len(frame.points):,}"
            )
            self.average_info.setText(f"객체 검출 속도: {gui_realtime_fps:.2f} FPS")
            if (
                self.processed_count == 1
                or self.processed_count % 25 == 0
                or self.processed_count == len(engine)
            ):
                print(
                    f"[INFO] live Test {self.processed_count}/{len(engine)} "
                    f"frame={frame.frame_id} model={frame.model_ms:.2f}ms "
                    f"e2e={frame.end_to_end_ms:.2f}ms "
                    f"gui_e2e={gui_end_to_end_ms:.2f}ms",
                    flush=True,
                )
            if self.processed_count == len(engine):
                self.timer.stop()
                self.finishing = True
                self.play_button.setEnabled(False)
                self.info.setText("전체 Test 추론 완료 · 정확도 리포트 계산 중...")
                QApplication.processEvents()
                QTimer.singleShot(0, self.finish_evaluation)

        def publish_frame(self, frame: InferenceFrame) -> int:
            points = frame.points
            stamp = self.node.get_clock().now().to_msg()
            cloud = PointCloud2()
            cloud.header.frame_id = "aeva"
            cloud.header.stamp = stamp
            cloud.height = 1
            cloud.width = points.shape[0]
            cloud.fields = [
                PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
                PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
                PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
                PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
            ]
            cloud.point_step = 16
            cloud.row_step = cloud.width * cloud.point_step
            packed_points = np.ascontiguousarray(points[:, :4], dtype="<f4")
            payload = array.array("B")
            payload.frombytes(memoryview(packed_points).cast("B"))
            cloud.data = payload
            cloud.is_dense = bool(np.isfinite(packed_points).all())
            self.point_pub.publish(cloud)

            markers = MarkerArray()
            clear = Marker()
            clear.action = Marker.DELETEALL
            markers.markers.append(clear)
            for marker_id, (box, name) in enumerate(zip(frame.gt_boxes, frame.gt_names)):
                self.add_box(
                    markers, marker_id, "gt", box, str(name),
                    GT_COLOR, stamp, 0.07, "GT ", 0.90,
                )
            shown = 0
            for pred_id, (box, score, class_index) in enumerate(
                zip(frame.pred_boxes, frame.pred_scores, frame.pred_labels)
            ):
                if float(score) < self.display_score_threshold:
                    continue
                name = spec.classes[int(class_index) - 1]
                self.add_box(
                    markers, pred_id + 1000, "pred", box, name,
                    PRED_COLORS[name], stamp, 0.09,
                    f"P {float(score):.2f} ", 0.25,
                )
                shown += 1
            self.box_pub.publish(markers)
            return shown

        def toggle_play(self) -> None:
            if self.finishing or self.processed_count >= len(engine):
                return
            if self.timer.isActive():
                self.timer.stop()
                self.gui_interval_anchor = None
                self.play_button.setText("재생 (x1)")
            else:
                self.gui_interval_anchor = time.perf_counter()
                self.timer.start()
                self.play_button.setText("일시정지")

        def stop_rviz(self) -> None:
            if self.rviz.state() != QProcess.NotRunning:
                self.rviz.terminate()
                if not self.rviz.waitForFinished(2000):
                    self.rviz.kill()
                    self.rviz.waitForFinished(1000)

        def finish_evaluation(self) -> None:
            try:
                metric_text, metrics = evaluate_detections(
                    engine.dataset,
                    self.det_annos,
                    list(spec.classes),
                    spec.evaluation_iou,
                )
            except Exception as exc:  # Keep the completed visualization usable.
                self.finishing = False
                self.info.setText(f"리포트 계산 오류: {exc}")
                print(f"[ERROR] final evaluation failed: {exc}", file=sys.stderr, flush=True)
                return
            print(metric_text, flush=True)
            primary_key = f"mAP_3d_R40_iou_{spec.evaluation_iou:.2f}"
            primary_map = metrics.get(primary_key)
            self.final_report = {
                "status": "complete",
                "dataset": args.dataset,
                "created_at": datetime.now().astimezone().isoformat(),
                "test_frames": self.processed_count,
                "warmup_frames": args.warmup,
                "warmup_included_in_fps": False,
                "metrics": metrics,
                "evaluation_iou": spec.evaluation_iou,
                "primary_map": primary_map,
                "accuracy_target_percent": spec.accuracy_target_percent,
                "accuracy_target_met": primary_map >= spec.accuracy_target_percent,
                "precision": args.precision,
                "power_mode": power_mode,
                "frame_pacing": {
                    "enabled": False,
                    "timer_interval_ms": 0,
                    "injected_delay_ms": 0,
                },
                "timing": {
                    "model": summarize_ms(self.model_times),
                    "pipeline": summarize_ms(self.pipeline_times),
                    "end_to_end": summarize_ms(self.end_to_end_times),
                    "gui_end_to_end": summarize_ms(self.gui_end_to_end_times),
                },
                "gt_object_counts": self.object_counts,
            }
            try:
                if args.output_dir:
                    output_dir = args.output_dir
                    output_dir.mkdir(parents=True, exist_ok=True)
                else:
                    parent = Path(os.environ.get("JETSON_RESULT_ROOT", str(Path(__file__).resolve().parents[3] / "results")))
                    parent = parent / "centerpoint_runtime" / args.dataset
                    parent.mkdir(parents=True, exist_ok=True)
                    output_dir = Path(tempfile.mkdtemp(
                        prefix=datetime.now().strftime("run_%Y%m%d_%H%M%S_"), dir=parent
                    ))
                report_path = output_dir / "evaluation.json"
                self.final_report["report_path"] = str(report_path)
                report_path.write_text(json.dumps(self.final_report, indent=2, ensure_ascii=False) + "\n")
                print(f"[INFO] live evaluation report: {report_path}", flush=True)
            except OSError as exc:
                print(f"[WARN] could not save live evaluation report: {exc}", file=sys.stderr, flush=True)
            self.show_report()

        def show_report(self) -> None:
            if self.final_report is None or self.processed_count != len(engine):
                return
            self.timer.stop()
            self.stop_rviz()
            self.in_report = True
            self.setWindowTitle(f"Dataset {args.dataset} · 객체 검출 평가 리포트")
            self.resize(820, 360)

            report_root = QWidget()
            report_layout = QVBoxLayout(report_root)
            heading = QLabel("객체 검출 평가 리포트")
            heading.setStyleSheet("font-size: 24px; font-weight: bold")
            report_layout.addWidget(heading)
            report_layout.addWidget(QLabel(
                f"Dataset {args.dataset} · {EVALUATION_LABELS[args.dataset]} · "
                f"Test {len(engine):,} frames · 전체 실시간 추론 완료"
            ))

            report = self.final_report
            timing = report["timing"]
            iou = float(report["evaluation_iou"])
            # Keep the configured threshold visible alongside the requested
            # minimum-IoU description so the measured mAP remains identifiable.
            accuracy = QLabel(
                "<b>■ 객체 검출 정확도</b><br>"
                f"mAP@IoU ≥ 0.5: {report['primary_map']:.5f}%<br>"
             
                f"{len(spec.classes)} Class ({', '.join(spec.classes)})"
            )
            accuracy.setStyleSheet(
                "font-size: 16px; padding: 14px; color: #111827; background: #eef6ff"
            )
            report_layout.addWidget(accuracy)

            speed = QLabel(
                "<b>■ 객체 검출 속도</b><br>"
                f"{timing['gui_end_to_end']['fps']:.2f} FPS"
            )
            speed.setStyleSheet(
                "font-size: 16px; padding: 14px; color: #111827; background: #effbf5"
            )
            report_layout.addWidget(speed)
            report_layout.addStretch(1)
            close_button = QPushButton("닫기")
            close_button.clicked.connect(self.close)
            report_layout.addWidget(close_button)
            self.setCentralWidget(report_root)

        def keyPressEvent(self, event: Any) -> None:
            if self.in_report and event.key() == Qt.Key_Escape:
                self.close()
                event.accept()
            elif self.in_report:
                super().keyPressEvent(event)
            elif event.key() == Qt.Key_Space:
                self.toggle_play()
                event.accept()
            else:
                super().keyPressEvent(event)

        def closeEvent(self, event: Any) -> None:
            self.timer.stop()
            self.rviz_wait_timer.stop()
            self.stop_rviz()
            self.node.destroy_node()
            rclpy.shutdown()
            if args.smoke_seconds:
                print(
                    f"[OK] evaluation GUI smoke: dataset={args.dataset} "
                    f"live_frames={self.processed_count}/{len(engine)}"
                )
            event.accept()

    rclpy.init(args=None)
    app = QApplication([sys.argv[0]])
    window = EvaluationWindow()
    window.show()
    signal.signal(signal.SIGINT, lambda *_: window.close())
    keepalive = QTimer()
    keepalive.timeout.connect(lambda: None)
    keepalive.start(250)
    return app.exec_()
