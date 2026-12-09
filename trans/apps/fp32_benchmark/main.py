"""Run strict FP32 benchmarks and save a reproducible visual result."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from datetime import datetime
from hashlib import sha256
import html
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time

APP = Path(__file__).resolve().parent
TRANS = APP.parents[1]
REFERENCE = 5.32
GRAPH_REFRESH_MS = 100
LAUNCHES_PER_SAMPLE = 5
COLORS = {"fma": "#38d5b0"}
NAMES = {"fma": "FP32 FMA"}
SPEC_URL = "https://www.nvidia.com/content/dam/en-zz/Solutions/gtcf21/jetson-orin/nvidia-jetson-agx-orin-technical-brief.pdf"


def read_text(path: Path):
    try:
        return path.read_text().replace("\0", "").strip()
    except OSError:
        return None


def telemetry():
    result = {}
    for path in Path("/sys/class/devfreq").glob("*gpu*"):
        for name in ("cur_freq", "max_freq", "min_freq"):
            raw = read_text(path / name)
            if raw and raw.isdigit():
                result[f"gpu_{name}_mhz"] = int(raw) / 1e6
    for path in Path("/sys/class/thermal").glob("thermal_zone*"):
        kind = read_text(path / "type") or ""
        if "gpu" in kind.lower():
            raw = read_text(path / "temp")
            if raw:
                result["gpu_temperature_c"] = float(raw) / 1000
    return result


def sample_operations(sample):
    """Read explicit work totals, with compatibility for older fixed batches."""
    if "operations" in sample:
        return sample["operations"]
    return sample["operations_per_launch"] * sample["repeats"]


class PlaybackTimeline:
    """Replay recorded timestamps at 1x speed, excluding time spent paused."""
    def __init__(self, timestamps, duration, clock=None):
        self.timestamps = tuple(float(value) for value in timestamps)
        if any(not math.isfinite(value) or value < 0 for value in self.timestamps):
            raise ValueError("Playback timestamps must be finite and nonnegative")
        if any(a > b for a, b in zip(self.timestamps, self.timestamps[1:])):
            raise ValueError("Playback timestamps must be in recording order")
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("Playback duration must be finite and nonnegative")
        self.duration_s = max(duration, self.timestamps[-1] if self.timestamps else 0)
        self.clock = clock or time.monotonic
        self.position_s = 0.0
        self.running = False
        self._offset = 0.0
        self._started = 0.0

    def play(self):
        if self.running:
            return
        if self.position_s >= self.duration_s:
            self.position_s = 0.0
        self._offset = self.position_s
        self._started = self.clock()
        self.running = True

    def pause(self):
        self.tick()
        self.running = False

    def restart(self):
        self.running = False
        self.position_s = 0.0
        self.play()

    def tick(self):
        if self.running:
            self.position_s = min(self.duration_s, self._offset + max(0.0, self.clock() - self._started))
        finished = self.position_s >= self.duration_s
        if finished:
            self.running = False
        return self.position_s, bisect_right(self.timestamps, self.position_s + 1e-9), finished


def summarize(samples, validations, status):
    """Report FMA throughput as total useful work over total GPU event time."""
    phases = {}
    for phase in NAMES:
        rows = [row for row in samples if row["phase"] == phase]
        if not rows:
            continue
        values = [row["tflops"] for row in rows]
        total_ops = sum(sample_operations(row) for row in rows)
        seconds = sum(row["gpu_ms"] for row in rows) / 1000
        valid = validations.get(phase, {}).get("passed") is True and status == "complete"
        phases[phase] = {
            "samples": len(rows), "best_tflops": max(values),
            "median_tflops": statistics.median(values),
            "aggregate_tflops": total_ops / seconds / 1e12,
            "minimum_tflops": min(values),
            "best_percent_of_5_32": max(values) / REFERENCE * 100,
            "numerically_validated": valid,
            "best_reaches_5_32": max(values) >= REFERENCE if valid else None,
            "aggregate_reaches_5_32": total_ops / seconds / 1e12 >= REFERENCE if valid else None,
        }
    return phases


def validate_fma_sass(sass):
    """Verify the counted loop, rather than mistaking constant setup for math."""
    instructions = [
        (int(match.group(1), 16), match.group(2))
        for match in re.finditer(r"/\*([0-9a-f]+)\*/\s+([^\n]+?);", sass, re.I)
    ]
    if re.search(r"\b(?:HMMA|IMMA|HGMMA)\b", sass):
        raise ValueError("Tensor matrix instructions found in custom FMA kernel")
    loops = []
    for address, instruction in instructions:
        branch = re.search(r"\bBRA\s+0x([0-9a-f]+)", instruction, re.I)
        if branch and int(branch.group(1), 16) < address:
            begin = int(branch.group(1), 16)
            body = [op for pc, op in instructions if begin <= pc <= address]
            count = sum(bool(re.search(r"\bFFMA\b", op)) for op in body)
            if count:
                if re.search(r"\b(?:HFMA2|HMUL2|HADD2|F2FP)\b", "\n".join(body)):
                    raise ValueError("Reduced-precision instructions found in the counted loop")
                loops.append((begin, address, count))
    if len(loops) != 1 or loops[0][2] != 16 * 16:
        raise ValueError("Expected exactly 256 FP32 FFMA instructions per outer loop iteration")
    # nvcc may materialize an integer constant with HFMA2.MMA(-0, 0, bits).
    # It is outside the repeated math loop and is not counted as useful work.
    return {"fp32_ffma_present": True, "tensor_mma_present": False,
            "counted_loop_ffma_instructions": loops[0][2],
            "counted_loop_begin_pc": loops[0][0], "counted_loop_end_pc": loops[0][1],
            "counted_loop_uses_only_fp32_math": True}


class Measurement:
    def __init__(self, args, emit):
        self.args, self.emit = args, emit
        self.cancel = threading.Event()
        self.process = None
        result_root = args.result_root.resolve()
        result_root.mkdir(parents=True, exist_ok=True)
        self.output = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("run_%Y%m%d_%H%M%S_"), dir=result_root))
        self.report = {
            "schema_version": 4, "status": "preparing", "samples": [], "validations": {},
            "created_at": datetime.now().astimezone().isoformat(), "output_dir": str(self.output),
            "reference_tflops": REFERENCE, "reference_kind": "official theoretical FP32 CUDA-core peak",
            "scope": "native FP32 arithmetic; CUDA-event GPU time; allocation, copies, validation, warm-up and GUI excluded",
            "fma_count": "threads * executed iterations * 16 unroll * 16 accumulators * 2 FLOP/FMA",
            "sources": {"specification": SPEC_URL},
            "host": {"system": platform.platform(), "device_tree_model": read_text(Path("/proc/device-tree/model")),
                     "compatible": read_text(Path("/proc/device-tree/compatible")), "telemetry_before": telemetry()},
            "settings": {"measurement_seconds": args.seconds, "method": "fma",
                         "graph_refresh_ms": GRAPH_REFRESH_MS,
                         "measurement_strategy": "fixed_batch_cuda_events", "iterations_per_launch": 4096,
                         "kernel_launches_per_sample": LAUNCHES_PER_SAMPLE,
                         "headless": args.headless, "clock_settings_changed": False},
        }

    def stop(self):
        self.cancel.set()
        if self.process and self.process.poll() is None:
            self.process.terminate()

    def command(self, args, log_name, timeout=60):
        with (self.output / log_name).open("w") as stream:
            self.process = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT)
            try:
                code = self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
                raise RuntimeError(f"Command timed out; see {log_name}")
        if self.cancel.is_set():
            raise InterruptedError("measurement stopped")
        if code:
            raise RuntimeError(f"Command failed ({code}); see {log_name}")

    def run(self):
        self.emit({"type": "output", "path": str(self.output)})
        try:
            nvcc = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc"
            if not nvcc.is_file():
                raise RuntimeError(f"CUDA compiler not found: {nvcc}")
            power = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True)
            self.report["host"]["power_mode"] = power.stdout.strip()
            source = APP / "benchmark.cu"
            binary = self.output / "benchmark"
            command = [str(nvcc), "-O3", "-std=c++17", "-arch=sm_87", "-lineinfo", "-Xptxas=-v",
                       str(source), "-o", str(binary)]
            self.report["build"] = {"command": command, "source_sha256": sha256(source.read_bytes()).hexdigest()}
            shutil.copyfile(source, self.output / "benchmark.cu")
            self.command(command, "build.log")
            self.command([str(nvcc), "--version"], "nvcc_version.txt")
            self.command([str(nvcc.with_name("cuobjdump")), "--dump-sass", str(binary)], "benchmark.sass")
            sass = (self.output / "benchmark.sass").read_text()
            precision_evidence = validate_fma_sass(sass)
            self.report["build"].update({"binary_sha256": sha256(binary.read_bytes()).hexdigest(),
                                          "sass_sha256": sha256(sass.encode()).hexdigest(),
                                          **precision_evidence})
            self.report["status"] = "running"
            self.emit({"type": "ready"})
            env = dict(os.environ, NVIDIA_TF32_OVERRIDE="0")
            with (self.output / "stderr.log").open("w") as err, (self.output / "samples.jsonl").open("w") as raw:
                self.process = subprocess.Popen([str(binary), str(self.args.seconds)],
                                                stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1, env=env)
                complete = False
                for line in self.process.stdout:
                    event = json.loads(line)
                    if event["type"] == "sample":
                        for key in ("gpu_ms", "operations", "tflops"):
                            if not math.isfinite(event[key]) or event[key] <= 0:
                                raise ValueError("invalid benchmark sample")
                        if event["operations"] != event["operations_per_iteration"] * event["iterations_executed"]:
                            raise ValueError("FMA iteration/operation count mismatch")
                        if event["iterations_per_launch"] != 4096 or event["iterations_executed"] != 4096 * event["kernel_launches"]:
                            raise ValueError("Expected unchanged full-size FMA kernels")
                        if event["kernel_launches"] != LAUNCHES_PER_SAMPLE or event["repeats"] != LAUNCHES_PER_SAMPLE:
                            raise ValueError("Expected five FMA kernels per timing sample")
                        if event["operations"] != event["operations_per_launch"] * LAUNCHES_PER_SAMPLE:
                            raise ValueError("FMA batch/operation count mismatch")
                        expected = sample_operations(event) / event["gpu_ms"] / 1e9
                        if not math.isclose(event["tflops"], expected, rel_tol=1e-10):
                            raise ValueError("FLOP/time arithmetic mismatch")
                        event.update(telemetry())
                        self.report["samples"].append(event)
                    elif event["type"] == "device":
                        self.report["device"] = event
                        if "p3701-0005" not in (self.report["host"]["compatible"] or ""):
                            raise RuntimeError("5.32 TFLOPS reference requires the AGX Orin 64GB module")
                        maximum = self.report["host"]["telemetry_before"].get("gpu_max_freq_mhz")
                        self.report["hardware_theoretical_tflops"] = event["cuda_cores"] * maximum * 1e6 * 2 / 1e12 if maximum else None
                    elif event["type"] == "validation":
                        self.report["validations"][event["phase"]] = event
                    elif event["type"] == "measurement_end":
                        self.report["measurement"] = event
                    elif event["type"] == "complete":
                        complete = True
                    raw.write(json.dumps(event, ensure_ascii=False) + "\n")
                    raw.flush()
                    self.emit(event)
                code = self.process.wait(timeout=10)
                expected_phases = {"fma"}
                checked = {key for key, value in self.report["validations"].items() if value.get("passed") is True}
                if self.cancel.is_set():
                    raise InterruptedError("measurement stopped")
                duration = self.report.get("measurement", {}).get("elapsed_s", 0)
                if code or not complete or checked != expected_phases or duration < self.args.seconds:
                    raise RuntimeError(f"Benchmark or numerical validation incomplete; see {self.output / 'stderr.log'}")
            self.report["status"] = "complete"
        except (Exception, KeyboardInterrupt) as exc:
            self.stop()
            if self.process:
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.report["status"] = "stopped" if self.cancel.is_set() and isinstance(exc, (InterruptedError, KeyboardInterrupt)) else "failed"
            self.report["error"] = str(exc)
        self.report["completed_at"] = datetime.now().astimezone().isoformat()
        self.report["host"]["telemetry_after"] = telemetry()
        self.report["summary"] = summarize(self.report["samples"], self.report["validations"], self.report["status"])
        duration = self.report.get("measurement", {}).get("elapsed_s", 0)
        self.report["observation_wall_tflops"] = (
            sum(sample_operations(row) for row in self.report["samples"]) / duration / 1e12
            if self.report["status"] == "complete" and duration > 0 else None
        )
        self.report["best_reaches_5_32"] = (
            any(row["best_reaches_5_32"] for row in self.report["summary"].values())
            if self.report["status"] == "complete" else None
        )
        (self.output / "result.json").write_text(json.dumps(self.report, ensure_ascii=False, indent=2) + "\n")
        export_report(self.report)
        self.emit({"type": "saved", "report": self.report})
        return self.report


def configure_plotting():
    import matplotlib
    from matplotlib import font_manager
    font_file = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    families = ["DejaVu Sans"]
    if font_file.is_file():
        # Matplotlib sees the first face (JP) of the TTC; it also has Korean glyphs.
        font_manager.fontManager.addfont(str(font_file))
        families.insert(0, font_manager.FontProperties(fname=str(font_file)).get_name())
    matplotlib.rcParams.update({"font.family": families, "axes.unicode_minus": False,
                               "font.size": 10, "figure.facecolor": "#0b1220", "axes.facecolor": "#111c2e",
                               "text.color": "#e6edf7", "axes.labelcolor": "#a8b8ce", "xtick.color": "#a8b8ce",
                               "ytick.color": "#a8b8ce", "axes.edgecolor": "#2b3c54", "savefig.facecolor": "#0b1220"})


def draw_chart(figure, samples):
    figure.clear()
    ax = figure.add_subplot(111)
    for phase in NAMES:
        rows = [row for row in samples if row["phase"] == phase]
        ax.plot([row["elapsed_s"] for row in rows], [row["tflops"] for row in rows],
                color=COLORS[phase], label=NAMES[phase], linewidth=1.8)
    ax.axhline(REFERENCE, color="#ffc56b", linestyle="--", linewidth=1.4, label="이론 사양 5.32 TFLOPS")
    ax.set_ylim(0, max(6.0, max((row["tflops"] for row in samples), default=0) * 1.12))
    ax.set_xlim(0, max(10, max((row["elapsed_s"] for row in samples), default=0) * 1.05))
    ax.set_xlabel("측정 경과 시간 (초)")
    ax.set_ylabel("실측 FP32 처리량 (TFLOPS)")
    ax.grid(axis="y", alpha=0.14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", facecolor="#111c2e", edgecolor="#2b3c54", labelcolor="#e6edf7")
    figure.subplots_adjust(left=0.085, right=0.975, bottom=0.19, top=0.95)


def export_report(report):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    configure_plotting()
    figure = Figure(figsize=(13.6, 8.4), dpi=140)
    FigureCanvasAgg(figure)
    draw_chart(figure, report["samples"])
    figure.subplots_adjust(left=0.08, right=0.97, bottom=0.12, top=0.67)
    title = "GPU 성능 측정 보고서"
    if report["status"] != "complete":
        title += " (측정 미완료)"
    figure.text(0.06, 0.935, title, fontsize=21, weight="bold")
    target = report.get("settings", {}).get("measurement_seconds", report.get("settings", {}).get("seconds_per_method", 30))
    figure.text(0.06, 0.89, f"Jetson AGX Orin 64GB   ·   FP32 FMA   ·   {target:g}초 측정", color="#a8b8ce", fontsize=11)
    summary = report.get("summary", {})
    best = max((row["best_tflops"] for row in summary.values()), default=0)
    average = summary.get("fma", {}).get("aggregate_tflops", 0)
    cards = [("전체 평균", f"{average:.3f}", "TFLOPS", "#38d5b0"),
             ("실측 최고", f"{best:.3f}", "TFLOPS", "#8fa9ff"),
             ("이론 사양", "5.32", "TFLOPS", "#ffc56b")]
    for x, (label, number, unit, color) in zip((0.06, 0.38, 0.70), cards):
        figure.text(x, 0.825, label, color="#a8b8ce", fontsize=11)
        figure.text(x, 0.746, number, color=color, fontsize=33, weight="bold")
        figure.text(x + 0.18, 0.753, unit, color="#a8b8ce", fontsize=12)
    destination = Path(report["output_dir"])
    figure.savefig(destination / "report.png")
    # Standalone viewing/sharing; embedded PNG, no server or network dependency.
    import base64
    encoded = base64.b64encode((destination / "report.png").read_bytes()).decode()
    body = ('<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>GPU 성능 측정 보고서</title><style>body{margin:0;background:#0b1220;color:#e6edf7;font:16px sans-serif}'
            'main{max-width:1400px;margin:20px auto;padding:16px}img{width:100%;height:auto}a{color:#38d5b0}</style><main>'
            f'<img alt="GPU 실측 결과 그래프" src="data:image/png;base64,{encoded}">'
            f'<p>측정 시각: {html.escape(report["created_at"])} · 상태: {html.escape(report["status"])}</p>'
            '<p><a href="result.json">원본 결과 JSON</a> · <a href="samples.jsonl">측정 구간별 기록</a></p></main></html>')
    (destination / "report.html").write_text(body)


def gui(args):
    from PyQt5 import QtCore, QtGui, QtWidgets
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
    from matplotlib.transforms import Bbox
    configure_plotting()

    class LiveCanvas(FigureCanvasQTAgg):
        def blit(self, bbox=None):
            # Coalesce the chart paint with changing labels and progress.
            bounds = self.figure.bbox if bbox is None else bbox
            left, bottom, width, height = (value / self.device_pixel_ratio for value in bounds.bounds)
            self.update(QtCore.QRectF(left, self.height() - bottom - height, width, height).toAlignedRect())

    class ReportImage(QtWidgets.QLabel):
        def __init__(self):
            super().__init__()
            self.original = QtGui.QPixmap()
            self.setMinimumSize(300, 200)
            self.setAlignment(QtCore.Qt.AlignCenter)
            self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)

        def load(self, path):
            self.original = QtGui.QPixmap(str(path))
            self.fit()

        def fit(self):
            if not self.original.isNull():
                self.setPixmap(self.original.scaled(self.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

        def resizeEvent(self, event):
            super().resizeEvent(event)
            self.fit()

    class Worker(QtCore.QThread):
        event = QtCore.pyqtSignal(dict)

        def __init__(self):
            super().__init__()
            self.job = Measurement(args, self.event.emit)

        def run(self):
            try:
                self.job.run()
            except Exception as exc:
                self.event.emit({"type": "fatal", "message": str(exc)})

    class Window(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Jetson GPU 성능 검증")
            self.resize(1280, 860)
            self.setMinimumSize(1000, 720)
            self.setStyleSheet("QWidget{background:#0b1220;color:#e6edf7;font-family:'Noto Sans CJK KR';font-size:14px}"
                              "QPushButton{background:#20324a;border:1px solid #3b516d;border-radius:8px;padding:10px 20px}"
                              "QPushButton:hover{background:#2d4361}QPushButton:disabled{color:#64748b}"
                              "QProgressBar{border:0;background:#20324a;border-radius:5px;height:8px}"
                              "QProgressBar::chunk{background:#38d5b0;border-radius:5px}")
            outer = QtWidgets.QVBoxLayout(self)
            outer.setContentsMargins(0, 0, 0, 0)
            self.pages = QtWidgets.QStackedWidget()
            outer.addWidget(self.pages)
            live_page = QtWidgets.QWidget()
            self.pages.addWidget(live_page)
            layout = QtWidgets.QVBoxLayout(live_page)
            layout.setContentsMargins(32, 26, 32, 24)
            self.title = QtWidgets.QLabel("GPU 성능 검증")
            self.title.setStyleSheet("font-size:28px;font-weight:700")
            layout.addWidget(self.title)
            self.subtitle = QtWidgets.QLabel("Jetson AGX Orin 64GB")
            self.subtitle.setStyleSheet("color:#a8b8ce")
            layout.addWidget(self.subtitle)
            cards = QtWidgets.QHBoxLayout()
            self.values = []
            for label, color in (("현재 실측 TFLOPS", "#38d5b0"), ("실측 최고 TFLOPS", "#8fa9ff"), ("이론 사양 TFLOPS", "#ffc56b")):
                box = QtWidgets.QFrame()
                box.setStyleSheet("QFrame{background:#111c2e;border-radius:12px}")
                stack = QtWidgets.QVBoxLayout(box)
                stack.setContentsMargins(22, 16, 22, 16)
                caption = QtWidgets.QLabel(label)
                caption.setStyleSheet("color:#a8b8ce;font-size:13px")
                value = QtWidgets.QLabel("5.32" if "이론" in label else "—")
                value.setStyleSheet(f"color:{color};font-size:44px;font-weight:700")
                stack.addWidget(caption); stack.addWidget(value)
                cards.addWidget(box)
                self.values.append(value)
            layout.addLayout(cards)
            self.status = QtWidgets.QLabel("CUDA 벤치마크 준비 중…")
            layout.addWidget(self.status)
            self.progress = QtWidgets.QProgressBar()
            self.progress.setTextVisible(False)
            self.progress.setRange(0, 0)
            layout.addWidget(self.progress)
            self.figure = Figure(figsize=(11, 4))
            self.canvas = LiveCanvas(self.figure)
            draw_chart(self.figure, [])
            self.live_axes = self.figure.axes[0]
            self.live_axes.set_xlim(0, max(1, args.seconds))
            self.live_line = self.live_axes.lines[0]
            self.live_line.set_animated(True)
            self.live_background = None
            self.live_drawn_count = 0
            self.canvas.mpl_connect("draw_event", self.cache_live_background)
            layout.addWidget(self.canvas, 1)
            buttons = QtWidgets.QHBoxLayout()
            self.stop_button = QtWidgets.QPushButton("측정 중지")
            self.play_button = QtWidgets.QPushButton("일시정지")
            self.restart_button = QtWidgets.QPushButton("처음부터")
            self.play_button.hide()
            self.restart_button.hide()
            self.folder_button = QtWidgets.QPushButton("결과 폴더 열기")
            self.report_button = QtWidgets.QPushButton("전체 보고서")
            self.report_button.setEnabled(False)
            buttons.addWidget(self.stop_button)
            buttons.addWidget(self.play_button)
            buttons.addWidget(self.restart_button)
            buttons.addStretch()
            buttons.addWidget(self.folder_button); buttons.addWidget(self.report_button)
            layout.addLayout(buttons)
            self.samples, self.validations = [], {}
            self.phase, self.dirty, self.completed, self.close_pending = None, True, False, False
            self.worker = None
            self.output = None
            self.saved_report = None
            self.replay = None
            self.replay_samples = []
            self.replay_visible_count = -1
            self.stop_button.clicked.connect(self.stop)
            self.play_button.clicked.connect(self.toggle_replay)
            self.restart_button.clicked.connect(lambda: self.start_replay())
            self.folder_button.clicked.connect(lambda: self.open_path(self.output))
            self.report_button.clicked.connect(self.show_full_report)
            self.report_page = QtWidgets.QWidget()
            report_layout = QtWidgets.QVBoxLayout(self.report_page)
            report_layout.setContentsMargins(16, 12, 16, 16)
            self.report_image = ReportImage()
            report_layout.addWidget(self.report_image, 1)
            report_actions = QtWidgets.QHBoxLayout()
            report_actions.addStretch()
            self.replay_button = QtWidgets.QPushButton("결과 재생")
            self.replay_button.clicked.connect(lambda: self.start_replay())
            report_folder = QtWidgets.QPushButton("결과 폴더 열기")
            report_html = QtWidgets.QPushButton("HTML 보고서 열기")
            close = QtWidgets.QPushButton("닫기")
            report_folder.clicked.connect(lambda: self.open_path(self.output))
            report_html.clicked.connect(lambda: self.open_path(self.output / "report.html"))
            close.clicked.connect(self.close)
            for button in (self.replay_button, report_folder, report_html, close):
                report_actions.addWidget(button)
            report_layout.addLayout(report_actions)
            self.pages.addWidget(self.report_page)
            self.timer = QtCore.QTimer(self)
            self.timer.setTimerType(QtCore.Qt.PreciseTimer)
            self.timer.timeout.connect(self.refresh)
            self.timer.start(GRAPH_REFRESH_MS)
            self.replay_timer = QtCore.QTimer(self)
            self.replay_timer.setTimerType(QtCore.Qt.PreciseTimer)
            self.replay_timer.setInterval(GRAPH_REFRESH_MS)
            self.replay_timer.timeout.connect(self.advance_replay)
            if args.view:
                report = json.loads(args.view.read_text())
                self.samples = report["samples"]
                self.output = Path(report["output_dir"])
                self.display_saved(report)
            else:
                self.worker = Worker()
                self.output = self.worker.job.output
                self.worker.event.connect(self.on_event)
                self.worker.finished.connect(self.worker_finished)
                self.worker.start()

        def open_path(self, path):
            if path and Path(path).exists():
                from PyQt5.QtGui import QDesktopServices
                QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))

        def stop(self):
            if self.worker:
                self.status.setText("측정을 중지하고 현재까지의 기록을 저장합니다…")
                self.stop_button.setEnabled(False)
                self.worker.job.stop()

        def on_event(self, event):
            kind = event["type"]
            if kind == "phase":
                self.phase = event["phase"]
                self.status.setText("FP32 FMA 준비 실행 중  ·  12회 실행 후 측정 시작")
            elif kind == "measurement_start":
                self.progress.setRange(0, int(args.seconds * 1000))
                self.progress.setValue(0)
                self.status.setText(f"FP32 FMA 측정 중  ·  남은 시간 {args.seconds:.1f}초")
            elif kind == "sample":
                self.samples.append(event)
                self.dirty = True
            elif kind == "saved":
                self.display_saved(event["report"])
            elif kind == "fatal":
                self.status.setText("측정 오류: " + event["message"])

        def display_saved(self, report):
            self.completed = True
            self.saved_report = report
            self.samples = report["samples"]
            best = max((row["tflops"] for row in self.samples), default=0)
            self.values[1].setText(f"{best:.3f}")
            if self.samples: self.values[0].setText(f"{self.samples[-1]['tflops']:.3f}")
            complete = report["status"] == "complete"
            verdict = "5.32 TFLOPS 이상 구간 확인" if report.get("best_reaches_5_32") else "5.32 TFLOPS 미도달"
            self.status.setText(f"측정 완료  ·  {verdict}" if complete else "측정 미완료  ·  " + report.get("error", "중지됨"))
            self.progress.setRange(0, 1); self.progress.setValue(1 if complete else 0)
            self.stop_button.setEnabled(False)
            self.report_button.setEnabled((self.output / "report.html").is_file())
            self.dirty = True
            image_path = self.output / "report.png"
            if image_path.is_file():
                self.report_image.load(image_path)
                self.timer.stop()
            can_replay = complete and any(row.get("phase") == "fma" for row in report["samples"])
            self.replay_button.setEnabled(can_replay)
            self.show_full_report()

        def start_replay(self):
            if not self.saved_report:
                return
            self.timer.stop()
            self.replay_timer.stop()
            self.replay_samples = [row for row in self.saved_report["samples"] if row.get("phase") == "fma"]
            if not self.replay_samples:
                self.show_full_report()
                return
            settings = self.saved_report.get("settings", {})
            duration = self.saved_report.get("measurement", {}).get("elapsed_s",
                settings.get("measurement_seconds", settings.get("seconds_per_method", 0)))
            self.replay = PlaybackTimeline([row["elapsed_s"] for row in self.replay_samples], duration)
            self.replay_visible_count = -1
            self.samples = []
            self.values[0].setText("—")
            self.values[1].setText("—")
            self.title.setText("GPU 성능 측정 결과 재생")
            self.setWindowTitle("GPU 성능 측정 결과 재생")
            self.stop_button.hide()
            self.play_button.show()
            self.restart_button.show()
            self.play_button.setText("일시정지")
            self.report_button.setEnabled(True)
            self.progress.setRange(0, max(1, int(math.ceil(self.replay.duration_s * 1000))))
            self.progress.setValue(0)
            self.live_line.set_data([], [])
            self.live_axes.set_xlim(0, max(1, self.replay.duration_s))
            self.live_background = None
            self.pages.setCurrentIndex(0)
            self.canvas.draw_idle()
            self.replay.play()
            self.advance_replay()
            if self.replay.running:
                self.replay_timer.start()

        def toggle_replay(self):
            if not self.replay:
                return
            if self.replay.running:
                self.replay.pause()
                self.replay_timer.stop()
                self.play_button.setText("재생")
            else:
                self.replay.play()
                self.replay_timer.start()
                self.play_button.setText("일시정지")
            self.advance_replay()

        def advance_replay(self):
            if not self.replay:
                return
            position, count, finished = self.replay.tick()
            if count != self.replay_visible_count:
                self.samples = self.replay_samples[:count]
                if self.samples:
                    self.values[0].setText(f"{self.samples[-1]['tflops']:.3f}")
                    self.values[1].setText(f"{max(row['tflops'] for row in self.samples):.3f}")
                self.replay_visible_count = count
                self.dirty = True
                self.refresh()
            self.progress.setValue(int(position * 1000))
            state = "결과 재생" if self.replay.running or finished else "일시정지"
            self.status.setText(f"{state}  {position:.1f} / {self.replay.duration_s:.1f}초")
            if finished:
                self.show_full_report()

        def show_full_report(self):
            self.replay_timer.stop()
            self.timer.stop()
            if self.replay:
                self.replay.pause()
            self.pages.setCurrentWidget(self.report_page)
            self.setWindowTitle("GPU 성능 측정 보고서")

        def cache_live_background(self, event):
            self.live_background = self.canvas.copy_from_bbox(self.live_axes.bbox)
            self.live_axes.draw_artist(self.live_line)
            self.live_drawn_count = len(self.live_line.get_xdata())

        def refresh(self):
            if self.dirty:
                if self.samples and not self.replay and not self.completed:
                    latest = self.samples[-1]
                    self.values[0].setText(f"{latest['tflops']:.3f}")
                    self.values[1].setText(f"{max(row['tflops'] for row in self.samples):.3f}")
                    self.progress.setValue(min(int(args.seconds * 1000), int(latest["elapsed_s"] * 1000)))
                    if not self.worker.job.cancel.is_set():
                        self.status.setText(f"FP32 FMA 측정 중  ·  남은 시간 {max(0, args.seconds - latest['elapsed_s']):.1f}초")
                self.live_line.set_data([row["elapsed_s"] for row in self.samples],
                                        [row["tflops"] for row in self.samples])
                if self.live_background is None:
                    self.canvas.draw_idle()
                else:
                    region = self.live_axes.bbox
                    if 0 < self.live_drawn_count < len(self.samples):
                        # Older points stay fixed. Copy only the new line tail
                        # to the window, retaining every point in the buffer.
                        first_x = self.samples[self.live_drawn_count - 1]["elapsed_s"]
                        last_x = self.samples[-1]["elapsed_s"]
                        left = math.floor(self.live_axes.transData.transform((first_x, 0))[0]) - 4
                        right = math.ceil(self.live_axes.transData.transform((last_x, 0))[0]) + 4
                        region = Bbox.from_extents(max(region.x0, left), region.y0,
                                                  min(region.x1, right), region.y1)
                    self.canvas.restore_region(self.live_background)
                    self.live_axes.draw_artist(self.live_line)
                    if region.width > 0:
                        self.canvas.blit(region)
                    self.live_drawn_count = len(self.samples)
                self.dirty = False

        def worker_finished(self):
            self.stop_button.setEnabled(False)
            if self.close_pending:
                self.close()

        def closeEvent(self, event):
            if self.worker and self.worker.isRunning():
                self.close_pending = True
                self.stop()
                event.ignore()
            else:
                self.timer.stop()
                self.replay_timer.stop()
                event.accept()

    app = QtWidgets.QApplication(sys.argv[:1])
    window = Window()
    window.show()
    return app.exec_()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="measure and save PNG/HTML/JSON without opening a window")
    parser.add_argument("--live", action="store_true", help="show the live chart during measurement (default)")
    parser.add_argument("--seconds", type=float, default=30, help="FMA measurement duration in seconds, excluding warm-up (default: 30)")
    parser.add_argument("--result-root", type=Path, default=Path(os.environ.get("JETSON_RESULT_ROOT", TRANS.parent / "results")) / "fp32_benchmark")
    parser.add_argument("--view", type=Path, help="open a saved result report without rerunning the benchmark")
    args = parser.parse_args()
    if not 0 < args.seconds <= 600:
        parser.error("seconds must be in (0, 600]")
    if args.view and (args.headless or not os.environ.get("DISPLAY")):
        parser.error("--view requires the GUI and DISPLAY; open report.html for a saved result")
    if args.live and (args.headless or args.view or not os.environ.get("DISPLAY")):
        parser.error("--live requires DISPLAY and cannot be combined with --headless or --view")
    if not args.view and (args.headless or not os.environ.get("DISPLAY")):
        args.headless = True
        import matplotlib
        matplotlib.use("Agg")
        def emit(event):
            if event["type"] in ("output", "phase", "validation", "saved"):
                if event["type"] == "saved":
                    print(json.dumps({"status": event["report"]["status"], "summary": event["report"]["summary"],
                                      "report": str(Path(event["report"]["output_dir"]) / "report.html")}, ensure_ascii=False), flush=True)
                else:
                    print(json.dumps(event, ensure_ascii=False), flush=True)
        report = Measurement(args, emit).run()
        return 0 if report["status"] == "complete" else 1
    return gui(args)


if __name__ == "__main__":
    raise SystemExit(main())
