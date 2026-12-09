#!/usr/bin/env python3
"""Interactive Open3D viewer for the stationary-pedestrian CenterPoint test set."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


TOOLS_DIR = Path(__file__).resolve().parent
OPENPCDET_ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(OPENPCDET_ROOT))

from pcdet.config import cfg, cfg_from_yaml_file  # noqa: E402
from pcdet.datasets import build_dataloader  # noqa: E402
from pcdet.datasets.custom.custom_3d_eval import iou_3d  # noqa: E402
from pcdet.models import build_network, load_data_to_gpu  # noqa: E402
from pcdet.utils import common_utils  # noqa: E402


DEFAULT_CFG = TOOLS_DIR / "cfgs/custom_models/centerpoint_aeva_stationary_pedestrian_v1.yaml"
DEFAULT_EXPERIMENT = (
    OPENPCDET_ROOT
    / "output/custom_models/centerpoint_aeva_stationary_pedestrian_v1"
    / "stationary_pedestrian_30ep_seed666"
)
DEFAULT_CKPT = DEFAULT_EXPERIMENT / "ckpt/checkpoint_epoch_30.pth"
DEFAULT_RESULT_PKL = (
    DEFAULT_EXPERIMENT
    / "eval/epoch_30/test/test_iou_0p5_custom/result.pkl"
)
IOU_THRESHOLD = 0.5


@dataclass
class FrameResult:
    index: int
    frame_id: str
    points: np.ndarray
    gt_boxes: np.ndarray
    pred_boxes: np.ndarray
    pred_scores: np.ndarray
    pred_labels: np.ndarray
    best_iou: float
    best_matched_score: float
    inference_ms: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CenterPoint on the AEVA stationary-pedestrian test set and visualize it."
    )
    parser.add_argument("--cfg-file", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--fps", type=float, default=5.0, help="Automatic playback rate.")
    parser.add_argument("--start-index", type=int, default=0, help="Zero-based test-set index.")
    parser.add_argument(
        "--score-thresh",
        type=float,
        default=None,
        help="Override the model post-processing score threshold.",
    )
    parser.add_argument("--loop", action="store_true", help="Loop after the final test frame.")
    parser.add_argument("--headless", action="store_true", help="Run inference without opening Open3D.")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Limit frames in headless mode; defaults to the remainder of the test set.",
    )
    parser.add_argument(
        "--verify-result-pkl",
        type=Path,
        default=None,
        help="Compare headless predictions with an OpenPCDet result.pkl (tolerance 1e-4).",
    )
    return parser.parse_args()


def resolve_cli_path(path: Path, invocation_dir: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (invocation_dir / path).resolve()


class CenterPointTestRunner:
    def __init__(self, cfg_path: Path, checkpoint_path: Path, score_threshold: float | None):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for this CenterPoint checkpoint")
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config not found: {cfg_path}")
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        os.chdir(TOOLS_DIR)
        cfg_from_yaml_file(str(cfg_path), cfg)
        if score_threshold is not None:
            if not 0.0 <= score_threshold <= 1.0:
                raise ValueError("--score-thresh must be between 0 and 1")
            cfg.MODEL.DENSE_HEAD.POST_PROCESSING.SCORE_THRESH = score_threshold

        self.logger = common_utils.create_logger()
        self.dataset, _, _ = build_dataloader(
            dataset_cfg=cfg.DATA_CONFIG,
            class_names=cfg.CLASS_NAMES,
            batch_size=1,
            dist=False,
            workers=0,
            logger=self.logger,
            training=False,
        )
        self.model = build_network(
            model_cfg=cfg.MODEL,
            num_class=len(cfg.CLASS_NAMES),
            dataset=self.dataset,
        )
        self.model.load_params_from_file(
            filename=str(checkpoint_path), logger=self.logger, to_cpu=True
        )
        self.model.cuda()
        self.model.eval()

    def __len__(self) -> int:
        return len(self.dataset)

    def infer(self, index: int) -> FrameResult:
        if index < 0 or index >= len(self):
            raise IndexError(f"Test index {index} is outside [0, {len(self) - 1}]")

        sample = self.dataset[index]
        display_points = np.asarray(sample["points"], dtype=np.float32).copy()
        gt_boxes = np.asarray(sample.get("gt_boxes", np.empty((0, 8))), dtype=np.float32)
        gt_boxes = gt_boxes[:, :7].copy()
        frame_id = str(sample["frame_id"])

        batch_dict = self.dataset.collate_batch([sample])
        load_data_to_gpu(batch_dict)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            pred_dicts, _ = self.model(batch_dict)
        torch.cuda.synchronize()
        inference_ms = (time.perf_counter() - start) * 1000.0

        prediction = pred_dicts[0]
        pred_boxes = prediction["pred_boxes"].detach().cpu().numpy().astype(np.float32, copy=False)
        pred_scores = prediction["pred_scores"].detach().cpu().numpy().astype(np.float32, copy=False)
        pred_labels = prediction["pred_labels"].detach().cpu().numpy().astype(np.int32, copy=False)

        best_iou = 0.0
        best_matched_score = 0.0
        for pred_index, pred_box in enumerate(pred_boxes):
            for gt_box in gt_boxes:
                overlap = iou_3d(pred_box, gt_box)
                if overlap > best_iou:
                    best_iou = overlap
                    best_matched_score = float(pred_scores[pred_index])

        return FrameResult(
            index=index,
            frame_id=frame_id,
            points=display_points,
            gt_boxes=gt_boxes,
            pred_boxes=pred_boxes,
            pred_scores=pred_scores,
            pred_labels=pred_labels,
            best_iou=best_iou,
            best_matched_score=best_matched_score,
            inference_ms=inference_ms,
        )


def _sorted_prediction(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray):
    order = np.argsort(-scores)
    return boxes[order], scores[order], labels[order]


def load_reference_predictions(path: Path) -> dict[str, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Reference result not found: {path}")
    with path.open("rb") as stream:
        annotations = pickle.load(stream)
    return {str(annotation["frame_id"]): annotation for annotation in annotations}


def verify_frame(frame: FrameResult, reference: dict, tolerance: float = 1e-4) -> tuple[float, float]:
    if frame.frame_id not in reference:
        raise AssertionError(f"Frame {frame.frame_id} is missing from reference result")
    annotation = reference[frame.frame_id]
    ref_boxes = np.asarray(annotation["boxes_lidar"], dtype=np.float32).reshape(-1, 7)
    ref_scores = np.asarray(annotation["score"], dtype=np.float32).reshape(-1)
    ref_labels = np.asarray(annotation["pred_labels"], dtype=np.int32).reshape(-1)

    live_boxes, live_scores, live_labels = _sorted_prediction(
        frame.pred_boxes, frame.pred_scores, frame.pred_labels
    )
    ref_boxes, ref_scores, ref_labels = _sorted_prediction(ref_boxes, ref_scores, ref_labels)
    if live_boxes.shape != ref_boxes.shape:
        raise AssertionError(
            f"{frame.frame_id}: prediction count differs: {len(live_boxes)} != {len(ref_boxes)}"
        )
    if not np.array_equal(live_labels, ref_labels):
        raise AssertionError(f"{frame.frame_id}: predicted labels differ")

    box_error = float(np.max(np.abs(live_boxes - ref_boxes))) if live_boxes.size else 0.0
    score_error = float(np.max(np.abs(live_scores - ref_scores))) if live_scores.size else 0.0
    if box_error > tolerance or score_error > tolerance:
        raise AssertionError(
            f"{frame.frame_id}: live/reference mismatch "
            f"(box={box_error:.8f}, score={score_error:.8f}, tolerance={tolerance})"
        )
    return box_error, score_error


def run_headless(
    runner: CenterPointTestRunner,
    start_index: int,
    max_frames: int | None,
    reference_path: Path | None,
) -> None:
    remaining = len(runner) - start_index
    frame_count = remaining if max_frames is None else min(max_frames, remaining)
    if frame_count <= 0:
        raise ValueError("--max-frames must be positive")
    reference = load_reference_predictions(reference_path) if reference_path else None
    max_box_error = 0.0
    max_score_error = 0.0

    for index in range(start_index, start_index + frame_count):
        frame = runner.infer(index)
        if reference is not None:
            box_error, score_error = verify_frame(frame, reference)
            max_box_error = max(max_box_error, box_error)
            max_score_error = max(max_score_error, score_error)
        print(
            json.dumps(
                {
                    "index": frame.index,
                    "frame_id": frame.frame_id,
                    "predictions": int(len(frame.pred_boxes)),
                    "top_score": float(frame.pred_scores.max()) if len(frame.pred_scores) else 0.0,
                    "best_3d_iou": frame.best_iou,
                    "inference_ms": frame.inference_ms,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    print(
        json.dumps(
            {
                "status": "verified" if reference is not None else "completed",
                "frames": frame_count,
                "first_index": start_index,
                "last_index": start_index + frame_count - 1,
                "max_box_abs_error": max_box_error,
                "max_score_abs_error": max_score_error,
            },
            sort_keys=True,
        )
    )


def make_box_lineset(o3d, boxes: np.ndarray, color: tuple[float, float, float]):
    all_points = []
    all_lines = []
    all_colors = []
    point_offset = 0
    for box in boxes:
        center = np.asarray(box[:3], dtype=np.float64)
        extent = np.asarray(box[3:6], dtype=np.float64)
        rotation = o3d.geometry.get_rotation_matrix_from_axis_angle(
            np.asarray([0.0, 0.0, float(box[6])], dtype=np.float64)
        )
        oriented_box = o3d.geometry.OrientedBoundingBox(center, rotation, extent)
        line_set = o3d.geometry.LineSet.create_from_oriented_bounding_box(oriented_box)
        points = np.asarray(line_set.points)
        lines = np.asarray(line_set.lines)
        all_points.append(points)
        all_lines.append(lines + point_offset)
        all_colors.append(np.tile(np.asarray(color), (len(lines), 1)))
        point_offset += len(points)

    combined = o3d.geometry.LineSet()
    if all_points:
        combined.points = o3d.utility.Vector3dVector(np.concatenate(all_points, axis=0))
        combined.lines = o3d.utility.Vector2iVector(np.concatenate(all_lines, axis=0))
        combined.colors = o3d.utility.Vector3dVector(np.concatenate(all_colors, axis=0))
    return combined


class Open3DTestViewer:
    def __init__(self, runner: CenterPointTestRunner, start_index: int, fps: float, loop: bool):
        try:
            import open3d as o3d
            import open3d.visualization.gui as gui
            import open3d.visualization.rendering as rendering
        except ImportError as error:
            raise RuntimeError(
                "Open3D is not installed. Rebuild docker/ai_train.yml before running the GUI."
            ) from error

        self.o3d = o3d
        self.gui = gui
        self.rendering = rendering
        self.runner = runner
        self.index = start_index
        self.fps = fps
        self.loop = loop
        self.playing = True
        self.frame: FrameResult | None = None
        self._geometry_names: set[str] = set()
        self._next_frame_at = time.monotonic() + 1.0 / fps

        app = gui.Application.instance
        app.initialize()
        self.window = app.create_window("CenterPoint - AEVA stationary pedestrian test", 1600, 900)
        self.scene = gui.SceneWidget()
        self.scene.scene = rendering.Open3DScene(self.window.renderer)
        self.scene.scene.set_background(np.asarray([0.0, 0.0, 0.0, 1.0]))
        self.window.add_child(self.scene)

        font_size = self.window.theme.font_size
        margin = gui.Margins(font_size, font_size, font_size, font_size)
        self.panel = gui.Vert(0.55 * font_size, margin)
        self.title_label = gui.Label("CenterPoint live inference")
        self.frame_label = gui.Label("")
        self.detection_label = gui.Label("")
        self.score_label = gui.Label("")
        self.iou_label = gui.Label("")
        self.latency_label = gui.Label("")
        self.state_label = gui.Label("")
        for widget in (
            self.title_label,
            self.frame_label,
            self.detection_label,
            self.score_label,
            self.iou_label,
            self.latency_label,
            self.state_label,
        ):
            self.panel.add_child(widget)

        self.panel.add_child(gui.Label("Prediction: green"))
        self.panel.add_child(gui.Label("Ground truth: blue"))

        controls = gui.Horiz(0.35 * font_size)
        self.previous_button = gui.Button("Previous")
        self.play_button = gui.Button("Pause")
        self.next_button = gui.Button("Next")
        controls.add_child(self.previous_button)
        controls.add_child(self.play_button)
        controls.add_child(self.next_button)
        self.panel.add_child(controls)

        self.reset_button = gui.Button("Reset camera")
        self.loop_checkbox = gui.Checkbox("Loop playback")
        self.loop_checkbox.checked = loop
        self.panel.add_child(self.reset_button)
        self.panel.add_child(self.loop_checkbox)
        self.panel.add_child(gui.Label("Space: play/pause"))
        self.panel.add_child(gui.Label("Left/A, Right/D: step"))
        self.panel.add_child(gui.Label("R: reset camera, Q/Esc: quit"))
        self.window.add_child(self.panel)

        self.previous_button.set_on_clicked(lambda: self._step(-1))
        self.play_button.set_on_clicked(self._toggle_playing)
        self.next_button.set_on_clicked(lambda: self._step(1))
        self.reset_button.set_on_clicked(self._reset_camera)
        self.loop_checkbox.set_on_checked(self._set_loop)
        self.window.set_on_layout(self._on_layout)
        self.window.set_on_tick_event(self._on_tick)
        self.scene.set_on_key(self._on_key)

        self._add_origin()
        self._show_index(start_index, reset_camera=True)

    def _add_origin(self) -> None:
        origin = self.o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)
        material = self.rendering.MaterialRecord()
        material.shader = "defaultLit"
        self.scene.scene.add_geometry("origin", origin, material)

    def _on_layout(self, layout_context) -> None:
        rect = self.window.content_rect
        panel_width = int(23 * layout_context.theme.font_size)
        self.scene.frame = self.gui.Rect(rect.x, rect.y, rect.width - panel_width, rect.height)
        self.panel.frame = self.gui.Rect(
            rect.get_right() - panel_width, rect.y, panel_width, rect.height
        )

    def _remove_frame_geometry(self) -> None:
        for name in self._geometry_names:
            self.scene.scene.remove_geometry(name)
        self._geometry_names.clear()

    def _show_index(self, index: int, reset_camera: bool = False) -> None:
        self.frame = self.runner.infer(index)
        self.index = index
        self._remove_frame_geometry()

        points = self.frame.points
        point_cloud = self.o3d.geometry.PointCloud()
        point_cloud.points = self.o3d.utility.Vector3dVector(points[:, :3].astype(np.float64))
        if points.shape[1] > 3:
            intensity = np.sqrt(np.clip(points[:, 3], 0.0, 1.0))
            shade = 0.2 + 0.8 * intensity
            colors = np.repeat(shade[:, np.newaxis], 3, axis=1)
        else:
            colors = np.full((len(points), 3), 0.85, dtype=np.float64)
        point_cloud.colors = self.o3d.utility.Vector3dVector(colors.astype(np.float64))
        point_material = self.rendering.MaterialRecord()
        point_material.shader = "defaultUnlit"
        point_material.point_size = 2.0
        self.scene.scene.add_geometry("points", point_cloud, point_material)
        self._geometry_names.add("points")

        line_material = self.rendering.MaterialRecord()
        line_material.shader = "unlitLine"
        line_material.line_width = 3.0
        if len(self.frame.gt_boxes):
            gt_lines = make_box_lineset(self.o3d, self.frame.gt_boxes, (0.0, 0.35, 1.0))
            self.scene.scene.add_geometry("gt_boxes", gt_lines, line_material)
            self._geometry_names.add("gt_boxes")
        if len(self.frame.pred_boxes):
            pred_lines = make_box_lineset(self.o3d, self.frame.pred_boxes, (0.0, 1.0, 0.0))
            self.scene.scene.add_geometry("pred_boxes", pred_lines, line_material)
            self._geometry_names.add("pred_boxes")

        self._update_status()
        if reset_camera:
            self._reset_camera()
        self._next_frame_at = time.monotonic() + 1.0 / self.fps

    def _update_status(self) -> None:
        assert self.frame is not None
        top_score = float(self.frame.pred_scores.max()) if len(self.frame.pred_scores) else 0.0
        match_state = "PASS" if self.frame.best_iou >= IOU_THRESHOLD else "FAIL"
        self.frame_label.text = (
            f"Frame: {self.index + 1}/{len(self.runner)}\nID: {self.frame.frame_id}"
        )
        self.detection_label.text = f"Detections: {len(self.frame.pred_boxes)}"
        self.score_label.text = f"Top confidence: {top_score:.6f}"
        self.iou_label.text = (
            f"Best 3D IoU: {self.frame.best_iou:.6f}\n"
            f"IoU >= {IOU_THRESHOLD:.2f}: {match_state}"
        )
        self.latency_label.text = f"Inference: {self.frame.inference_ms:.2f} ms"
        self.state_label.text = "State: playing" if self.playing else "State: paused"
        self.play_button.text = "Pause" if self.playing else "Play"

    def _reset_camera(self) -> None:
        if self.frame is None:
            return
        if len(self.frame.gt_boxes):
            center = self.frame.gt_boxes[0, :3].astype(np.float64)
        else:
            center = np.mean(self.frame.points[:, :3], axis=0).astype(np.float64)
        minimum = center - np.asarray([8.0, 8.0, 3.0])
        maximum = center + np.asarray([8.0, 8.0, 3.0])
        bounds = self.o3d.geometry.AxisAlignedBoundingBox(minimum, maximum)
        self.scene.setup_camera(60.0, bounds, center)
        eye = center + np.asarray([-10.0, -10.0, 8.0])
        self.scene.look_at(center, eye, np.asarray([0.0, 0.0, 1.0]))

    def _set_playing(self, playing: bool) -> None:
        self.playing = playing
        self._next_frame_at = time.monotonic() + 1.0 / self.fps
        self._update_status()

    def _toggle_playing(self) -> None:
        if not self.playing and self.index == len(self.runner) - 1 and not self.loop:
            self._show_index(0)
        self._set_playing(not self.playing)

    def _set_loop(self, enabled: bool) -> None:
        self.loop = enabled

    def _step(self, delta: int) -> bool:
        next_index = self.index + delta
        if next_index >= len(self.runner):
            if self.loop:
                next_index = 0
            else:
                self._set_playing(False)
                return False
        elif next_index < 0:
            next_index = len(self.runner) - 1 if self.loop else 0
        self._show_index(next_index)
        return True

    def _on_tick(self) -> bool:
        if self.playing and time.monotonic() >= self._next_frame_at:
            return self._step(1)
        return False

    def _on_key(self, event):
        key_down = getattr(self.gui.KeyEvent, "DOWN", None)
        if key_down is None and hasattr(self.gui.KeyEvent, "Type"):
            key_down = self.gui.KeyEvent.Type.DOWN
        if event.type != key_down:
            return self.gui.Widget.EventCallbackResult.IGNORED

        key = event.key
        handled = True
        if key == self.gui.KeyName.SPACE:
            self._toggle_playing()
        elif key in (self.gui.KeyName.LEFT, self.gui.KeyName.A):
            self._set_playing(False)
            self._step(-1)
        elif key in (self.gui.KeyName.RIGHT, self.gui.KeyName.D):
            self._set_playing(False)
            self._step(1)
        elif key == self.gui.KeyName.R:
            self._reset_camera()
        elif key in (self.gui.KeyName.Q, self.gui.KeyName.ESCAPE):
            self.gui.Application.instance.quit()
        else:
            handled = False
        result = self.gui.Widget.EventCallbackResult
        return result.HANDLED if handled else result.IGNORED

    def run(self) -> None:
        self.gui.Application.instance.run()


def main() -> None:
    args = parse_args()
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    invocation_dir = Path.cwd()
    cfg_path = resolve_cli_path(args.cfg_file, invocation_dir)
    checkpoint_path = resolve_cli_path(args.ckpt, invocation_dir)
    reference_path = (
        resolve_cli_path(args.verify_result_pkl, invocation_dir)
        if args.verify_result_pkl is not None
        else None
    )

    runner = CenterPointTestRunner(cfg_path, checkpoint_path, args.score_thresh)
    if args.start_index < 0 or args.start_index >= len(runner):
        raise ValueError(f"--start-index must be between 0 and {len(runner) - 1}")

    first_id = str(runner.dataset.sample_id_list[0])
    last_id = str(runner.dataset.sample_id_list[-1])
    if len(runner) != 539 or first_id != "sp_001257" or last_id != "sp_001795":
        raise RuntimeError(
            "Unexpected test split: "
            f"count={len(runner)}, first={first_id}, last={last_id}"
        )

    if args.headless:
        run_headless(runner, args.start_index, args.max_frames, reference_path)
        return
    if args.max_frames is not None or reference_path is not None:
        raise ValueError("--max-frames and --verify-result-pkl require --headless")

    viewer = Open3DTestViewer(runner, args.start_index, args.fps, args.loop)
    viewer.run()


if __name__ == "__main__":
    main()
