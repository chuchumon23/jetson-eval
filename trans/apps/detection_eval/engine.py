"""CenterPoint inference and timing engine for Jetson evaluation."""

from __future__ import annotations

import copy
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from apps.common.dataset import DatasetSpec
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.datasets.custom.custom_3d_eval import evaluate_3d_map
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils


@dataclass
class InferenceFrame:
    index: int
    frame_id: str
    points: np.ndarray
    gt_boxes: np.ndarray
    gt_names: np.ndarray
    pred_boxes: np.ndarray
    pred_scores: np.ndarray
    pred_labels: np.ndarray
    model_ms: float
    pipeline_ms: float
    end_to_end_ms: float
    io_ms: float


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_ms(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return {key: 0.0 for key in ("mean_ms", "p50_ms", "p95_ms", "p99_ms", "fps")}
    return {
        "mean_ms": float(array.mean()),
        "p50_ms": float(np.percentile(array, 50)),
        "p95_ms": float(np.percentile(array, 95)),
        "p99_ms": float(np.percentile(array, 99)),
        "fps": float(1000.0 / array.mean()),
    }


def evaluate_detections(dataset, det_annos, class_names, iou_threshold: float):
    """Evaluate detections at the explicitly configured yaw-oriented 3D IoU."""
    return evaluate_3d_map(
        det_annos,
        dataset.custom_infos,
        class_names,
        iou_threshold=iou_threshold,
    )


class CenterPointEngine:
    def __init__(self, spec: DatasetSpec, precision: str = "fp32") -> None:
        if precision not in ("fp32", "fp16"):
            raise ValueError(f"unsupported precision: {precision}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        if not spec.model_path.is_file():
            raise FileNotFoundError(spec.model_path)
        self.spec = spec
        self.precision = precision
        self.config_path = spec.root / "config.yaml"
        cfg_from_yaml_file(str(self.config_path), cfg)
        cfg.DATA_CONFIG.DATA_PATH = str(spec.root)
        self.cfg = cfg
        self.logger = common_utils.create_logger(log_file=None, rank=0)
        self.dataset, _, _ = build_dataloader(
            dataset_cfg=cfg.DATA_CONFIG,
            class_names=cfg.CLASS_NAMES,
            batch_size=1,
            dist=False,
            root_path=spec.root,
            workers=0,
            logger=self.logger,
            training=False,
        )
        self.frame_ids = [str(value) for value in self.dataset.sample_id_list]
        if len(self.frame_ids) != spec.split_counts["test"]:
            raise RuntimeError(
                f"Test split count mismatch: {len(self.frame_ids)} != {spec.split_counts['test']}"
            )
        self.model = build_network(
            model_cfg=cfg.MODEL,
            num_class=len(cfg.CLASS_NAMES),
            dataset=self.dataset,
        )
        self.model.load_params_from_file(
            filename=str(spec.model_path), logger=self.logger, to_cpu=True
        )
        self.model.cuda().eval()

    def __len__(self) -> int:
        return len(self.dataset)

    def warm_up(self, count: int, callback=None) -> None:
        if count < 0:
            raise ValueError("warm-up count cannot be negative")
        for index in range(count):
            self.infer(index % len(self))
            if callback:
                callback(index + 1, count)

    def infer(self, index: int, *, profile_model: bool = False) -> InferenceFrame:
        if not 0 <= index < len(self):
            raise IndexError(index)
        end_to_end_start = time.perf_counter()
        info = copy.deepcopy(self.dataset.custom_infos[index])
        sample_idx = str(info["point_cloud"]["lidar_idx"])
        frame_id = self.frame_ids[index]
        if sample_idx != frame_id:
            raise RuntimeError(f"frame order mismatch: info={sample_idx}, split={frame_id}")

        io_start = time.perf_counter()
        points = self.dataset.get_lidar(sample_idx)
        io_ms = (time.perf_counter() - io_start) * 1000.0
        annos = info.get("annos", {})
        gt_names = np.asarray(annos.get("name", []))
        gt_boxes = np.asarray(
            annos.get("gt_boxes_lidar", np.empty((0, 7))), dtype=np.float32
        ).reshape(-1, 7)

        pipeline_start = time.perf_counter()
        input_dict: dict[str, Any] = {"frame_id": frame_id, "points": points}
        if annos:
            input_dict.update({"gt_names": gt_names, "gt_boxes": gt_boxes})
        sample = self.dataset.prepare_data(data_dict=input_dict)
        batch = self.dataset.collate_batch([sample])
        load_data_to_gpu(batch)

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        profile_range = (
            torch.cuda.nvtx.range("centerpoint_model") if profile_model else nullcontext()
        )
        start_event.record()
        with profile_range, torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=torch.float16, enabled=self.precision == "fp16"
        ):
            pred_dicts, _ = self.model(batch)
        end_event.record()
        end_event.synchronize()
        model_ms = float(start_event.elapsed_time(end_event))

        prediction = pred_dicts[0]
        pred_boxes = prediction["pred_boxes"].detach().cpu().numpy().astype(np.float32, copy=False)
        pred_scores = prediction["pred_scores"].detach().cpu().numpy().astype(np.float32, copy=False)
        pred_labels = prediction["pred_labels"].detach().cpu().numpy().astype(np.int32, copy=False)
        pipeline_ms = (time.perf_counter() - pipeline_start) * 1000.0
        end_to_end_ms = (time.perf_counter() - end_to_end_start) * 1000.0
        return InferenceFrame(
            index=index,
            frame_id=frame_id,
            points=np.asarray(points, dtype=np.float32),
            gt_boxes=gt_boxes,
            gt_names=gt_names,
            pred_boxes=pred_boxes,
            pred_scores=pred_scores,
            pred_labels=pred_labels,
            model_ms=model_ms,
            pipeline_ms=pipeline_ms,
            end_to_end_ms=end_to_end_ms,
            io_ms=io_ms,
        )

    def evaluate(self, max_frames: int | None = None, progress=None) -> tuple[dict, dict]:
        count = len(self) if max_frames is None else min(max_frames, len(self))
        if count <= 0:
            raise ValueError("frame count must be positive")
        model_times: list[float] = []
        pipeline_times: list[float] = []
        end_to_end_times: list[float] = []
        io_times: list[float] = []
        prediction_frames: list[dict[str, Any]] = []
        det_annos: list[dict[str, Any]] = []
        object_counts = {name: 0 for name in self.spec.classes}
        class_names = np.asarray(self.spec.classes)
        torch.cuda.reset_peak_memory_stats()
        wall_start = time.perf_counter()

        for index in range(count):
            frame = self.infer(index)
            model_times.append(frame.model_ms)
            pipeline_times.append(frame.pipeline_ms)
            end_to_end_times.append(frame.end_to_end_ms)
            io_times.append(frame.io_ms)
            for name in frame.gt_names:
                object_counts[str(name)] = object_counts.get(str(name), 0) + 1
            names = class_names[frame.pred_labels - 1] if len(frame.pred_labels) else np.asarray([])
            det_annos.append(
                {
                    "frame_id": frame.frame_id,
                    "name": names,
                    "score": frame.pred_scores,
                    "boxes_lidar": frame.pred_boxes,
                    "pred_labels": frame.pred_labels,
                }
            )
            prediction_frames.append(
                {
                    "frame_id": frame.frame_id,
                    "boxes": frame.pred_boxes.tolist(),
                    "scores": frame.pred_scores.tolist(),
                    "labels": frame.pred_labels.tolist(),
                    "model_ms": frame.model_ms,
                    "pipeline_ms": frame.pipeline_ms,
                    "end_to_end_ms": frame.end_to_end_ms,
                    "io_ms": frame.io_ms,
                }
            )
            if progress:
                progress(index + 1, count, frame)

        wall_seconds = time.perf_counter() - wall_start
        complete = count == len(self)
        metric_text = "partial run: final mAP not calculated"
        metrics: dict[str, Any] = {}
        if complete:
            metric_text, metrics = evaluate_detections(
                self.dataset,
                det_annos,
                list(self.spec.classes),
                self.spec.evaluation_iou,
            )
        primary_key = f"mAP_3d_R40_iou_{self.spec.evaluation_iou:.2f}"
        primary_map = metrics.get(primary_key)
        report = {
            "schema_version": 1,
            "status": "complete" if complete else "partial",
            "dataset": self.spec.dataset_id,
            "condition": self.spec.condition,
            "test_frames": count,
            "expected_test_frames": len(self),
            "classes": list(self.spec.classes),
            "gt_object_counts": object_counts,
            "backend": "PyTorch + spconv",
            "precision": self.precision,
            "batch_size": 1,
            "model_timing_scope": "CUDA-event model forward including model-integrated decode/NMS",
            "pipeline_timing_scope": "preprocess + H2D + model/decode/NMS + prediction D2H; file read excluded",
            "end_to_end_timing_scope": "point file read + preprocess + inference/postprocess; GUI render excluded",
            "timing": {
                "model": summarize_ms(model_times),
                "pipeline": summarize_ms(pipeline_times),
                "end_to_end": summarize_ms(end_to_end_times),
                "file_io": summarize_ms(io_times),
                "wall_fps": count / wall_seconds,
                "wall_seconds": wall_seconds,
            },
            "gpu_peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
            "metrics": metrics,
            "metric_text": metric_text,
            "evaluation_iou": self.spec.evaluation_iou,
            "primary_metric": f"3-class 3D AP_R40 mAP@IoU={self.spec.evaluation_iou:.2f}",
            "primary_map": primary_map,
            "accuracy_target_percent": self.spec.accuracy_target_percent,
            "accuracy_target_met": (
                primary_map >= self.spec.accuracy_target_percent
                if primary_map is not None else None
            ),
            "baseline_map_iou_0.50": self.spec.baseline_map,
            "baseline_map": None,
            "map_difference": None,
            "checkpoint_sha256": sha256_file(self.spec.model_path),
            "config_sha256": sha256_file(self.config_path),
            "checkpoint": str(self.spec.model_path),
            "config": str(self.config_path),
            "dataset_limit_warning": (
                "Chronological holdout from one recording; this is later-time within-sequence "
                "generalization, not an independent scene/object test."
            ),
        }
        predictions = {
            "schema_version": 1,
            "dataset": self.spec.dataset_id,
            "classes": list(self.spec.classes),
            "checkpoint_sha256": report["checkpoint_sha256"],
            "frames": prediction_frames,
        }
        return report, predictions


def compare_prediction_cache(live: dict, baseline_path: Path) -> dict[str, Any]:
    from scipy.optimize import linear_sum_assignment

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_by_id = {str(frame["frame_id"]): frame for frame in baseline["frames"]}
    max_box_error = 0.0
    max_score_error = 0.0
    count_mismatch_frames = 0
    unmatched_predictions = 0
    high_confidence_threshold = 0.05
    high_confidence_count_mismatch_frames = 0
    checked = 0
    for frame in live["frames"]:
        reference = baseline_by_id.get(str(frame["frame_id"]))
        if reference is None:
            count_mismatches += 1
            continue
        boxes = np.asarray(frame["boxes"], dtype=np.float32).reshape(-1, 7)
        scores = np.asarray(frame["scores"], dtype=np.float32)
        labels = np.asarray(frame["labels"], dtype=np.int32)
        ref_boxes = np.asarray(reference["boxes"], dtype=np.float32).reshape(-1, 7)
        ref_scores = np.asarray(reference["scores"], dtype=np.float32)
        ref_labels = np.asarray(reference["labels"], dtype=np.int32)
        if len(scores) != len(ref_scores):
            count_mismatch_frames += 1
        high_live = scores >= high_confidence_threshold
        high_ref = ref_scores >= high_confidence_threshold
        if int(np.count_nonzero(high_live)) != int(np.count_nonzero(high_ref)):
            high_confidence_count_mismatch_frames += 1
        boxes, scores, labels = boxes[high_live], scores[high_live], labels[high_live]
        ref_boxes, ref_scores, ref_labels = (
            ref_boxes[high_ref], ref_scores[high_ref], ref_labels[high_ref]
        )
        for class_index in range(1, len(live["classes"]) + 1):
            live_indices = np.flatnonzero(labels == class_index)
            ref_indices = np.flatnonzero(ref_labels == class_index)
            unmatched_predictions += abs(len(live_indices) - len(ref_indices))
            if not len(live_indices) or not len(ref_indices):
                continue
            # Low-score detections can swap rank across devices. Match each class by
            # box geometry so ordering noise is not misreported as a large box error.
            cost = np.max(
                np.abs(boxes[live_indices, None, :] - ref_boxes[None, ref_indices, :]),
                axis=2,
            )
            live_match, ref_match = linear_sum_assignment(cost)
            matched_live = live_indices[live_match]
            matched_ref = ref_indices[ref_match]
            max_box_error = max(
                max_box_error,
                float(np.max(np.abs(boxes[matched_live] - ref_boxes[matched_ref]))),
            )
            max_score_error = max(
                max_score_error,
                float(np.max(np.abs(scores[matched_live] - ref_scores[matched_ref]))),
            )
        checked += 1
    return {
        "frames_checked": checked,
        "count_mismatch_frames": count_mismatch_frames,
        "high_confidence_threshold": high_confidence_threshold,
        "high_confidence_count_mismatch_frames": high_confidence_count_mismatch_frames,
        "unmatched_high_confidence_predictions": unmatched_predictions,
        "matching": "score>=0.05 then class-wise minimum max-absolute box error",
        "max_box_abs_error": max_box_error,
        "max_score_abs_error": max_score_error,
        "baseline_path": str(baseline_path),
    }
