#!/usr/bin/env python3
"""CenterPoint Test inference, evaluation, timing, telemetry, and GUI entry point."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

from apps.common.dataset import DatasetError, load_spec
from apps.common.low_power import evaluation_power_report
from apps.detection_eval.engine import (
    CenterPointEngine,
    compare_prediction_cache,
    sha256_file,
    summarize_ms,
)
from apps.detection_eval.telemetry import TegrastatsCapture, summarize_tegrastats


def command_output(command: list[str]) -> str:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        return (result.stdout + result.stderr).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable: {exc}"


def software_report() -> dict[str, Any]:
    import pcdet
    import spconv
    import torch

    power_mode = evaluation_power_report()
    return {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torchvision": __import__("torchvision").__version__,
        "spconv": spconv.__version__,
        "pcdet": pcdet.__version__,
        "cuda_device": torch.cuda.get_device_name(0),
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
        "l4t": Path("/etc/nv_tegra_release").read_text(encoding="utf-8").splitlines()[0],
        "nvpmodel": power_mode["query"],
        "power_mode": power_mode,
        "jetson_clocks": command_output(["jetson_clocks", "--show"]),
    }


def evaluate(args: argparse.Namespace) -> int:
    spec = load_spec(args.dataset)
    engine = CenterPointEngine(spec, precision=args.precision)
    print(f"[INFO] warm-up: {args.warmup} frames (excluded from all FPS statistics)", flush=True)
    engine.warm_up(
        args.warmup,
        callback=lambda done, total: print(
            f"[INFO] warm-up {done}/{total}", flush=True
        ) if done == total or done % 10 == 0 else None,
    )

    output_dir = args.output_dir or (
        Path(os.environ.get("JETSON_RESULT_ROOT", "/mnt/ssd/jetson_eval/results"))
        / "centerpoint" / args.dataset
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = output_dir / "tegrastats.log"
    capture = TegrastatsCapture(telemetry_path)
    if not args.no_telemetry:
        capture.start()
    try:
        report, predictions = engine.evaluate(
            max_frames=args.max_frames,
            progress=lambda done, total, frame: print(
                f"[INFO] {done}/{total} frame={frame.frame_id} "
                f"model={frame.model_ms:.2f}ms pipeline={frame.pipeline_ms:.2f}ms "
                f"e2e={frame.end_to_end_ms:.2f}ms",
                flush=True,
            ) if done == 1 or done % 25 == 0 or done == total else None,
        )
    finally:
        if not args.no_telemetry:
            capture.stop()

    report["created_at"] = datetime.now(timezone.utc).astimezone().isoformat()
    report["warmup_frames"] = args.warmup
    report["warmup_included_in_fps"] = False
    report["software"] = software_report()
    report["telemetry"] = summarize_tegrastats(telemetry_path)
    baseline_predictions = spec.baseline_path / "test" / "predictions.json"
    report["prediction_comparison"] = compare_prediction_cache(
        predictions, baseline_predictions
    )
    predictions_path = output_dir / "predictions.json"
    report_path = output_dir / "evaluation.json"
    predictions_path.write_text(
        json.dumps(predictions, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report["predictions_path"] = str(predictions_path)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(report["metric_text"])
    print(json.dumps({
        "status": report["status"],
        "dataset": args.dataset,
        "frames": report["test_frames"],
        "model_fps": report["timing"]["model"]["fps"],
        "pipeline_fps": report["timing"]["pipeline"]["fps"],
        "end_to_end_fps": report["timing"]["end_to_end"]["fps"],
        "mAP": report["primary_map"],
        "report": str(report_path),
    }, indent=2, sort_keys=True))
    return 0


def check(args: argparse.Namespace) -> int:
    spec = load_spec(args.dataset)
    engine = CenterPointEngine(spec, precision=args.precision)
    first = engine.infer(0)
    second = engine.infer(0)
    print(json.dumps({
        "status": "ok",
        "dataset": args.dataset,
        "test_frames": len(engine),
        "frame_id": second.frame_id,
        "gt_count": len(second.gt_boxes),
        "prediction_count": len(second.pred_boxes),
        "top_score": float(second.pred_scores.max()) if len(second.pred_scores) else 0.0,
        "first_model_ms_includes_tuning": first.model_ms,
        "second_model_ms": second.model_ms,
        "second_pipeline_ms": second.pipeline_ms,
        "second_end_to_end_ms": second.end_to_end_ms,
        "software": software_report(),
    }, indent=2, sort_keys=True))
    return 0


def ncu_profile(args: argparse.Namespace) -> int:
    """Run a warmed frame; mark only the timed model forward for Nsight Compute."""
    import torch

    spec = load_spec(args.dataset)
    engine = CenterPointEngine(spec, precision=args.precision)
    restore_plan = None
    plan_path = args.profile_plan or args.write_profile_plan
    if args.profile_plan:
        from apps.detection_eval.profile_plan import install_plan
        restore_plan = install_plan(engine, args.profile_plan)
    if not 0 <= args.profile_frame < len(engine):
        raise ValueError(
            f"--profile-frame must be between 0 and {len(engine) - 1}"
        )
    print(
        f"[INFO] Nsight warm-up: {args.warmup} frames; "
        f"profile frame index: {args.profile_frame}",
        flush=True,
    )
    engine.warm_up(args.warmup)
    if args.write_profile_plan:
        from apps.detection_eval.profile_plan import capture_plan, install_plan
        # Prime the exact target as well, outside all reported timing samples.
        engine.infer(args.profile_frame)
        capture_plan(engine, args.write_profile_plan)
        restore_plan = install_plan(engine, args.write_profile_plan)
        engine.infer(args.profile_frame)
    torch.cuda.synchronize()
    model_times = []
    for _ in range(args.profile_repeats):
        frame = engine.infer(args.profile_frame, profile_model=True)
        model_times.append(frame.model_ms)
    torch.cuda.synchronize()
    print(json.dumps({
        "status": "ok",
        "mode": "ncu_profile",
        "dataset": args.dataset,
        "frame_index": args.profile_frame,
        "frame_id": frame.frame_id,
        "points": int(len(frame.points)),
        "model_ms": frame.model_ms,
        "model_timing": summarize_ms(model_times),
        "model_samples_ms": model_times,
        "profile_repeats": args.profile_repeats,
        "profile_range": "centerpoint_model",
        "pipeline_ms": frame.pipeline_ms,
        "end_to_end_ms": frame.end_to_end_ms,
        "precision": args.precision,
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "profile_plan_sha256": sha256_file(plan_path) if plan_path else None,
        "spconv_algorithms_locked": plan_path is not None,
    }, indent=2, sort_keys=True), flush=True)
    if restore_plan is not None:
        restore_plan()
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", nargs="?", choices=("119", "125"),
        default=os.environ.get("DEFAULT_DETECTION_DATASET", "119"),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", action="store_true", help="run Test inference and evaluation")
    mode.add_argument("--check", action="store_true", help="load checkpoint and infer one frame twice")
    mode.add_argument(
        "--ncu-profile", action="store_true",
        help="run a warmed frame with the model forward marked as centerpoint_model",
    )
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--max-frames", type=int, help="partial smoke run; mAP is intentionally omitted")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-telemetry", action="store_true")
    parser.add_argument("--no-rviz", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--smoke-seconds", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--score-threshold", type=float, default=0.05)
    parser.add_argument("--profile-frame", type=int, default=100)
    parser.add_argument("--profile-repeats", type=int, default=1)
    plan_mode = parser.add_mutually_exclusive_group()
    plan_mode.add_argument("--profile-plan", type=Path)
    plan_mode.add_argument("--write-profile-plan", type=Path)
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup cannot be negative")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    if args.smoke_seconds is not None and args.smoke_seconds <= 0:
        parser.error("--smoke-seconds must be positive")
    if args.profile_frame < 0:
        parser.error("--profile-frame cannot be negative")
    if args.profile_repeats <= 0:
        parser.error("--profile-repeats must be positive")
    if (args.profile_plan or args.write_profile_plan) and not args.ncu_profile:
        parser.error("profiling plans require --ncu-profile")
    if not 0 <= args.score_threshold <= 1:
        parser.error("--score-threshold must be between 0 and 1")
    return args


def main() -> int:
    args = parse_args()
    try:
        if args.check:
            return check(args)
        if args.ncu_profile:
            return ncu_profile(args)
        if args.evaluate:
            return evaluate(args)
        from apps.detection_eval.viewer import run_viewer
        return run_viewer(args)
    except (DatasetError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
