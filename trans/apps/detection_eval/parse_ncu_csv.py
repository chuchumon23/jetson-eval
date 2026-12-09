#!/usr/bin/env python3
"""Aggregate Nsight Compute raw CSV into per-frame achieved FLOP/s."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
from typing import Any


SCALAR_COMPONENTS = {
    "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum": ("fp32", 1.0),
    "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum": ("fp32", 1.0),
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum": ("fp32", 2.0),
    "smsp__sass_thread_inst_executed_op_hadd_pred_on.sum": ("fp16", 1.0),
    "smsp__sass_thread_inst_executed_op_hmul_pred_on.sum": ("fp16", 1.0),
    "smsp__sass_thread_inst_executed_op_hfma_pred_on.sum": ("fp16", 2.0),
    "smsp__sass_thread_inst_executed_op_dadd_pred_on.sum": ("fp64", 1.0),
    "smsp__sass_thread_inst_executed_op_dmul_pred_on.sum": ("fp64", 1.0),
    "smsp__sass_thread_inst_executed_op_dfma_pred_on.sum": ("fp64", 2.0),
}
SCALAR_ALIASES = {"flop_count_sp": "fp32", "flop_count_hp": "fp16", "flop_count_dp": "fp64"}
TENSOR_METRIC = "sm__ops_path_tensor_src_fp16_bf16_tf32_dst_fp32.sum"
TENSOR_COMPONENTS = {
    "fp16": "sm__ops_path_tensor_src_fp16_dst_fp32.sum",
    "bf16": "sm__ops_path_tensor_src_bf16_dst_fp32.sum",
    "tf32": "sm__ops_path_tensor_src_tf32_dst_fp32.sum",
}
TIME_METRIC = "gpu__time_duration.sum"


def number(value: str) -> float | None:
    text = value.strip().replace(",", "")
    if not text or text.lower() in {"n/a", "nan", "inf", "-inf"}:
        return None
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", text)
    return float(match.group(0)) if match else None


def seconds(value: float, unit: str) -> float:
    scale = {
        "second": 1.0, "seconds": 1.0, "s": 1.0,
        "millisecond": 1e-3, "milliseconds": 1e-3, "ms": 1e-3,
        "microsecond": 1e-6, "microseconds": 1e-6, "us": 1e-6,
        "nanosecond": 1e-9, "nanoseconds": 1e-9, "ns": 1e-9,
    }
    key = unit.strip().lower().replace("µ", "u")
    if key not in scale:
        raise ValueError(f"unsupported duration unit: {unit!r}")
    return value * scale[key]


def parse(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if "==ERROR==" in raw:
        raise ValueError(f"Nsight Compute reported an error; counts are incomplete: {path}")
    lines = [line for line in raw.splitlines()
             if line.startswith('"')]
    if not lines:
        raise ValueError(f"no CSV records found: {path}")
    reader = csv.DictReader(lines)
    scalar_flops = {"fp16": 0.0, "fp32": 0.0, "fp64": 0.0}
    scalar_alias_flops = {"fp16": 0.0, "fp32": 0.0, "fp64": 0.0}
    kernel_seconds = 0.0
    kernel_ids: set[tuple[str, str, str]] = set()
    metric_rows = 0
    per_kernel_metrics: dict[tuple[str, str, str], dict[str, float | None]] = {}
    optional_tensor_metrics = {TENSOR_METRIC, *TENSOR_COMPONENTS.values()}
    for row in reader:
        metric = (row.get("Metric Name") or "").strip()
        value = number(row.get("Metric Value") or "")
        if not metric:
            continue
        if value is None and metric not in optional_tensor_metrics:
            raise ValueError(f"missing or invalid value for {metric}: {path}")
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"invalid value for {metric}: {path}")
        metric_rows += 1
        kernel_id = (
            row.get("Process ID", ""), row.get("Context", ""),
            row.get("ID", row.get("Kernel Name", "")),
        )
        kernel_ids.add(kernel_id)
        seen = per_kernel_metrics.setdefault(kernel_id, {})
        if metric in seen:
            raise ValueError(f"duplicate metric {metric} for kernel {kernel_id}")
        seen[metric] = value
        if value is None:
            continue
        if metric in SCALAR_ALIASES:
            scalar_alias_flops[SCALAR_ALIASES[metric]] += value
        elif metric in SCALAR_COMPONENTS:
            category, weight = SCALAR_COMPONENTS[metric]
            scalar_flops[category] += value * weight
        elif metric == TIME_METRIC:
            kernel_seconds += seconds(value, row.get("Metric Unit") or "")
    for category, alias_value in scalar_alias_flops.items():
        if alias_value:
            scalar_flops[category] = alias_value
    required = {
        name for name, (category, _) in SCALAR_COMPONENTS.items() if category == "fp32"
    }
    if not kernel_ids:
        raise ValueError(f"no measured CUDA kernels found: {path}")
    for kernel_id, seen in per_kernel_metrics.items():
        if required - seen.keys():
            raise ValueError(
                f"incomplete required FP32 counters for kernel {kernel_id}: "
                f"{sorted(required - seen.keys())}"
            )
    # Tensor counter support varies by GPU architecture. Unknown Tensor values
    # must not erase valid FP32 counts, or be silently interpreted as zero.
    tensor_flops = 0.0
    tensor_complete = True
    unavailable_tensor_metrics: set[str] = set()
    for values in per_kernel_metrics.values():
        combined = values.get(TENSOR_METRIC)
        if combined is not None:
            tensor_flops += combined
        elif all(values.get(metric) is not None for metric in TENSOR_COMPONENTS.values()):
            tensor_flops += sum(values[metric] for metric in TENSOR_COMPONENTS.values())
        else:
            tensor_complete = False
            unavailable_tensor_metrics.update(
                metric for metric in optional_tensor_metrics
                if (metric in values and values[metric] is None)
            )
            if not any(metric in values for metric in optional_tensor_metrics):
                unavailable_tensor_metrics.add("Tensor counters not collected")
    tensor_by_type = {
        category: (
            sum(values[metric] for values in per_kernel_metrics.values())
            if all(values.get(metric) is not None for values in per_kernel_metrics.values())
            else None
        )
        for category, metric in TENSOR_COMPONENTS.items()
    }
    total_flops = sum(scalar_flops.values()) + tensor_flops if tensor_complete else None
    report = {
        "schema_version": 1,
        "source_csv": str(path.resolve()),
        "kernel_actions": len(kernel_ids),
        "metric_rows": metric_rows,
        "scalar_fp16_flop": scalar_flops["fp16"],
        "scalar_fp32_flop": scalar_flops["fp32"],
        "scalar_fp64_flop": scalar_flops["fp64"],
        "tensor_fp16_bf16_tf32_to_fp32_flop": tensor_flops if tensor_complete else None,
        "tensor_flop_by_type": tensor_by_type,
        "tensor_counter_status": "complete" if tensor_complete else "unavailable_or_partial",
        "unavailable_tensor_metrics": sorted(unavailable_tensor_metrics),
        "total_floating_point_operations": total_flops,
        "scope": "one warmed CenterPoint model forward including decode/NMS; centerpoint_model NVTX range; preprocessing and GUI excluded",
        "fma_counting": "one FMA equals two floating-point operations",
        "caveat": "operation counts come from NCU; clean CUDA-event model time is preferred over replay-distorted profiler time",
    }
    if kernel_seconds > 0 and total_flops is not None:
        report["summed_kernel_active_seconds"] = kernel_seconds
        report["achieved_kernel_active_tflops"] = total_flops / kernel_seconds / 1e12
    return report


def read_clean_profile(path: Path) -> dict[str, Any]:
    """Read the final JSON object from an ordinary, unprofiled inference log."""
    raw = path.read_text(encoding="utf-8")
    for match in re.finditer(r"(?m)^\{", raw):
        try:
            result, _ = json.JSONDecoder().raw_decode(raw[match.start():])
        except json.JSONDecodeError:
            continue
        if result.get("mode") == "ncu_profile" and result.get("status") == "ok":
            return result
    raise ValueError(f"no successful clean inference measurement found: {path}")


def parse_tensor_range(path: Path) -> dict[str, Any]:
    """Read one whole-model app-range result, not per-kernel measurements."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    if "==ERROR==" in raw:
        raise ValueError(f"failed Tensor range measurement: {path}")
    lines = [line for line in raw.splitlines() if line.startswith('"')]
    if not lines:
        raise ValueError(f"no Tensor range CSV records: {path}")
    reverse = {metric: category for category, metric in TENSOR_COMPONENTS.items()}
    counts = {category: None for category in TENSOR_COMPONENTS}
    seen = set()
    actions = set()
    for row in csv.DictReader(lines):
        metric = (row.get("Metric Name") or "").strip()
        if metric not in reverse:
            continue
        if metric in seen:
            raise ValueError(f"duplicate/multiple range results for {metric}")
        seen.add(metric)
        actions.add(row.get("ID", ""))
        value = number(row.get("Metric Value") or "")
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"invalid Tensor range counter: {metric}")
        counts[reverse[metric]] = value
    if len(actions) != 1 or counts["tf32"] is None:
        raise ValueError("one model range with a finite TF32 counter is required")
    return {
        "source_csv": str(path.resolve()), "range_actions": 1,
        "scope": "all CUDA work in one centerpoint_model NVTX range",
        "replay_mode": "app-range", "tensor_flop_by_type": counts,
        "complete": all(value is not None for value in counts.values()),
    }


def set_model_timing(report: dict[str, Any], model_ms: float) -> None:
    if not math.isfinite(model_ms) or model_ms <= 0:
        raise ValueError("model wall time must be positive and finite")
    scale = 1e-12 / (model_ms / 1000.0)
    report["clean_model_wall_ms"] = model_ms
    report["achieved_scalar_fp32_model_tflops"] = report["scalar_fp32_flop"] * scale
    report["scalar_fp32_gflop_per_frame"] = report["scalar_fp32_flop"] / 1e9
    for field, count in (
        ("achieved_model_wall_tflops", report.get("total_floating_point_operations")),
        ("achieved_tensor_model_tflops", report.get("tensor_fp16_bf16_tf32_to_fp32_flop")),
        ("achieved_tf32_tensor_model_tflops", report.get("tensor_flop_by_type", {}).get("tf32")),
    ):
        report[field] = count * scale if count is not None else None


def attach_tensor_range(report: dict[str, Any], tensor: dict[str, Any]) -> None:
    counts = tensor["tensor_flop_by_type"]
    complete = all(value is not None for value in counts.values())
    report["tensor_flop_by_type"] = counts
    report["tensor_range_measurement"] = tensor
    report["tensor_counter_status"] = "complete_model_range" if complete else "tf32_only_model_range"
    report["tensor_fp16_bf16_tf32_to_fp32_flop"] = sum(counts.values()) if complete else None
    report["total_floating_point_operations"] = (
        sum(report[key] for key in ("scalar_fp16_flop", "scalar_fp32_flop", "scalar_fp64_flop"))
        + sum(counts.values()) if complete else None
    )
    report["unavailable_tensor_metrics"] = [
        metric for category, metric in TENSOR_COMPONENTS.items() if counts[category] is None
    ]
    if "clean_model_wall_ms" in report:
        set_model_timing(report, float(report["clean_model_wall_ms"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tensor-range-csv", type=Path)
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--model-wall-ms", type=float)
    timing.add_argument("--clean-profile-log", type=Path)
    args = parser.parse_args()
    report = parse(args.csv)
    if args.tensor_range_csv:
        attach_tensor_range(report, parse_tensor_range(args.tensor_range_csv))
    model_ms = args.model_wall_ms
    if args.clean_profile_log:
        clean = read_clean_profile(args.clean_profile_log)
        model_ms = float(clean["model_timing"]["mean_ms"])
        for key in (
            "dataset", "frame_index", "frame_id", "points", "precision", "profile_range",
            "profile_repeats", "model_samples_ms", "allow_tf32_matmul", "allow_tf32_cudnn",
        ):
            report[key] = clean[key]
        report["clean_profile_log"] = str(args.clean_profile_log.resolve())
        report["profile_plan_sha256"] = clean.get("profile_plan_sha256")
        report["spconv_algorithms_locked"] = clean.get("spconv_algorithms_locked", False)
    if model_ms is not None:
        set_model_timing(report, model_ms)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

