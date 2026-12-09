"""Measure Tensor operations over a complete model range without kernel replay."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from apps.detection_eval.parse_ncu_csv import (
    TENSOR_COMPONENTS, attach_tensor_range, parse, parse_tensor_range, read_clean_profile,
)


class TensorCollectionError(RuntimeError):
    pass


def collect_tensor_range(
    dataset: str, output_dir: Path, ncu: Path, plan: Path, clean_log: Path,
    frame: int = 100, warmup: int = 50, timeout: int = 60,
) -> dict:
    reference = read_clean_profile(clean_log)
    digest = sha256(plan.read_bytes()).hexdigest()
    if reference.get("profile_plan_sha256") != digest or not reference.get("spconv_algorithms_locked"):
        raise TensorCollectionError("Tensor collection and clean timing must share the fixed algorithm plan")
    if str(reference["dataset"]) != dataset or reference["frame_index"] != frame:
        raise TensorCollectionError("Tensor range dataset/frame differs from the reference")
    entry = [
        sys.executable, str(Path(__file__).with_name("main.py")), dataset,
        "--ncu-profile", "--precision", "fp32", "--warmup", str(warmup),
        "--profile-frame", str(frame), "--profile-plan", str(plan),
    ]
    # Both datasets completed this TF32-only range in about 38 seconds. Requesting
    # FP16/BF16 as well required extra application replays and exceeded 90 seconds.
    # Collect only the requested TF32 counter; other formats remain unmeasured.
    attempts = [
        ("tf32", [TENSOR_COMPONENTS["tf32"]], timeout),
    ]
    failures = []
    for label, metrics, limit in attempts:
        csv_path = output_dir / f"{dataset}_tensor_range_{label}.csv"
        console_path = output_dir / f"{dataset}_tensor_range_{label}.log"
        command = [
            str(ncu), "--config-file", "off", "--target-processes", "application-only",
            "--replay-mode", "app-range", "--nvtx", "--nvtx-include", "centerpoint_model/",
            "--launch-count", "1", "--clock-control", "none", "--cache-control", "none",
            "--metrics", ",".join(metrics), "--csv", "--page", "details",
            "--print-metric-name", "name", "--print-units", "base",
            "--log-file", str(csv_path), *entry,
        ]
        print(f"[INFO] {dataset}: whole-model Tensor range ({label}), limit {limit}s", flush=True)
        started = time.monotonic()
        with console_path.open("w", encoding="utf-8") as console:
            result = subprocess.run(
                ["timeout", "--signal=TERM", "--kill-after=5s", f"{limit}s", *command],
                stdout=console, stderr=subprocess.STDOUT,
            )
        try:
            if result.returncode:
                reason = "timeout" if result.returncode in (124, 137) else f"exit {result.returncode}"
                raise ValueError(reason)
            tensor = parse_tensor_range(csv_path)
            actual = read_clean_profile(console_path)
            keys = (
                "dataset", "frame_index", "frame_id", "points", "precision", "profile_range",
                "profile_plan_sha256", "allow_tf32_matmul", "allow_tf32_cudnn",
            )
            if any(actual.get(key) != reference.get(key) for key in keys):
                raise TensorCollectionError("Profiled model input/settings differ from the FP32 reference")
            if actual.get("profile_repeats") != 1 or not actual.get("spconv_algorithms_locked"):
                raise TensorCollectionError("Expected exactly one fixed-algorithm model range")
            tensor.update({
                "profile_plan_sha256": digest, "profile_console": str(console_path.resolve()),
                "elapsed_seconds": time.monotonic() - started,
                "failed_attempts": failures,
            })
            print(f"[OK] {dataset}: TF32 Tensor operations = {tensor['tensor_flop_by_type']['tf32']:,.0f}", flush=True)
            return tensor
        except (ValueError, OSError) as exc:
            error = f"{label}: {exc}; logs: {csv_path}, {console_path}"
            failures.append(error)
            print(f"[WARN] {error}", flush=True)
    raise TensorCollectionError("Whole-model TF32 measurement failed: " + " | ".join(failures))


def recover(args) -> int:
    source = args.source_run.resolve()
    parent = source.parent
    output = Path(tempfile.mkdtemp(prefix="tensor_recovery_", dir=parent))
    # Make new logs readable immediately during sudo execution, not just at exit.
    uid, gid = int(os.environ.get("SUDO_UID", os.getuid())), int(os.environ.get("SUDO_GID", os.getgid()))
    os.chown(output, uid, gid)
    os.chmod(output, 0o750)
    print(f"[INFO] recovery output: {output}", flush=True)
    failed = []
    try:
        for dataset in args.datasets:
            report_path = source / f"{dataset}_tflops.json"
            report = json.loads(report_path.read_text())
            coverage = json.loads((source / f"{dataset}_coverage.json").read_text())
            scalar = parse(source / f"{dataset}_ncu.csv")
            if scalar["kernel_actions"] != coverage["expected_model_kernels"] or scalar["scalar_fp32_flop"] != report["scalar_fp32_flop"]:
                raise ValueError("Reference FP32 counts/coverage are inconsistent")
            clean_log = source / f"{dataset}_clean.log"
            warmup = re.search(r"Nsight warm-up: (\d+) frames", clean_log.read_text())
            if warmup is None:
                raise ValueError("Reference warm-up metadata is missing")
            try:
                tensor = collect_tensor_range(
                    dataset, output, args.ncu, source / f"{dataset}_profile_plan.json",
                    clean_log, frame=int(report["frame_index"]),
                    warmup=int(warmup.group(1)), timeout=args.timeout,
                )
                attach_tensor_range(report, tensor)
                report["recovered_from"] = str(report_path)
                report["fp32_remeasured"] = False
                destination = output / f"{dataset}_tflops.json"
                destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
                print(json.dumps({
                    "dataset": dataset, "tf32_gflop": tensor["tensor_flop_by_type"]["tf32"] / 1e9,
                    "achieved_tf32_tensor_model_tflops": report["achieved_tf32_tensor_model_tflops"],
                    "report": str(destination),
                }), flush=True)
            except TensorCollectionError as exc:
                failed.append(dataset)
                print(f"[ERROR] {dataset}: {exc}", file=sys.stderr, flush=True)
    finally:
        for path in output.iterdir():
            os.chown(path, uid, gid)
    print(f"[{'ERROR' if failed else 'OK'}] Tensor recovery results: {output}", flush=True)
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_run", type=Path)
    parser.add_argument("--datasets", nargs="+", choices=("119", "125"), default=["119", "125"])
    parser.add_argument("--ncu", type=Path, default=Path("/usr/local/cuda/bin/ncu"))
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    if os.geteuid() != 0:
        parser.error("Jetson performance counters require sudo; use bin/05_tf32_tensor_recovery.sh")
    try:
        return recover(args)
    except (OSError, ValueError, TensorCollectionError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
