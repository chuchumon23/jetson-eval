"""Collect bounded NCU application-replay chunks and verify complete coverage."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

from apps.detection_eval.parse_ncu_csv import (
    parse, read_clean_profile, SCALAR_COMPONENTS,
)
from hashlib import sha256
from apps.detection_eval.tensor_range import collect_tensor_range, TensorCollectionError


class CollectionError(RuntimeError):
    pass


class KernelIdentityError(CollectionError):
    """The launch inventory and measured kernel identities cannot be matched."""


def read_rows(path: Path) -> list[dict[str, str]]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if "==ERROR==" in raw:
        errors = [line for line in raw.splitlines() if "==ERROR==" in line]
        raise CollectionError("; ".join(errors))
    rows = list(csv.DictReader(line for line in raw.splitlines() if line.startswith('"')))
    if not rows:
        raise CollectionError(f"No measured kernels in {path}")
    return rows


def group_rows(rows: list[dict[str, str]]) -> list[list[dict[str, str]]]:
    groups = {}
    for row in rows:
        key = (row["Process ID"], row["Context"], row["ID"])
        groups.setdefault(key, []).append(row)
    return list(groups.values())


def signature(row: dict[str, str]) -> tuple[str, str, str]:
    return tuple(row[key] for key in ("Kernel Name", "Block Size", "Grid Size"))


def validate_chunk(
    inventory: list[list[dict[str, str]]],
    rows: list[dict[str, str]],
    start: int,
    count: int,
) -> list[list[dict[str, str]]]:
    groups = group_rows(rows)
    if len(groups) != count or start + count > len(inventory):
        raise CollectionError(f"Coverage mismatch at {start}: expected {count}, got {len(groups)}")
    for offset, group in enumerate(groups):
        expected = signature(inventory[start + offset][0])
        if signature(group[0]) != expected:
            raise KernelIdentityError(
                f"Kernel order/shape mismatch at {start + offset}: "
                f"expected {expected}, got {signature(group[0])}"
            )
    return groups


def merge_rows(inventory, chunks):
    """Require each launch exactly once before producing a model-wide CSV."""
    coverage = [None] * len(inventory)
    for start, count, rows in chunks:
        groups = validate_chunk(inventory, rows, start, count)
        for offset, group in enumerate(groups):
            index = start + offset
            if coverage[index] is not None:
                raise CollectionError(f"Duplicate kernel coverage at {index}")
            coverage[index] = group
    if any(group is None for group in coverage):
        raise CollectionError("Incomplete model kernel coverage")
    merged = []
    for index, group in enumerate(coverage):
        for source_row in group:
            row = source_row.copy()
            row.update({"ID": str(index), "Process ID": "merged", "Context": "1"})
            merged.append(row)
    return merged


def valid_prefix(rows, inventory, metrics):
    """Recover only a contiguous, finite, order/shape-verified launch prefix."""
    recovered = []
    for index, group in enumerate(group_rows(rows)):
        if index >= len(inventory) or group[0]["ID"] != str(index):
            break
        if signature(group[0]) != signature(inventory[index][0]):
            break
        selected = [row for row in group if row["Metric Name"] in metrics]
        if len(selected) != len(metrics) or {row["Metric Name"] for row in selected} != set(metrics):
            break
        try:
            values = [float(row["Metric Value"].replace(",", "")) for row in selected]
        except ValueError:
            break
        if not all(math.isfinite(value) and value >= 0 for value in values):
            break
        recovered.extend(selected)
    return recovered


def compatible_resume(args):
    if args.resume_run is None:
        return None
    old_log = args.resume_run / f"{args.dataset}_clean.log"
    old_csv = args.resume_run / f"{args.dataset}_ncu.csv"
    new_log = args.run_root / f"{args.dataset}_clean.log"
    if not old_log.is_file() or not old_csv.is_file():
        return None
    old = read_clean_profile(old_log)
    new = read_clean_profile(new_log)
    if not old.get("profile_plan_sha256") or old.get("profile_plan_sha256") != new.get("profile_plan_sha256"):
        print("[INFO] prior counters have no matching fixed-algorithm plan; fresh collection required", flush=True)
        return None
    keys = ("dataset", "frame_index", "frame_id", "points", "precision",
            "allow_tf32_matmul", "allow_tf32_cudnn", "profile_range")
    if any(old[key] != new[key] for key in keys):
        raise CollectionError("Resume input/precision metadata differs from current measurement")
    for pattern in (r"Loading parameters from checkpoint (.+?) to CPU", r"Nsight warm-up: (\d+) frames"):
        old_match = re.search(pattern, old_log.read_text())
        new_match = re.search(pattern, new_log.read_text())
        if not old_match or not new_match or old_match.group(1) != new_match.group(1):
            raise CollectionError("Resume checkpoint/warm-up metadata differs")
    # Failed raw logs are retained unchanged. Only validated prefix rows can be
    # reused; the error marker and invalid last kernel never enter a report.
    raw = old_csv.read_text(encoding="utf-8", errors="replace")
    return old_csv, list(csv.DictReader(line for line in raw.splitlines() if line.startswith('"')))


def write_rows(path, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), quoting=csv.QUOTE_ALL)
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(stream.getvalue(), encoding="utf-8")


def collect(args) -> None:
    run_root = args.run_root
    dataset = args.dataset
    plan_path = run_root / f"{dataset}_profile_plan.json"
    if not plan_path.is_file():
        raise CollectionError(f"Missing fixed-algorithm plan: {plan_path}")
    plan_hash = sha256(plan_path.read_bytes()).hexdigest()
    clean = read_clean_profile(run_root / f"{dataset}_clean.log")
    if clean.get("profile_plan_sha256") != plan_hash or not clean.get("spconv_algorithms_locked"):
        raise CollectionError("Clean timing and counter collection do not use the same fixed-algorithm plan")
    entry = [
        sys.executable, str(Path(__file__).with_name("main.py")), dataset,
        "--ncu-profile", "--precision", "fp32", "--warmup", str(args.warmup),
        "--profile-frame", str(args.frame),
        "--profile-plan", str(plan_path),
    ]
    common = [
        str(args.ncu), "--config-file", "off", "--target-processes", "application-only",
        "--nvtx", "--nvtx-include", "centerpoint_model/",
        # Application replay does not save/restore every kernel's device memory.
        "--replay-mode", "application", "--app-replay-mode", "strict",
        "--clock-control", "none", "--cache-control", "none",
        # NCU auto-simplifies demangled names differently in different reports
        # (e.g. generated spconv names become cumm::conv_kernel). Preserve the
        # real CUDA symbol for identity checks, including template parameters.
        "--rename-kernels", "off", "--kernel-name-base", "mangled",
        "--print-kernel-base", "mangled",
        "--csv", "--page", "details", "--print-metric-name", "name", "--print-units", "base",
    ]

    def run(stem: str, metrics: list[str], filters: list[str]):
        csv_path = run_root / f"{stem}.csv"
        console_path = run_root / f"{stem}.log"
        command = common + ["--metrics", ",".join(metrics), "--log-file", str(csv_path)] + filters + entry
        started = time.monotonic()
        with console_path.open("w", encoding="utf-8") as console:
            # timeout also terminates profiler children; no orphan GPU process.
            result = subprocess.run(
                ["timeout", "--signal=TERM", "--kill-after=10s", str(args.timeout) + "s", *command],
                stdout=console, stderr=subprocess.STDOUT,
            )
        elapsed = time.monotonic() - started
        if result.returncode:
            reason = "timeout" if result.returncode in (124, 137) else f"exit {result.returncode}"
            details = console_path.read_text(encoding="utf-8", errors="replace").splitlines()[-8:]
            if csv_path.is_file():
                details += [line for line in csv_path.read_text(encoding="utf-8", errors="replace").splitlines()
                            if "==ERROR==" in line]
            raise CollectionError(f"{reason} after {elapsed:.1f}s; {console_path}: " + " | ".join(details))
        return csv_path, read_rows(csv_path)

    print(f"[INFO] {dataset}: collecting kernel inventory (launch metadata only)", flush=True)
    inventory_path, inventory_rows = run(f"{dataset}_inventory", ["launch__grid_size"], [])
    inventory = group_rows(inventory_rows)
    for group in inventory:
        value = float(group[0]["Metric Value"].replace(",", ""))
        if not math.isfinite(value) or value <= 0:
            raise CollectionError("Invalid launch inventory")
    total = len(inventory)
    print(f"[OK] {dataset}: {total} model kernels; chunks of at most {args.chunk_size}", flush=True)

    fp32_metrics = [name for name, (dtype, _) in SCALAR_COMPONENTS.items() if dtype == "fp32"]
    # Separate SASS-patching metrics from hardware Tensor metrics. Each short
    # invocation can use its own collection passes without kernel memory replay.
    phases = [("fp32", fp32_metrics)]
    phase_rows = {}
    manifests = {}
    resumed = compatible_resume(args)
    reused = {}
    for phase, metrics in phases:
        chunks = []
        sources = []
        prefix_count = 0
        if resumed is not None:
            source, old_rows = resumed
            prefix_rows = valid_prefix(old_rows, inventory, metrics)
            prefix_count = len(group_rows(prefix_rows))
            if prefix_count:
                chunks.append((0, prefix_count, prefix_rows))
                sources.append(str(source))
                reused[phase] = {"source": str(source), "verified_kernels": prefix_count}
                print(f"[OK] {dataset} {phase}: verified/reused {prefix_count}/{total} kernels", flush=True)
            else:
                print(
                    f"[INFO] {dataset} {phase}: previous kernel names do not match the "
                    "raw-symbol inventory; collecting fresh counters",
                    flush=True,
                )

        def collect_range(start: int, count: int, retries: int = 0):
            stem = f"{dataset}_{phase}_{start:06d}_{count:04d}"
            print(f"[INFO] {dataset} {phase}: kernels {start + 1}-{start + count}/{total}", flush=True)
            try:
                path, rows = run(stem, metrics, ["--launch-skip", str(start), "--launch-count", str(count)])
                validate_chunk(inventory, rows, start, count)
                if phase == "fp32":
                    parse(path)  # Required scalar counters must all be finite.
                sources.append(str(path))
                chunks.append((start, count, rows))
            except KernelIdentityError:
                # Retrying smaller ranges cannot fix an identity mismatch.
                # Keep all raw evidence and fail rather than weaken matching.
                raise
            except (CollectionError, ValueError) as exc:
                if count <= 1 or retries >= 2:
                    raise CollectionError(f"{dataset} {phase} kernels {start}-{start + count}: {exc}") from exc
                split = max(1, count // 4)
                print(f"[WARN] {exc}\n[INFO] retrying this range in chunks of {split}", flush=True)
                for offset in range(start, start + count, split):
                    collect_range(offset, min(split, start + count - offset), retries + 1)

        # Test the previous failure boundary first, in a fresh process, so a
        # kernel-specific failure is detected before another full collection.
        starts = list(range(prefix_count, total, args.chunk_size))
        boundary_start = (480 // args.chunk_size) * args.chunk_size
        if boundary_start in starts:
            starts.remove(boundary_start)
            starts.insert(0, boundary_start)
        try:
            for start in starts:
                collect_range(start, min(args.chunk_size, total - start))
            phase_rows[phase] = merge_rows(inventory, chunks)
            manifests[phase] = sources
        except CollectionError as exc:
            if phase == "fp32":
                raise
            print(f"[WARN] Tensor collection incomplete; preserving complete scalar FP32 result: {exc}", flush=True)
            break
        if phase == "fp32":
            # Publish valid scalar counts even if optional Tensor collection fails.
            write_rows(run_root / f"{dataset}_ncu.csv", phase_rows[phase])
            print(f"[OK] {dataset}: complete FP32 coverage {total}/{total}", flush=True)

    merged = phase_rows["fp32"]
    output = run_root / f"{dataset}_ncu.csv"
    write_rows(output, merged)
    report = parse(output)
    if report["kernel_actions"] != total:
        raise CollectionError("Merged model count does not match launch inventory")
    tensor_status = "incomplete"
    try:
        tensor = collect_tensor_range(
            dataset, run_root, args.ncu, plan_path, run_root / f"{dataset}_clean.log",
            frame=args.frame, warmup=args.warmup, timeout=min(args.timeout, 60),
        )
        (run_root / f"{dataset}_tensor_range.json").write_text(json.dumps(tensor, indent=2) + "\n")
        tensor_status = "complete_model_range" if tensor["complete"] else "tf32_only_model_range"
    except TensorCollectionError as exc:
        print(f"[WARN] preserving complete FP32 counts; Tensor range failed: {exc}", flush=True)
    manifest = {
        "dataset": dataset, "frame_index": args.frame,
        "inventory": str(inventory_path), "expected_model_kernels": total,
        "collected_model_kernels": report["kernel_actions"],
        "coverage": "complete", "replay_mode": "application",
        "kernel_name_format": "mangled",
        "kernel_renaming": False,
        "coverage_scope": "required scalar FP32 counters for every model kernel",
        "tensor_coverage": tensor_status,
        "max_kernels_per_process": args.chunk_size, "source_chunks": manifests,
        "reused_prefix": reused,
        "profile_plan": str(plan_path),
        "profile_plan_sha256": plan_hash,
    }
    (run_root / f"{dataset}_coverage.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] {dataset}: complete, shape/order-verified kernel coverage: {total}/{total}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("119", "125"))
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--ncu", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--resume-run", type=Path)
    args = parser.parse_args()
    if args.chunk_size <= 0 or args.timeout <= 0:
        parser.error("chunk size and timeout must be positive")
    try:
        collect(args)
    except (CollectionError, OSError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
