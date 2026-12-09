"""Freeze the normally selected spconv algorithms for reproducible profiling."""

from __future__ import annotations

import json
from pathlib import Path

from apps.detection_eval.engine import sha256_file


def engine_identity(engine):
    spec = engine.spec
    return {
        "dataset": str(spec.dataset_id),
        "precision": engine.precision,
        "checkpoint_sha256": sha256_file(spec.model_path),
        "config_sha256": sha256_file(engine.config_path),
    }


def capture_plan(engine, path: Path):
    import torch
    from spconv.pytorch.conv import SparseConvolution
    from spconv.pytorch import ops
    from spconv.pytorch.cppcore import _TORCH_DTYPE_TO_TV

    if engine.precision != "fp32":
        raise ValueError("The reproducible profiling plan currently supports FP32 only")
    arch = tuple(torch.cuda.get_device_capability())
    entries = {}
    for module in engine.model.modules():
        if not isinstance(module, SparseConvolution):
            continue
        dtype = int(_TORCH_DTYPE_TO_TV[module.weight.dtype])
        kv = module.weight.numel() // (module.in_channels * module.out_channels)
        key = (dtype, dtype, dtype, module.out_channels, module.in_channels, kv > 32)
        result, exists = ops.CONV_CPP.get_tuned_algo(
            0, *key[:5], arch, -1, key[5],
        )
        if exists:
            entries[key] = {"key": list(key), "algorithm": str(result.algo_desp)}
    if not entries:
        raise RuntimeError("No warmed spconv algorithm choices found")
    plan = {
        "schema_version": 1, "identity": engine_identity(engine),
        "arch": list(arch), "algorithms": list(entries.values()),
        "scope": "profiling only; algorithms chosen by the ordinary warm-up are preserved",
    }
    path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return plan


def install_plan(engine, path: Path):
    """Route each convolution cache key to a tuner with one selected candidate."""
    import torch
    from spconv import algo
    from spconv.pytorch import ops
    from spconv.pytorch.cppcore import _TORCH_DTYPE_TO_TV

    plan = json.loads(path.read_text(encoding="utf-8"))
    if plan["identity"] != engine_identity(engine):
        raise ValueError("Profiling plan checkpoint/config/precision identity mismatch")
    if tuple(plan["arch"]) != tuple(torch.cuda.get_device_capability()):
        raise ValueError("Profiling plan GPU architecture mismatch")
    registry = {str(desp): desp for desp in algo.ALL_CONV_ALGO_DESPS}
    tuners = {}
    selected = {}
    for entry in plan["algorithms"]:
        key = tuple(entry["key"])
        name = entry["algorithm"]
        if name not in registry:
            raise ValueError(f"Selected spconv algorithm is unavailable: {name}")
        tuners[key] = algo.ConvTunerSimple([registry[name]])
        selected[key] = name
    original = ops.implicit_gemm
    arch = tuple(plan["arch"])

    def locked_implicit_gemm(features, filters, *args, **kwargs):
        output_dtype = kwargs.get("output_dtype") or features.dtype
        k, c = int(filters.shape[0]), int(filters.shape[-1])
        kv = filters.numel() // (k * c)
        key = (
            int(_TORCH_DTYPE_TO_TV[features.dtype]),
            int(_TORCH_DTYPE_TO_TV[filters.dtype]),
            int(_TORCH_DTYPE_TO_TV[output_dtype]), k, c, kv > 32,
        )
        if key not in tuners:
            raise RuntimeError(f"No saved spconv profiling choice for {key}")
        previous = ops.CONV_CPP
        ops.CONV_CPP = tuners[key]
        try:
            result = original(features, filters, *args, **kwargs)
            tuned, exists = tuners[key].get_tuned_algo(0, *key[:5], arch, -1, key[5])
            if not exists or str(tuned.algo_desp) != selected[key]:
                raise RuntimeError(f"spconv did not use the saved profiling algorithm for {key}")
            return result
        finally:
            ops.CONV_CPP = previous

    ops.implicit_gemm = locked_implicit_gemm

    def restore():
        ops.implicit_gemm = original

    return restore
