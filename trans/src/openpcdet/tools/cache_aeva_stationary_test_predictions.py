#!/usr/bin/env python3
"""Create a pickle-free CenterPoint prediction cache for 10 Hz test playback."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from visualize_aeva_stationary_test import (
    DEFAULT_CFG,
    DEFAULT_CKPT,
    CenterPointTestRunner,
)


DEFAULT_OUTPUT = (
    Path('/workspace/OpenPCDet/output/custom_models')
    / 'centerpoint_aeva_stationary_pedestrian_v1'
    / 'stationary_pedestrian_30ep_seed666'
    / 'test_predictions_safe_v1.npz'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cfg-file', type=Path, default=DEFAULT_CFG)
    parser.add_argument('--ckpt', type=Path, default=DEFAULT_CKPT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--force', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output.expanduser().resolve()
    if output.exists() and not args.force:
        raise FileExistsError(f'Cache already exists; pass --force to replace it: {output}')

    runner = CenterPointTestRunner(
        args.cfg_file.expanduser().resolve(),
        args.ckpt.expanduser().resolve(),
        score_threshold=0.0,
    )
    print('warming up CUDA kernels', flush=True)
    runner.infer(0)
    frame_ids: list[str] = []
    offsets = [0]
    boxes: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    inference_ms: list[float] = []

    for index in range(len(runner)):
        frame = runner.infer(index)
        frame_ids.append(frame.frame_id)
        boxes.append(np.asarray(frame.pred_boxes, dtype=np.float32).reshape(-1, 7))
        scores.append(np.asarray(frame.pred_scores, dtype=np.float32).reshape(-1))
        labels.append(np.asarray(frame.pred_labels, dtype=np.int32).reshape(-1))
        inference_ms.append(float(frame.inference_ms))
        offsets.append(offsets[-1] + len(frame.pred_boxes))
        if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(runner):
            print(f'cached {index + 1}/{len(runner)} frames', flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        schema_version=np.asarray([1], dtype=np.int32),
        frame_ids=np.asarray(frame_ids, dtype='U32'),
        offsets=np.asarray(offsets, dtype=np.int64),
        boxes=np.concatenate(boxes, axis=0) if boxes else np.empty((0, 7), np.float32),
        scores=np.concatenate(scores) if scores else np.empty((0,), np.float32),
        labels=np.concatenate(labels) if labels else np.empty((0,), np.int32),
        inference_ms=np.asarray(inference_ms, dtype=np.float32),
    )
    print(
        f'wrote {len(frame_ids)} frames and {offsets[-1]} predictions to {output}',
        flush=True,
    )


if __name__ == '__main__':
    main()
