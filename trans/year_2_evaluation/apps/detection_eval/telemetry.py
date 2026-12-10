"""Best-effort tegrastats collection without changing power or clock settings."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any, TextIO

import numpy as np


class TegrastatsCapture:
    def __init__(self, output: Path, interval_ms: int = 1000) -> None:
        self.output = output
        self.interval_ms = interval_ms
        self.process: subprocess.Popen | None = None
        self.stream: TextIO | None = None

    def start(self) -> None:
        executable = "/usr/bin/tegrastats"
        if not Path(executable).is_file():
            return
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.output.open("w", encoding="utf-8")
        self.process = subprocess.Popen(
            [executable, "--interval", str(self.interval_ms)],
            stdout=self.stream,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def stop(self) -> None:
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
        if self.stream is not None:
            self.stream.close()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_exc):
        self.stop()


def summarize_tegrastats(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"samples": 0, "status": "tegrastats unavailable"}
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    temperatures: dict[str, list[float]] = {}
    powers: dict[str, list[float]] = {}
    gpu_utilization: list[float] = []
    for line in lines:
        for name, value in re.findall(r"([A-Za-z0-9_]+)@([0-9.]+)C", line):
            temperatures.setdefault(name, []).append(float(value))
        for name, current, _average in re.findall(
            r"([A-Za-z0-9_]+)\s+([0-9]+)mW/([0-9]+)mW", line
        ):
            powers.setdefault(name, []).append(float(current))
        match = re.search(r"GR3D_FREQ\s+([0-9.]+)%", line)
        if match:
            gpu_utilization.append(float(match.group(1)))

    def stats(values: list[float]) -> dict[str, float]:
        array = np.asarray(values, dtype=np.float64)
        return {"mean": float(array.mean()), "max": float(array.max())}

    return {
        "samples": len(lines),
        "status": "ok" if lines else "empty",
        "temperature_c": {name: stats(values) for name, values in temperatures.items()},
        "power_mw": {name: stats(values) for name, values in powers.items()},
        "gpu_utilization_percent": stats(gpu_utilization) if gpu_utilization else {},
        "raw_log": str(path),
    }
