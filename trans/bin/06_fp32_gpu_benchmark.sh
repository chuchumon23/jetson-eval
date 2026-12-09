#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${JETSON_ML_PYTHON:-${project_root}/.venv-ml/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${project_root}${PYTHONPATH:+:${PYTHONPATH}}"
export NVIDIA_TF32_OVERRIDE=0
exec "${python_bin}" -m apps.fp32_benchmark.main "$@"
