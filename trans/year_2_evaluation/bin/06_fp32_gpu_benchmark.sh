#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=trans/year_2_evaluation/bin/_paths.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/_paths.sh"
python_bin="${JETSON_ML_PYTHON:-${runtime_root}/.venv-ml/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
export NVIDIA_TF32_OVERRIDE=0
exec "${python_bin}" "${export_root}/apps/fp32_benchmark/main.py" "$@"
