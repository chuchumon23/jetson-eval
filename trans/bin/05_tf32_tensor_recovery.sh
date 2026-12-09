#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${JETSON_ML_PYTHON:-${project_root}/.venv-ml/bin/python}"
if (( $# == 0 )); then
  echo "Usage: sudo $0 /path/to/completed_fp32_run [--datasets 119 125]" >&2
  exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${project_root}${PYTHONPATH:+:${PYTHONPATH}}"
exec "${python_bin}" -m apps.detection_eval.tensor_range "$@"
