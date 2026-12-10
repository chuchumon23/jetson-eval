#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=trans/year_2_evaluation/bin/_paths.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/_paths.sh"
ml_python="${JETSON_ML_PYTHON:-${runtime_root}/.venv-ml/bin/python}"
ros_setup="${ROS_SETUP_FILE:-/opt/ros/humble/setup.bash}"
if [[ ! -x "${ml_python}" ]]; then
  echo "[ERROR] Jetson ML environment is missing: ${ml_python}" >&2
  echo "        Run trans/install/30_build_ml_stack.sh first." >&2
  exit 1
fi
if [[ -f "${ros_setup}" ]]; then
  set +u
  # shellcheck disable=SC1090
  source "${ros_setup}"
  set -u
fi
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.7}"
# Cap clocks without changing the GPU core configuration; inference keeps the user.
ensure_power=true
for argument in "$@"; do
  if [[ "${argument}" == "--help" || "${argument}" == "-h" ]]; then
    ensure_power=false
  fi
done
if [[ "${ensure_power}" == true ]]; then
  "${ml_python}" "${export_root}/apps/common/low_power.py" --apply
  export JETSON_EVAL_POWER_POLICY=custom_low_power
fi
exec "${ml_python}" "${export_root}/apps/detection_eval/main.py" "$@"
