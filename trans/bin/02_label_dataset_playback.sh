#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ros_setup="${ROS_SETUP_FILE:-/opt/ros/humble/setup.bash}"
if [[ ! -f "${ros_setup}" ]]; then
  echo "[ERROR] ROS setup file not found: ${ros_setup}" >&2
  exit 1
fi
set +u
# shellcheck disable=SC1090
source "${ros_setup}"
set -u
export PYTHONPATH="${project_root}${PYTHONPATH:+:${PYTHONPATH}}"
exec python3 "${project_root}/apps/label_playback/main.py" "$@"

