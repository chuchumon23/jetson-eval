#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=trans/year_2_evaluation/bin/_paths.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/_paths.sh"
ros_setup="${ROS_SETUP_FILE:-/opt/ros/humble/setup.bash}"
if [[ ! -f "${ros_setup}" ]]; then
  echo "[ERROR] ROS setup file not found: ${ros_setup}" >&2
  exit 1
fi
set +u
# shellcheck disable=SC1090
source "${ros_setup}"
set -u
exec python3 "${export_root}/apps/label_playback/main.py" "$@"
