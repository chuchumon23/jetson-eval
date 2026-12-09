#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ros_setup="${ROS_SETUP_FILE:-/opt/ros/humble/setup.bash}"
local_ros_prefix="${project_root}/.deps/mcap/opt/ros/humble"

if [[ ! -f "${ros_setup}" ]]; then
  echo "[ERROR] ROS setup file not found: ${ros_setup}" >&2
  exit 1
fi

# ROS setup scripts are not nounset-safe.
set +u
# shellcheck disable=SC1090
source "${ros_setup}"
set -u

# A system installation is preferred. The export also ships the two official
# arm64 Debian packages unpacked under .deps so the player works without sudo.
if ! ros2 pkg prefix rosbag2_storage_mcap >/dev/null 2>&1; then
  if [[ ! -f "${local_ros_prefix}/lib/librosbag2_storage_mcap.so" ]]; then
    echo "[ERROR] rosbag2 MCAP storage plugin is not installed." >&2
    echo "        Run trans/install/20_prepare_ros_mcap.sh or install ros-humble-rosbag2-storage-mcap." >&2
    exit 1
  fi
  export AMENT_PREFIX_PATH="${local_ros_prefix}${AMENT_PREFIX_PATH:+:${AMENT_PREFIX_PATH}}"
  export LD_LIBRARY_PATH="${local_ros_prefix}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

exec python3 "${project_root}/apps/road_db/main.py" "$@"

