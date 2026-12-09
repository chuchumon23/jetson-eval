#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ros_setup="${ROS_SETUP_FILE:-/opt/ros/humble/setup.bash}"
local_prefix="${project_root}/.deps/mcap/opt/ros/humble"

if [[ ! -f "${ros_setup}" ]]; then
  echo "[FAIL] ROS 2 Humble setup not found: ${ros_setup}" >&2
  exit 1
fi

set +u
# shellcheck disable=SC1090
source "${ros_setup}"
set -u

if ros2 pkg prefix rosbag2_storage_mcap >/dev/null 2>&1; then
  echo "[OK] system rosbag2_storage_mcap: $(ros2 pkg prefix rosbag2_storage_mcap)"
  exit 0
fi

for library in libmcap.so librosbag2_storage_mcap.so; do
  path="${local_prefix}/lib/${library}"
  if [[ ! -r "${path}" ]]; then
    echo "[FAIL] bundled MCAP library is missing: ${path}" >&2
    exit 1
  fi
  if ! file "${path}" | grep -q 'ARM aarch64'; then
    echo "[FAIL] bundled MCAP library is not aarch64: ${path}" >&2
    exit 1
  fi
done

export AMENT_PREFIX_PATH="${local_prefix}${AMENT_PREFIX_PATH:+:${AMENT_PREFIX_PATH}}"
export LD_LIBRARY_PATH="${local_prefix}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
if ! ros2 pkg prefix rosbag2_storage_mcap >/dev/null 2>&1; then
  echo "[FAIL] bundled rosbag2_storage_mcap could not be discovered" >&2
  exit 1
fi

echo "[OK] bundled ROS 2 Humble MCAP plugin: ${local_prefix}"
echo "[INFO] official Ubuntu 22.04 arm64 packages: mcap-vendor 0.15.17, rosbag2-storage-mcap 0.15.17"

