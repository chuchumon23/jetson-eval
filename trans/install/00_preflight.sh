#!/usr/bin/env bash
set -euo pipefail
echo "== Platform =="
uname -a
uname -m
cat /etc/nv_tegra_release 2>/dev/null || true
echo "== Storage =="
findmnt /mnt/ssd || true
df -hT /mnt/ssd 2>/dev/null || true
echo "== GPU stack =="
command -v nvcc >/dev/null && nvcc --version || true
command -v trtexec >/dev/null && trtexec --version || true
echo "== ROS =="
find /opt/ros -maxdepth 1 -mindepth 1 -type d -printf '%f\n' 2>/dev/null || true
echo "== Docker =="
docker info 2>/dev/null | sed -n '1,80p' || true
echo "[INFO] 읽기 전용 preflight 완료"

