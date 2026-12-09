#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
  echo "Usage: bash $0 <Jetson-IP-or-hostname>" >&2
  echo "Example: bash $0 10.20.30.2" >&2
  exit 2
fi

jetson_host="$1"
jetson_user="${JETSON_USER:-kopti}"
source_trans="/home/chu/Desktop/trans/"
source_data="/home/chu/Desktop/dataset/"
target_root="/mnt/ssd/jetson_eval"

if [[ ! -f "${source_trans}/README.md" || ! -f "${source_data}/manifests/PAYLOAD.sha256" ]]; then
  echo "[FAIL] Transfer package is incomplete. Check trans and dataset first." >&2
  exit 1
fi

echo "[INFO] Target: ${jetson_user}@${jetson_host}:${target_root}"
ssh "${jetson_user}@${jetson_host}" \
  "mkdir -p '${target_root}/trans' '${target_root}/datasets' '${target_root}/results'"

echo "[1/2] Copying project package"
rsync -aH --partial --info=progress2 \
  "${source_trans}" "${jetson_user}@${jetson_host}:${target_root}/trans/"

echo "[2/2] Copying datasets and models"
rsync -aH --partial --info=progress2 \
  "${source_data}" "${jetson_user}@${jetson_host}:${target_root}/datasets/"

echo "[OK] Transfer complete. Verify on Jetson with:"
echo "  bash ${target_root}/trans/install/10_verify_payload.sh"

