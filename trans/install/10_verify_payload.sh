#!/usr/bin/env bash
set -euo pipefail
script_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
data_root="${JETSON_DATA_ROOT:-/mnt/ssd/jetson_eval/datasets}"
manifest="${data_root}/manifests/PAYLOAD.sha256"

for required in \
  "${script_root}/config/dataset_contract.yaml" \
  "${data_root}/road_db/aeva_dataset_20261015_164017/metadata.yaml" \
  "${data_root}/object_detection/119_static/ImageSets/test.txt" \
  "${data_root}/object_detection/125_moving/ImageSets/test.txt" \
  "${data_root}/models/119_static/checkpoint_epoch_30.pth" \
  "${data_root}/models/125_moving/checkpoint_epoch_25.pth" \
  "${manifest}"; do
  if [[ ! -f "${required}" ]]; then
    echo "[FAIL] missing: ${required}" >&2
    exit 1
  fi
done

echo "[INFO] Verifying transferred data. This reads the complete payload."
(
  cd "${data_root}"
  sha256sum --check manifests/PAYLOAD.sha256
)
echo "[OK] Jetson evaluation payload verified."

