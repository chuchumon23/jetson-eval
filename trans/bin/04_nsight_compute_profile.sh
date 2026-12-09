#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
eval_root="$(cd -- "${project_root}/.." && pwd)"
python_bin="${JETSON_ML_PYTHON:-${project_root}/.venv-ml/bin/python}"
result_root="${JETSON_RESULT_ROOT:-${eval_root}/results}/nsight_compute"
ncu_bin="${NCU_BIN:-/usr/local/cuda/bin/ncu}"
profile_frame="${PROFILE_FRAME:-100}"
warmup_frames="${PROFILE_WARMUP:-50}"
clean_repeats="${PROFILE_CLEAN_REPEATS:-10}"
profile_timeout="${PROFILE_TIMEOUT_SECONDS:-120}"
chunk_size="${PROFILE_CHUNK_KERNELS:-128}"
resume_options=()
if [[ -n "${PROFILE_RESUME_RUN:-}" ]]; then
  resume_options=(--resume-run "${PROFILE_RESUME_RUN}")
fi

if [[ "${EUID}" -ne 0 ]]; then
  echo "[ERROR] NVIDIA performance counters are admin-only on this Jetson." >&2
  echo "        Run: sudo ${project_root}/bin/04_nsight_compute_profile.sh" >&2
  exit 1
fi
for required in "${ncu_bin}" "${python_bin}"; do
  [[ -x "${required}" ]] || { echo "[ERROR] missing executable: ${required}" >&2; exit 1; }
done
for value in "${profile_frame}" "${warmup_frames}" "${clean_repeats}" "${profile_timeout}" "${chunk_size}"; do
  [[ "${value}" =~ ^[0-9]+$ ]] || { echo "[ERROR] profile settings must be integers" >&2; exit 1; }
done
(( clean_repeats > 0 && profile_timeout > 0 && chunk_size > 0 )) || exit 1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${project_root}${PYTHONPATH:+:${PYTHONPATH}}"
export JETSON_DATA_ROOT="${JETSON_DATA_ROOT:-${eval_root}/datasets}"

mkdir -p "${result_root}"
run_root="$(mktemp -d "${result_root}/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
# Only restore ownership of this newly created run, even when profiling fails.
owner_uid="${SUDO_UID:-0}"
owner_gid="${SUDO_GID:-0}"
chown "${owner_uid}:${owner_gid}" "${run_root}"
trap 'chown -R "${owner_uid}:${owner_gid}" "${run_root}"' EXIT
echo "[INFO] output: ${run_root}"
"${ncu_bin}" --version >"${run_root}/ncu_version.txt"
profile_entry=("${python_bin}" "${project_root}/apps/detection_eval/main.py")
failed_datasets=()

for dataset in 119 125; do
  csv_path="${run_root}/${dataset}_ncu.csv"
  clean_path="${run_root}/${dataset}_clean.log"
  json_path="${run_root}/${dataset}_tflops.json"
  echo "[INFO] ${dataset}: save warmed spconv algorithm plan; clean timing ${clean_repeats} times"
  if ! timeout --signal=TERM --kill-after=10s 120s \
    "${profile_entry[@]}" "${dataset}" --ncu-profile --precision fp32 \
      --warmup "${warmup_frames}" --profile-frame "${profile_frame}" \
      --write-profile-plan "${run_root}/${dataset}_profile_plan.json" \
      --profile-repeats "${clean_repeats}" >"${clean_path}" 2>&1; then
    echo "[ERROR] clean timing failed for ${dataset}: ${clean_path}" >&2
    tail -15 "${clean_path}" >&2
    failed_datasets+=("${dataset}")
    continue
  fi
  echo "[INFO] ${dataset}: bounded application replay; ${chunk_size} kernels/process, ${profile_timeout}s/invocation"
  if ! "${python_bin}" -m apps.detection_eval.collect_ncu "${dataset}" \
    --run-root "${run_root}" --ncu "${ncu_bin}" --frame "${profile_frame}" \
    --warmup "${warmup_frames}" --timeout "${profile_timeout}" --chunk-size "${chunk_size}" \
    "${resume_options[@]}"; then
    failed_datasets+=("${dataset}")
    continue
  fi
  tensor_options=()
  tensor_meta="${run_root}/${dataset}_tensor_range.json"
  if [[ -f "${tensor_meta}" ]]; then
    tensor_csv="$("${python_bin}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_csv"])' "${tensor_meta}")"
    tensor_options=(--tensor-range-csv "${tensor_csv}")
  else
    failed_datasets+=("${dataset}:TF32")
  fi
  "${python_bin}" "${project_root}/apps/detection_eval/parse_ncu_csv.py" \
    "${csv_path}" --clean-profile-log "${clean_path}" --output "${json_path}" "${tensor_options[@]}"
done

if (( ${#failed_datasets[@]} )); then
  echo "[ERROR] incomplete datasets: ${failed_datasets[*]}; diagnostics: ${run_root}" >&2
  exit 1
fi
echo "[OK] Nsight Compute reports: ${run_root}"

