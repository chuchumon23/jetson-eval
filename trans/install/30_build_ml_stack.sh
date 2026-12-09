#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "${project_root}/config/ml_stack_versions.env"
venv="${JETSON_ML_VENV:-${project_root}/.venv-ml}"

if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "[FAIL] this build is for Jetson aarch64" >&2
  exit 1
fi
if ! grep -q 'R36.*REVISION: 5.0' /etc/nv_tegra_release; then
  echo "[FAIL] expected L4T 36.5.0; refusing an unreviewed platform build" >&2
  exit 1
fi
for source_dir in cumm spconv openpcdet; do
  [[ -f "${project_root}/src/${source_dir}/setup.py" ]] || {
    echo "[FAIL] source missing: ${project_root}/src/${source_dir}" >&2
    exit 1
  }
done

python3 -m venv --system-site-packages "${venv}"
python_bin="${venv}/bin/python"
pip_cmd=("${python_bin}" -m pip)

"${pip_cmd[@]}" install \
  --index-url "${JETSON_PYTORCH_INDEX}" \
  "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}"
"${pip_cmd[@]}" install \
  'numpy==1.26.4' 'scipy==1.11.4' 'numba==0.61.2' 'llvmlite==0.44.0' \
  'easydict==1.13' 'tqdm==4.67.1' 'SharedArray==3.2.4' \
  'scikit-image==0.22.0' 'tensorboardX==2.6.4' 'cffi==1.17.1' \
  'pccm==0.4.16' 'ninja==1.11.1.4' 'pybind11==2.13.6'

export CUMM_CUDA_VERSION="${CUDA_VERSION}"
export CUMM_CUDA_ARCH_LIST="${CUDA_ARCH}"
export CUMM_DISABLE_JIT=1
export SPCONV_DISABLE_JIT=1
export TORCH_CUDA_ARCH_LIST="${CUDA_ARCH}"
export MAX_JOBS="${MAX_JOBS:-6}"

(cd "${project_root}/src/cumm" && "${pip_cmd[@]}" install --no-build-isolation --no-deps .)
(cd "${project_root}/src/spconv" && "${pip_cmd[@]}" install --no-build-isolation --no-deps .)
(cd "${project_root}/src/openpcdet" && "${pip_cmd[@]}" install --no-build-isolation --no-deps .)

"${pip_cmd[@]}" check
"${python_bin}" - <<'PY'
import platform
import spconv
import torch
import torchvision
assert platform.machine() == "aarch64"
assert torch.cuda.is_available()
assert torch.cuda.get_device_capability(0) == (8, 7)
print({
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "spconv": spconv.__version__,
    "cuda": torch.version.cuda,
    "device": torch.cuda.get_device_name(0),
})
PY
echo "[OK] Jetson ML stack built and checked: ${venv}"

