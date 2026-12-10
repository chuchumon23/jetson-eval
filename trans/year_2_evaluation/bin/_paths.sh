# Resolve this export and the Jetson runtime shared with the original scripts.
export_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
runtime_root="$(cd -- "${export_root}/.." && pwd)"
default_root="$(cd -- "${runtime_root}/.." && pwd)"
export JETSON_DATA_ROOT="${JETSON_DATA_ROOT:-${default_root}/datasets}"
export JETSON_RESULT_ROOT="${JETSON_RESULT_ROOT:-${default_root}/results}"
export PYTHONPATH="${export_root}${PYTHONPATH:+:${PYTHONPATH}}"
