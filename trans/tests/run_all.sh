#!/usr/bin/env bash
set -euo pipefail
test_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHONDONTWRITEBYTECODE=1 python3 "${test_root}/test_power_mode.py"
PYTHONDONTWRITEBYTECODE=1 python3 "${test_root}/test_low_power.py"
python3 "${test_root}/smoke_01_road_db.py"
python3 "${test_root}/smoke_02_label_playback.py"
python3 "${test_root}/smoke_03_centerpoint.py"
echo "[OK] all non-GUI export smoke tests passed"

