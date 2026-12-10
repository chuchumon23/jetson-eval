"""Query Jetson power mode and verify the selected profile before inference."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys


NVPMODEL = "/usr/sbin/nvpmodel"


class PowerModeError(RuntimeError):
    pass


def parse_power_mode(output: str) -> dict[str, str | int]:
    match = re.search(r"(?m)^NV Power Mode:[ \t]*([^\r\n]+)\r?\n[ \t]*(\d+)[ \t]*$", output)
    if not match:
        raise PowerModeError(f"Cannot read the active Jetson power mode: {output.strip()}")
    name = match.group(1).strip()
    return {"id": int(match.group(2)), "name": name,
            "label": name.removeprefix("MODE_"), "query": output.strip()}


def query_power_mode() -> dict[str, str | int]:
    try:
        result = subprocess.run([NVPMODEL, "-q"], capture_output=True, text=True,
                                check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        raise PowerModeError(f"Power mode query failed: {exc}") from exc
    return parse_power_mode(result.stdout)


def find_power_profile(watts: int, config: Path = Path("/etc/nvpmodel.conf")) -> dict[str, str | int]:
    text = config.read_text(encoding="utf-8")
    matches = list(re.finditer(
        rf"(?m)^[ \t]*<[ \t]*POWER_MODEL[ \t]+ID=(\d+)[ \t]+NAME=(?:MODE_)?{watts}W[ \t]*>", text
    ))
    if len(matches) != 1:
        raise PowerModeError(f"Expected one {watts}W power profile in {config}; found {len(matches)}")
    match = matches[0]
    body = re.split(r"(?m)^[ \t]*<", text[match.end():], maxsplit=1)[0]
    mask = re.search(r"(?m)^[ \t]*TPC_POWER_GATING\s+TPC_PG_MASK(?:_KNEXT)?\s+(\S+)", body)
    gpu_max = re.search(r"(?m)^[ \t]*GPU\s+MAX_FREQ\s+(\d+)", body)
    if not mask or not gpu_max:
        raise PowerModeError(f"Missing GPU settings for {watts}W in {config}")
    return {"id": int(match.group(1)), "label": f"{watts}W",
            "tpc_mask": int(mask.group(1), 0), "gpu_max_hz": int(gpu_max.group(1))}


def read_gpu_tpc_mask() -> int:
    for name in ("/sys/devices/platform/gpu.0/tpc_pg_mask",
                 "/sys/devices/platform/17000000.gpu/tpc_pg_mask",
                 "/sys/devices/gpu.0/tpc_pg_mask"):
        path = Path(name)
        if path.is_file():
            return int(path.read_text().strip(), 0)
    raise PowerModeError("Cannot verify the active GPU core configuration.")


def read_gpu_max_hz() -> int:
    for path in Path("/sys/class/devfreq").glob("*gpu*/max_freq"):
        return int(path.read_text().strip())
    raise PowerModeError("Cannot verify the GPU clock limit.")


def verify_gpu_profile(profile: dict[str, str | int]) -> None:
    if read_gpu_tpc_mask() != profile["tpc_mask"]:
        raise PowerModeError(
            f"{profile['label']} GPU core configuration is pending. Run 'sudo {NVPMODEL} "
            f"-m {profile['id']}' in a terminal and confirm its reboot prompt, then run the "
            "evaluation again. Evaluation was not started; automatic reboot is disabled."
        )
    if read_gpu_max_hz() != profile["gpu_max_hz"]:
        raise PowerModeError(f"{profile['label']} GPU clock limit is not active. Evaluation was not started.")


def ensure_power_mode(watts: int) -> dict[str, str | int]:
    profile = find_power_profile(watts)
    target_id, label = profile["id"], profile["label"]
    current = query_power_mode()
    if current["id"] == target_id and current["label"] == label:
        verify_gpu_profile(profile)
        print(f"[OK] power mode: {label} (ID {target_id}); GPU profile verified", flush=True)
        return current
    print(f"[INFO] power mode: {current['label']} -> {label} (ID {target_id})", flush=True)
    command = [NVPMODEL, "-m", str(target_id)]
    if os.geteuid() != 0:
        # Authenticate separately so the reboot answer can never become a password.
        auth = ["sudo", "-v"] if sys.stdin.isatty() else ["sudo", "-n", "-v"]
        try:
            subprocess.run(auth, check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            raise PowerModeError(
                f"{label} requires administrator authentication. Run from a terminal and enter "
                "the sudo password, or run 'sudo -v' before retrying. Evaluation was not started."
            ) from exc
        command = ["sudo", "-n", "--", *command]
    try:
        # Never authorize an automatic reboot. A reboot requirement stops evaluation.
        result = subprocess.run(command, input="no\n", capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise PowerModeError(f"{label} mode switch failed; evaluation was not started: {exc}") from exc
    output = (result.stdout + result.stderr).strip()
    if output:
        print(output, flush=True)
    if re.search(r"\breboot\s+(?:is\s+)?required\b", output, re.I):
        raise PowerModeError(
            f"{label} needs a reboot to take effect. Run 'sudo {NVPMODEL} -m {target_id}' "
            "in a terminal and confirm its reboot prompt, then run the evaluation again. "
            "Evaluation was not started; no reboot was requested."
        )
    if result.returncode or re.search(r"(?m)^NVPM\s+ERROR:", output):
        raise PowerModeError(f"{label} mode switch failed; evaluation was not started.")
    active = query_power_mode()
    if active["id"] != target_id or active["label"] != label:
        raise PowerModeError(f"{label} verification failed: active mode is {active['label']}. Evaluation was not started.")
    verify_gpu_profile(profile)
    print(f"[OK] power mode verified: {label} (ID {target_id}); GPU profile verified", flush=True)
    return active


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensure-watts", type=int, choices=(30, 50))
    args = parser.parse_args()
    try:
        if args.ensure_watts is not None:
            ensure_power_mode(args.ensure_watts)
        else:
            print(json.dumps(query_power_mode(), ensure_ascii=False))
        return 0
    except (OSError, PowerModeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
