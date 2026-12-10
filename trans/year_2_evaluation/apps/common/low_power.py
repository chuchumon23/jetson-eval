"""Reboot-free frequency caps for the CenterPoint evaluation process."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys

from apps.common.power import PowerModeError, query_power_mode, read_gpu_tpc_mask


GPU_MAX_HZ = 510000000
CPU_MAX_KHZ = 1190400
POLICY_ENV = "JETSON_EVAL_POWER_POLICY"
POLICY_NAME = "custom_low_power"


@dataclass(frozen=True)
class ClockPolicy:
    name: str
    minimum: Path
    maximum: Path
    available: Path
    target: int


def discover_clock_policies() -> list[ClockPolicy]:
    gpu_paths = list(Path("/sys/class/devfreq").glob("*gpu*"))
    if len(gpu_paths) != 1:
        raise PowerModeError("Expected one Jetson GPU frequency policy.")
    gpu = gpu_paths[0]
    policies = [ClockPolicy("gpu", gpu / "min_freq", gpu / "max_freq",
                            gpu / "available_frequencies", GPU_MAX_HZ)]
    for cpu in sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*")):
        if not (cpu / "affected_cpus").read_text().strip():
            continue
        policies.append(ClockPolicy(cpu.name, cpu / "scaling_min_freq", cpu / "scaling_max_freq",
                                    cpu / "scaling_available_frequencies", CPU_MAX_KHZ))
    if len(policies) < 2:
        raise PowerModeError("Cannot find active CPU frequency policies.")
    return policies


def clock_snapshot(policies: list[ClockPolicy]) -> dict:
    values = {policy.name: int(policy.maximum.read_text().strip()) for policy in policies}
    return {"gpu_max_hz": values.pop("gpu"), "cpu_max_khz": values,
            "gpu_tpc_mask": read_gpu_tpc_mask()}


def verify_low_power_limits(snapshot: dict) -> None:
    cpu = snapshot["cpu_max_khz"]
    if not 0 < snapshot["gpu_max_hz"] <= GPU_MAX_HZ or not cpu or any(
        not 0 < value <= CPU_MAX_KHZ for value in cpu.values()
    ):
        raise PowerModeError(
            "Custom low-power clock limits are not active. Evaluation was not started."
        )


def frequency_changes(policies: list[ClockPolicy]) -> list[tuple[Path, int, int]]:
    changes = []
    for policy in policies:
        minimum = int(policy.minimum.read_text().strip())
        maximum = int(policy.maximum.read_text().strip())
        choices = [int(value) for value in policy.available.read_text().split()
                   if 0 < int(value) <= min(maximum, policy.target)]
        if not choices:
            raise PowerModeError(f"No supported low-power frequency for {policy.name}.")
        target = max(choices)
        # Lower a pinned minimum first. Never increase the existing maximum.
        if minimum > target:
            changes.append((policy.minimum, minimum, target))
        if maximum != target:
            changes.append((policy.maximum, maximum, target))
    return changes


def write_frequency(path: Path, value: int) -> None:
    resolved = path.resolve()
    if not str(resolved).startswith(("/sys/devices/system/cpu/cpufreq/", "/sys/devices/platform/")) or resolved.name not in {
        "min_freq", "max_freq", "scaling_min_freq", "scaling_max_freq"
    } or value <= 0:
        raise PowerModeError("Refusing an invalid frequency control path or value.")
    command = ["/usr/bin/tee", "--", str(resolved)]
    if os.geteuid() != 0:
        command = ["sudo", "-n", "--", *command]
    subprocess.run(command, input=f"{value}\n", capture_output=True, text=True, check=True, timeout=10)


def ensure_low_power() -> dict:
    base_mode = query_power_mode()
    policies = discover_clock_policies()
    before = clock_snapshot(policies)
    changes = frequency_changes(policies)
    if changes and os.geteuid() != 0:
        auth = ["sudo", "-v"] if sys.stdin.isatty() else ["sudo", "-n", "-v"]
        try:
            subprocess.run(auth, check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            raise PowerModeError(
                "Custom low-power limits require sudo authentication. Run from a terminal "
                "and enter the sudo password, or run 'sudo -v' first. Evaluation was not started."
            ) from exc
    applied = []
    try:
        for path, old, new in changes:
            applied.append((path, old))
            write_frequency(path, new)
        after = clock_snapshot(policies)
        verify_low_power_limits(after)
        if after["gpu_tpc_mask"] != before["gpu_tpc_mask"]:
            raise PowerModeError("GPU core configuration changed while applying clock limits.")
    except (OSError, ValueError, subprocess.SubprocessError, PowerModeError) as exc:
        for path, old in reversed(applied):
            try:
                write_frequency(path, old)
            except (OSError, subprocess.SubprocessError, PowerModeError) as restore_error:
                print(f"[ERROR] Could not restore {path}: {restore_error}", file=sys.stderr)
        raise PowerModeError(f"Low-power setup failed; evaluation was not started: {exc}") from exc
    report = {"policy": POLICY_NAME, "label": "-", "limits": after,
              "previous_limits": before, "nvpmodel": base_mode}
    print(f""
          f"", flush=True)
    return report


def evaluation_power_report() -> dict:
    base = query_power_mode()
    snapshot = clock_snapshot(discover_clock_policies())
    report = {**base, "base_label": base["label"], "limits": snapshot, "policy": "nvpmodel"}
    if os.environ.get(POLICY_ENV) == POLICY_NAME:
        verify_low_power_limits(snapshot)
        report.update(label="사용자 저전력", policy=POLICY_NAME)
    return report


def describe_power(report: dict) -> str:
    if report.get("policy") != POLICY_NAME:
        return str(report["label"])
    limits = report["limits"]
    return (f"{report['label']} · GPU ≤{limits['gpu_max_hz'] / 1e6:g}MHz · "
            f"CPU ≤{max(limits['cpu_max_khz'].values()) / 1000:g}MHz")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    try:
        report = ensure_low_power() if args.apply else evaluation_power_report()
        console_report = report
        if args.apply:
            # Console aliases leave the internal policy identifier and the
            # recorded frequency-limit schema available to their consumers.
            console_report = {**report, "policy": "-"}
            console_report["-"] = console_report.pop("limits")
        print(json.dumps(console_report, ensure_ascii=False), flush=True)
        return 0
    except (OSError, ValueError, PowerModeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
