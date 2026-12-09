"""Verify clock-only low-power setup without touching real system clock controls."""

from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apps.common import low_power as low


class LowPowerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.policies = []
        for name, minimum, maximum, available, target in (
            ("gpu", 306000000, 816000000, "306000000 408000000 510000000 612000000 816000000", low.GPU_MAX_HZ),
            ("policy0", 729600, 1497600, "499200 729600 960000 1190400 1497600", low.CPU_MAX_KHZ),
        ):
            folder = self.root / name
            folder.mkdir()
            for filename, value in (("min", minimum), ("max", maximum), ("available", available)):
                (folder / filename).write_text(str(value))
            self.policies.append(low.ClockPolicy(name, folder / "min", folder / "max", folder / "available", target))
        self.gpu, self.cpu = self.policies
        self.base = {"id": 3, "name": "MODE_50W", "label": "50W", "query": "NV Power Mode: MODE_50W\n3"}
        for name, value in (("discover_clock_policies", self.policies), ("query_power_mode", self.base),
                            ("read_gpu_tpc_mask", 0)):
            mock = patch.object(low, name, return_value=value)
            setattr(self, name, mock.start())
            self.addCleanup(mock.stop)
        root = patch.object(low.os, "geteuid", return_value=0)
        self.uid = root.start()
        self.addCleanup(root.stop)

    def write(self, path, value):
        for policy in self.policies:
            if path == policy.maximum and int(policy.minimum.read_text()) > value:
                raise ValueError("max below min")
            if path == policy.minimum and value > int(policy.maximum.read_text()):
                raise ValueError("min above max")
        path.write_text(str(value))

    def test_applies_only_clock_limits_and_retains_base_mode_and_gpu_cores(self):
        with patch.object(low, "write_frequency", side_effect=self.write) as write, \
             patch.object(low.subprocess, "run") as commands, redirect_stdout(io.StringIO()):
            result = low.ensure_low_power()
        self.assertEqual(result["limits"]["gpu_max_hz"], 510000000)
        self.assertEqual(result["limits"]["cpu_max_khz"], {"policy0": 1190400})
        self.assertEqual(result["limits"]["gpu_tpc_mask"], 0)
        self.assertEqual(result["nvpmodel"], self.base)
        self.assertEqual(write.call_count, 2)
        commands.assert_not_called()

    def test_pinned_minimum_is_lowered_before_maximum(self):
        self.gpu.minimum.write_text("816000000")
        self.cpu.minimum.write_text("1497600")
        with patch.object(low, "write_frequency", side_effect=self.write) as write, redirect_stdout(io.StringIO()):
            low.ensure_low_power()
        self.assertEqual([call.args[0] for call in write.call_args_list],
                         [self.gpu.minimum, self.gpu.maximum, self.cpu.minimum, self.cpu.maximum])

    def test_existing_stricter_limits_are_not_increased(self):
        self.gpu.maximum.write_text("306000000")
        self.cpu.minimum.write_text("499200")
        self.cpu.maximum.write_text("499200")
        self.uid.return_value = 1000
        with patch.object(low, "write_frequency") as write, \
             patch.object(low.subprocess, "run") as commands, redirect_stdout(io.StringIO()):
            result = low.ensure_low_power()
        write.assert_not_called()
        commands.assert_not_called()
        self.assertEqual(result["limits"]["cpu_max_khz"]["policy0"], 499200)

    def test_no_supported_frequency_fails_before_writes(self):
        self.gpu.available.write_text("612000000 816000000")
        with patch.object(low, "write_frequency") as write:
            with self.assertRaisesRegex(low.PowerModeError, "No supported"):
                low.ensure_low_power()
        write.assert_not_called()

    def test_no_authentication_fails_before_clock_changes(self):
        self.uid.return_value = 1000
        with patch.object(low.sys.stdin, "isatty", return_value=False), \
             patch.object(low.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "sudo")) as run, \
             patch.object(low, "write_frequency") as write:
            with self.assertRaisesRegex(low.PowerModeError, "sudo authentication"):
                low.ensure_low_power()
        write.assert_not_called()
        self.assertEqual(run.call_args.args[0], ["sudo", "-n", "-v"])

    def test_partial_write_failure_restores_original_limits(self):
        failed = False
        def write(path, value):
            nonlocal failed
            if path == self.cpu.maximum and value == low.CPU_MAX_KHZ and not failed:
                failed = True
                raise OSError("denied")
            self.write(path, value)
        with patch.object(low, "write_frequency", side_effect=write):
            with self.assertRaisesRegex(low.PowerModeError, "setup failed"):
                low.ensure_low_power()
        self.assertEqual(self.gpu.maximum.read_text(), "816000000")
        self.assertEqual(self.cpu.maximum.read_text(), "1497600")

    def test_ignored_clock_write_cannot_claim_success(self):
        def write(path, value):
            if path != self.gpu.maximum or value != low.GPU_MAX_HZ:
                self.write(path, value)
        with patch.object(low, "write_frequency", side_effect=write):
            with self.assertRaisesRegex(low.PowerModeError, "not active"):
                low.ensure_low_power()
        self.assertEqual(self.cpu.maximum.read_text(), "1497600")

    def test_changed_gpu_core_mask_is_rejected_and_clock_limits_restored(self):
        self.read_gpu_tpc_mask.side_effect = [0, 240]
        with patch.object(low, "write_frequency", side_effect=self.write):
            with self.assertRaisesRegex(low.PowerModeError, "GPU core configuration changed"):
                low.ensure_low_power()
        self.assertEqual(self.gpu.maximum.read_text(), "816000000")

    def test_custom_environment_flag_requires_actual_low_clock_limits(self):
        # Use the value exported by the shell launcher, independent of the
        # implementation constant, to exercise the actual startup contract.
        with patch.dict(os.environ, {"JETSON_EVAL_POWER_POLICY": "custom_low_power"}):
            with self.assertRaisesRegex(low.PowerModeError, "not active"):
                low.evaluation_power_report()

    def test_actual_clock_limits_and_original_nvpmodel_name_are_reported(self):
        with patch.object(low, "write_frequency", side_effect=self.write), redirect_stdout(io.StringIO()):
            low.ensure_low_power()
        with patch.dict(os.environ, {"JETSON_EVAL_POWER_POLICY": "custom_low_power"}):
            result = low.evaluation_power_report()
        self.assertEqual(result["label"], "사용자 저전력")
        self.assertEqual(result["base_label"], "50W")
        self.assertEqual(result["name"], "MODE_50W")
        self.assertIn("510MHz", low.describe_power(result))
        self.assertIn("1190.4MHz", low.describe_power(result))
        self.assertNotIn("30W", low.describe_power(result))

    def test_without_policy_flag_native_mode_is_preserved(self):
        with patch.dict(os.environ, {low.POLICY_ENV: ""}):
            result = low.evaluation_power_report()
        self.assertEqual(result["label"], "50W")
        self.assertEqual(result["limits"]["gpu_max_hz"], 816000000)

    def test_privileged_write_is_only_numeric_input_to_tee(self):
        self.uid.return_value = 1000
        path = Path("/sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq")
        with patch.object(low.subprocess, "run") as run:
            low.write_frequency(path, 729600)
        self.assertEqual(run.call_args.args[0], ["sudo", "-n", "--", "/usr/bin/tee", "--", str(path.resolve())])
        self.assertEqual(run.call_args.kwargs["input"], "729600\n")

    def test_arbitrary_files_and_invalid_values_are_rejected(self):
        with patch.object(low.subprocess, "run") as run:
            for path, value in ((Path("/tmp/max_freq"), 306000000),
                                (Path("/sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq"), 0)):
                with self.subTest(path=path, value=value), self.assertRaises(low.PowerModeError):
                    low.write_frequency(path, value)
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
