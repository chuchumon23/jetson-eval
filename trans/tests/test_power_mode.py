"""Protect power selection, privilege boundaries, and fail-closed evaluation startup."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TRANS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRANS))
from apps.common import power


MAXN = power.parse_power_mode("NV Power Mode: MAXN\n0\n")
W30 = power.parse_power_mode("NV Power Mode: MODE_30W\n2\n")
PROFILE30 = {"id": 2, "label": "30W", "tpc_mask": 240, "gpu_max_hz": 612000000}


class PowerModeTests(unittest.TestCase):
    def setUp(self):
        tpc = patch.object(power, "read_gpu_tpc_mask", return_value=240)
        clock = patch.object(power, "read_gpu_max_hz", return_value=612000000)
        self.tpc = tpc.start()
        self.clock = clock.start()
        self.addCleanup(tpc.stop)
        self.addCleanup(clock.stop)

    def test_query_labels_keep_actual_mode(self):
        self.assertEqual(MAXN["label"], "MAXN")
        self.assertEqual(W30["label"], "30W")
        self.assertEqual(W30["id"], 2)
        with self.assertRaises(power.PowerModeError):
            power.parse_power_mode("NVPM ERROR: query failed")

    def test_find_30w_id_uses_installed_config_and_ignores_comments(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "nvpmodel.conf"
            config.write_text("# < POWER_MODEL ID=2 NAME=MODE_30W >\n"
                              "< POWER_MODEL ID=0 NAME=MAXN >\n"
                              "< POWER_MODEL ID=7 NAME=MODE_30W >\n"
                              "TPC_POWER_GATING TPC_PG_MASK 240\nGPU MAX_FREQ 612000000\n")
            self.assertEqual(power.find_power_profile(30, config)["id"], 7)

    def test_missing_or_ambiguous_profile_is_rejected(self):
        for text in ("< POWER_MODEL ID=0 NAME=MAXN >\n",
                     "< POWER_MODEL ID=2 NAME=30W >\n< POWER_MODEL ID=7 NAME=MODE_30W >\n"):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as directory:
                config = Path(directory) / "nvpmodel.conf"
                config.write_text(text)
                with self.assertRaises(power.PowerModeError):
                    power.find_power_profile(30, config)["id"]

    def test_already_30w_does_not_authenticate_or_change_hardware(self):
        with patch.object(power, "find_power_profile", return_value=PROFILE30), \
             patch.object(power, "query_power_mode", return_value=W30), \
             patch.object(power.subprocess, "run") as run, redirect_stdout(io.StringIO()):
            self.assertEqual(power.ensure_power_mode(30), W30)
            run.assert_not_called()

    def test_nonroot_switch_authenticates_only_power_command_and_verifies_result(self):
        with patch.object(power, "find_power_profile", return_value=PROFILE30), \
             patch.object(power, "query_power_mode", side_effect=[MAXN, W30]) as query, \
             patch.object(power.os, "geteuid", return_value=1000), \
             patch.object(power.sys.stdin, "isatty", return_value=True), \
             patch.object(power.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")) as run, \
             redirect_stdout(io.StringIO()):
            self.assertEqual(power.ensure_power_mode(30), W30)
            self.assertEqual(query.call_count, 2)
            self.assertEqual(run.call_args_list[0].args[0], ["sudo", "-v"])
            self.assertEqual(run.call_args_list[1].args[0], ["sudo", "-n", "--", power.NVPMODEL, "-m", "2"])
            self.assertEqual(run.call_args_list[1].kwargs["input"], "no\n")

    def test_noninteractive_authentication_failure_stops_before_switch(self):
        with patch.object(power, "find_power_profile", return_value=PROFILE30), \
             patch.object(power, "query_power_mode", return_value=MAXN), \
             patch.object(power.os, "geteuid", return_value=1000), \
             patch.object(power.sys.stdin, "isatty", return_value=False), \
             patch.object(power.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "sudo")) as run, \
             redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(power.PowerModeError, "administrator authentication"):
                power.ensure_power_mode(30)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0], ["sudo", "-n", "-v"])

    def test_root_switch_never_requests_reboot(self):
        with patch.object(power, "find_power_profile", return_value=PROFILE30), \
             patch.object(power, "query_power_mode", side_effect=[MAXN, W30]), \
             patch.object(power.os, "geteuid", return_value=0), \
             patch.object(power.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")) as run, \
             redirect_stdout(io.StringIO()):
            self.assertEqual(power.ensure_power_mode(30), W30)
            self.assertEqual(run.call_args.args[0], [power.NVPMODEL, "-m", "2"])
            self.assertEqual(run.call_args.kwargs["input"], "no\n")

    def test_reboot_requirement_stops_even_when_command_returns_zero(self):
        result = subprocess.CompletedProcess([], 0, "NVPM WARN: Reboot required for changing to this power mode: 2\n", "")
        with patch.object(power, "find_power_profile", return_value=PROFILE30), \
             patch.object(power, "query_power_mode", return_value=MAXN) as query, \
             patch.object(power.os, "geteuid", return_value=0), \
             patch.object(power.subprocess, "run", return_value=result) as run, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(power.PowerModeError, "needs a reboot"):
                power.ensure_power_mode(30)
            self.assertEqual(query.call_count, 1)
            self.assertNotIn("--force", run.call_args.args[0])

    def test_failed_command_and_partial_nvpm_error_are_rejected(self):
        for result in (subprocess.CompletedProcess([], 1, "", "failed"),
                       subprocess.CompletedProcess([], 0, "NVPM ERROR: clock write failed", "")):
            with self.subTest(result=result), \
                 patch.object(power, "find_power_profile", return_value=PROFILE30), \
                 patch.object(power, "query_power_mode", return_value=MAXN), \
                 patch.object(power.os, "geteuid", return_value=0), \
                 patch.object(power.subprocess, "run", return_value=result), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(power.PowerModeError, "switch failed"):
                    power.ensure_power_mode(30)

    def test_switch_cannot_succeed_if_query_still_reports_maxn(self):
        with patch.object(power, "find_power_profile", return_value=PROFILE30), \
             patch.object(power, "query_power_mode", return_value=MAXN), \
             patch.object(power.os, "geteuid", return_value=0), \
             patch.object(power.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")), \
             redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(power.PowerModeError, "verification failed"):
                power.ensure_power_mode(30)


    def test_pending_30w_mode_needs_reboot_even_if_query_already_reports_30w(self):
        self.tpc.return_value = 0
        with patch.object(power, "find_power_profile", return_value=PROFILE30), \
             patch.object(power, "query_power_mode", return_value=W30), \
             patch.object(power.subprocess, "run") as run, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(power.PowerModeError, "GPU core configuration is pending"):
                power.ensure_power_mode(30)
            run.assert_not_called()

    def test_30w_label_with_wrong_gpu_clock_is_rejected(self):
        self.clock.return_value = 816000000
        with patch.object(power, "find_power_profile", return_value=PROFILE30), \
             patch.object(power, "query_power_mode", return_value=W30), \
             patch.object(power.subprocess, "run") as run, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(power.PowerModeError, "GPU clock limit is not active"):
                power.ensure_power_mode(30)
            run.assert_not_called()


class LauncherTests(unittest.TestCase):
    def invoke(self, arguments, power_fails=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake_python = root / "python"
            fake_python.write_text(
                f"#!{sys.executable}\n"
                "import json,os,sys\n"
                "with open(os.environ['POWER_TEST_LOG'],'a') as log:\n"
                " log.write(json.dumps(sys.argv[1:])+'\\n')\n"
                "if '--apply' in sys.argv and os.environ.get('POWER_TEST_FAIL')=='1':\n"
                " raise SystemExit(7)\n"
            )
            fake_python.chmod(0o755)
            log = root / "calls.jsonl"
            env = dict(os.environ, JETSON_ML_PYTHON=str(fake_python),
                       ROS_SETUP_FILE=str(root / "missing_ros.bash"),
                       POWER_TEST_LOG=str(log), POWER_TEST_FAIL="1" if power_fails else "0")
            result = subprocess.run([str(TRANS / "bin/03_centerpoint_evaluation.sh"), *arguments],
                                    env=env, capture_output=True, text=True, timeout=10)
            return result, [json.loads(line) for line in log.read_text().splitlines()]

    def test_both_datasets_verify_power_before_starting_inference(self):
        for dataset in ("119", "125"):
            with self.subTest(dataset=dataset):
                result, calls = self.invoke([dataset])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(calls[0], ["-m", "apps.common.low_power", "--apply"])
                self.assertEqual(calls[1], [str(TRANS / "apps/detection_eval/main.py"), dataset])

    def test_failed_power_check_never_launches_inference(self):
        result, calls = self.invoke(["119", "--check"], power_fails=True)
        self.assertEqual(result.returncode, 7)
        self.assertEqual(len(calls), 1)

    def test_help_is_read_only_and_needs_no_administrator_authentication(self):
        result, calls = self.invoke(["125", "--help"])
        self.assertEqual(result.returncode, 0)
        self.assertEqual(calls, [[str(TRANS / "apps/detection_eval/main.py"), "125", "--help"]])


if __name__ == "__main__":
    unittest.main()
