"""Check FLOP accounting and reject incomplete Nsight Compute measurements."""

import csv
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apps.detection_eval.parse_ncu_csv import (
    attach_tensor_range, parse, parse_tensor_range, read_clean_profile,
    TENSOR_METRIC, TENSOR_COMPONENTS,
)
from apps.detection_eval.collect_ncu import (
    CollectionError, compatible_resume, merge_rows, validate_chunk, valid_prefix,
)
from apps.detection_eval.tensor_range import TensorCollectionError, collect_tensor_range, recover


METRICS = [
    "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
    TENSOR_METRIC,
]


def records(rows):
    stream = io.StringIO()
    writer = csv.writer(stream, quoting=csv.QUOTE_ALL)
    writer.writerow(["ID", "Process ID", "Context", "Metric Name", "Metric Unit", "Metric Value"])
    writer.writerows(rows)
    return stream.getvalue()


class CounterTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            [kernel_id, 42, 1, metric, "inst", value]
            for kernel_id in (0, 1)
            for metric, value in zip(METRICS, (10, 20, 30, 0))
        ]

    def parse_rows(self, rows):
        with patch.object(Path, "read_text", return_value=records(rows)):
            return parse(Path("synthetic.csv"))

    def test_add_multiply_fma_are_counted_once(self):
        report = self.parse_rows(self.rows)
        self.assertEqual(report["kernel_actions"], 2)
        self.assertEqual(report["scalar_fp32_flop"], 180)
        self.assertEqual(report["total_floating_point_operations"], 180)

    def test_tensor_counts_are_separate(self):
        self.rows[-1][-1] = 512
        report = self.parse_rows(self.rows)
        self.assertEqual(report["scalar_fp32_flop"], 180)
        self.assertEqual(report["tensor_fp16_bf16_tf32_to_fp32_flop"], 512)

    def test_missing_counter_is_rejected(self):
        with self.assertRaises(ValueError):
            self.parse_rows(self.rows[:-2] + [self.rows[-1]])

    def test_unavailable_tensor_keeps_valid_fp32(self):
        self.rows[-1][-1] = "n/a"
        report = self.parse_rows(self.rows)
        self.assertEqual(report["scalar_fp32_flop"], 180)
        self.assertIsNone(report["tensor_fp16_bf16_tf32_to_fp32_flop"])
        self.assertIsNone(report["total_floating_point_operations"])
        self.assertEqual(report["tensor_counter_status"], "unavailable_or_partial")

    def test_unavailable_required_fp32_is_rejected(self):
        self.rows[0][-1] = "n/a"
        with self.assertRaises(ValueError):
            self.parse_rows(self.rows)

    def test_uncollected_tensor_is_unknown(self):
        report = self.parse_rows([row for row in self.rows if row[3] != TENSOR_METRIC])
        self.assertEqual(report["scalar_fp32_flop"], 180)
        self.assertIsNone(report["total_floating_point_operations"])

    def test_orin_tensor_components_are_counted_separately(self):
        rows = [row for row in self.rows if row[3] != TENSOR_METRIC]
        rows += [
            [kernel_id, 42, 1, metric, "op", value]
            for kernel_id in (0, 1)
            for metric, value in zip(TENSOR_COMPONENTS.values(), (100, 200, 300))
        ]
        report = self.parse_rows(rows)
        self.assertEqual(report["scalar_fp32_flop"], 180)
        self.assertEqual(report["tensor_flop_by_type"], {"fp16": 200, "bf16": 400, "tf32": 600})
        self.assertEqual(report["total_floating_point_operations"], 1380)
        self.assertEqual(report["tensor_counter_status"], "complete")

    def test_duplicate_counter_is_rejected(self):
        with self.assertRaises(ValueError):
            self.parse_rows(self.rows + [self.rows[0]])

    def test_profiler_error_is_rejected(self):
        raw = records(self.rows) + "==ERROR== Failed to profile a kernel\n"
        with patch.object(Path, "read_text", return_value=raw), self.assertRaises(ValueError):
            parse(Path("failed.csv"))

    def test_clean_timing_log(self):
        raw = '[INFO] warm-up\n{\n "mode": "ncu_profile", "status": "ok", "model_timing": {"mean_ms": 60.0}\n}\n'
        with patch.object(Path, "read_text", return_value=raw):
            self.assertEqual(read_clean_profile(Path("clean.log"))["model_timing"]["mean_ms"], 60.0)


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"Process ID": "42", "Context": "1", "ID": str(index),
             "Kernel Name": f"kernel_{index}", "Block Size": "(32, 1, 1)",
             "Grid Size": "(8, 1, 1)", "Metric Name": "launch__grid_size", "Metric Value": "8"}
            for index in range(4)
        ]
        self.inventory = [[row] for row in self.rows]

    def test_out_of_order_chunks_merge_in_launch_order(self):
        merged = merge_rows(self.inventory, [(2, 2, self.rows[2:]), (0, 2, self.rows[:2])])
        self.assertEqual([row["ID"] for row in merged], ["0", "1", "2", "3"])
        self.assertEqual([row["Kernel Name"] for row in merged], [f"kernel_{i}" for i in range(4)])

    def test_missing_kernel_is_rejected(self):
        with self.assertRaises(CollectionError):
            merge_rows(self.inventory, [(0, 2, self.rows[:2])])

    def test_duplicate_coverage_is_rejected(self):
        with self.assertRaises(CollectionError):
            merge_rows(self.inventory, [(0, 4, self.rows), (0, 1, self.rows[:1])])

    def test_changed_grid_is_rejected(self):
        changed = self.rows[0].copy()
        changed["Grid Size"] = "(16, 1, 1)"
        with self.assertRaises(CollectionError):
            validate_chunk(self.inventory, [changed], 0, 1)

    def test_reordered_kernels_are_rejected(self):
        with self.assertRaises(CollectionError):
            validate_chunk(self.inventory, list(reversed(self.rows)), 0, 4)

    def test_distinct_raw_kernel_symbols_with_identical_grids_are_rejected(self):
        expected = self.rows[0].copy()
        expected["Kernel Name"] = "_ZN4cumm11conv_kernelINS_10ParamsFp32EEEvT_"
        different = expected.copy()
        different["Kernel Name"] = "_ZN4cumm11conv_kernelINS_10ParamsFp16EEEvT_"
        with self.assertRaises(CollectionError):
            validate_chunk([[expected]], [different], 0, 1)

    def test_recovery_stops_at_first_invalid_value(self):
        rows = [row.copy() for row in self.rows]
        rows[2]["Metric Value"] = "nan"
        recovered = valid_prefix(rows, self.inventory, ["launch__grid_size"])
        self.assertEqual([row["ID"] for row in recovered], ["0", "1"])

    def test_recovery_stops_at_changed_shape(self):
        rows = [row.copy() for row in self.rows]
        rows[1]["Grid Size"] = "(16, 1, 1)"
        recovered = valid_prefix(rows, self.inventory, ["launch__grid_size"])
        self.assertEqual([row["ID"] for row in recovered], ["0"])

    def test_recovery_stops_at_missing_counter(self):
        rows = [row.copy() for row in self.rows]
        rows[1]["Metric Name"] = "wrong_metric"
        recovered = valid_prefix(rows, self.inventory, ["launch__grid_size"])
        self.assertEqual([row["ID"] for row in recovered], ["0"])

    def test_counters_without_the_fixed_plan_are_not_reused(self):
        args = SimpleNamespace(resume_run=Path("old_run"), run_root=Path("new_run"), dataset="119")
        profiles = [{"profile_plan_sha256": None}, {"profile_plan_sha256": "fixed-plan"}]
        with patch.object(Path, "is_file", return_value=True), patch(
            "apps.detection_eval.collect_ncu.read_clean_profile", side_effect=profiles
        ), patch("builtins.print"):
            self.assertIsNone(compatible_resume(args))


class TensorRangeTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            [0, 42, 1, metric, "op", value]
            for metric, value in zip(TENSOR_COMPONENTS.values(), (0, 0, 400))
        ]

    def parse_range(self, rows):
        with patch.object(Path, "read_text", return_value=records(rows)):
            return parse_tensor_range(Path("model_range.csv"))

    def test_three_tensor_counters_cover_one_range(self):
        result = self.parse_range(self.rows)
        self.assertTrue(result["complete"])
        self.assertEqual(result["tensor_flop_by_type"]["tf32"], 400)
        self.assertEqual(result["range_actions"], 1)

    def test_tf32_only_does_not_assume_other_types_are_zero(self):
        result = self.parse_range(self.rows[-1:])
        self.assertFalse(result["complete"])
        self.assertIsNone(result["tensor_flop_by_type"]["fp16"])
        self.assertEqual(result["tensor_flop_by_type"]["tf32"], 400)

    def test_unavailable_tf32_is_rejected(self):
        self.rows[-1][-1] = "n/a"
        with self.assertRaises(ValueError):
            self.parse_range(self.rows)

    def test_duplicate_metric_is_rejected(self):
        with self.assertRaises(ValueError):
            self.parse_range(self.rows + [self.rows[-1]])

    def test_multiple_range_ids_are_rejected(self):
        self.rows[-1][0] = 1
        with self.assertRaises(ValueError):
            self.parse_range(self.rows)

    def test_profiler_error_is_rejected(self):
        with patch.object(Path, "read_text", return_value=records(self.rows) + "==ERROR== LaunchFailed"), self.assertRaises(ValueError):
            parse_tensor_range(Path("model_range.csv"))

    def test_attachment_keeps_scalar_and_counts_tensor_once(self):
        report = {"scalar_fp16_flop": 0, "scalar_fp32_flop": 100,
                  "scalar_fp64_flop": 0, "clean_model_wall_ms": 1.0}
        attach_tensor_range(report, self.parse_range(self.rows))
        self.assertEqual(report["scalar_fp32_flop"], 100)
        self.assertEqual(report["total_floating_point_operations"], 500)
        self.assertAlmostEqual(report["achieved_model_wall_tflops"], 5e-7)
        self.assertAlmostEqual(report["achieved_tf32_tensor_model_tflops"], 4e-7)

    def test_partial_range_does_not_publish_a_complete_total(self):
        report = {"scalar_fp16_flop": 0, "scalar_fp32_flop": 100,
                  "scalar_fp64_flop": 0, "clean_model_wall_ms": 1.0}
        attach_tensor_range(report, self.parse_range(self.rows[-1:]))
        self.assertIsNone(report["total_floating_point_operations"])
        self.assertIsNone(report["achieved_model_wall_tflops"])
        self.assertAlmostEqual(report["achieved_tf32_tensor_model_tflops"], 4e-7)


class TensorCollectionTests(unittest.TestCase):
    def run_collection(self, returncode):
        from hashlib import sha256
        import json

        with tempfile.TemporaryDirectory(prefix="tf32_collection_test_") as task_dir:
            root = Path(task_dir)
            plan = root / "plan.json"
            plan.write_text("fixed plan")
            reference = {
                "mode": "ncu_profile", "status": "ok", "dataset": "119",
                "frame_index": 100, "frame_id": "003937", "points": 141347,
                "precision": "fp32", "profile_range": "centerpoint_model",
                "profile_plan_sha256": sha256(plan.read_bytes()).hexdigest(),
                "spconv_algorithms_locked": True, "profile_repeats": 1,
                "allow_tf32_matmul": False, "allow_tf32_cudnn": True,
            }
            clean = root / "clean.log"
            clean.write_text(json.dumps(reference))

            def profiler(command, **kwargs):
                (root / "119_tensor_range_tf32.csv").write_text(records([
                    [0, 42, 1, TENSOR_COMPONENTS["tf32"], "op", 400],
                ]))
                kwargs["stdout"].write(json.dumps(reference))
                return SimpleNamespace(returncode=returncode)

            with patch("apps.detection_eval.tensor_range.subprocess.run", side_effect=profiler) as counter, patch("builtins.print"):
                if returncode:
                    with self.assertRaises(TensorCollectionError):
                        collect_tensor_range("119", root, Path("ncu"), plan, clean)
                else:
                    result = collect_tensor_range("119", root, Path("ncu"), plan, clean)
                    self.assertEqual(result["tensor_flop_by_type"]["tf32"], 400)
                    self.assertIsNone(result["tensor_flop_by_type"]["fp16"])
                self.assertEqual(counter.call_count, 1)
                command = counter.call_args.args[0]
                self.assertIn("60s", command)
                self.assertEqual(command[command.index("--metrics") + 1], TENSOR_COMPONENTS["tf32"])
                self.assertEqual(command[command.index("--replay-mode") + 1], "app-range")

    def test_tf32_uses_one_range_without_an_all_format_attempt(self):
        self.run_collection(0)

    def test_tf32_timeout_stops_without_repeated_collection(self):
        self.run_collection(124)


class RecoveryTests(unittest.TestCase):
    def run_recovery(self, fail=False):
        with tempfile.TemporaryDirectory(prefix="tensor_range_test_") as task_dir:
            source = Path(task_dir) / "reference"
            source.mkdir()
            source_report = {
                "scalar_fp16_flop": 0, "scalar_fp32_flop": 100, "scalar_fp64_flop": 0,
                "clean_model_wall_ms": 1.0, "frame_index": 100,
            }
            original = __import__("json").dumps(source_report)
            (source / "119_tflops.json").write_text(original)
            (source / "119_coverage.json").write_text('{"expected_model_kernels":1}')
            (source / "119_clean.log").write_text("[INFO] Nsight warm-up: 50 frames\n")
            scalar_rows = [
                [0, 42, 1, metric, "inst", count]
                for metric, count in zip(METRICS[:3], (100, 0, 0))
            ]
            (source / "119_ncu.csv").write_text(records(scalar_rows))
            args = SimpleNamespace(source_run=source, datasets=["119"], ncu=Path("ncu"), timeout=90)
            tensor = {"tensor_flop_by_type": {"fp16": 0, "bf16": 0, "tf32": 400}}
            with patch("apps.detection_eval.tensor_range.collect_tensor_range") as counter, patch("builtins.print"):
                if fail:
                    counter.side_effect = TensorCollectionError("simulated failed counter")
                else:
                    counter.return_value = tensor
                status = recover(args)
            self.assertEqual((source / "119_tflops.json").read_text(), original)
            output = next(Path(task_dir).glob("tensor_recovery_*"))
            if fail:
                self.assertEqual(status, 1)
                self.assertFalse((output / "119_tflops.json").exists())
            else:
                self.assertEqual(status, 0)
                result = __import__("json").loads((output / "119_tflops.json").read_text())
                self.assertFalse(result["fp32_remeasured"])
                self.assertEqual(result["scalar_fp32_flop"], 100)
                self.assertEqual(result["tensor_flop_by_type"]["tf32"], 400)
                self.assertAlmostEqual(result["achieved_model_wall_tflops"], 5e-7)

    def test_success_writes_new_report_and_preserves_original_fp32(self):
        self.run_recovery()

    def test_failed_tensor_does_not_publish_success_or_overwrite_fp32(self):
        self.run_recovery(fail=True)


if __name__ == "__main__":
    unittest.main()
