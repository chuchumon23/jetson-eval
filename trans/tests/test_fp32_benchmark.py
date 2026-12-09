"""Protect arithmetic, precision evidence, and strict threshold reporting."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apps.fp32_benchmark.main import PlaybackTimeline, summarize, validate_fma_sass


class PrecisionTests(unittest.TestCase):
    def code(self, count=256, extra=""):
        lines = ["/*0000*/ HFMA2.MMA R0, -RZ, RZ, 0, 1;"]
        lines += [f"/*{16 * (i + 1):04x}*/ FFMA R1, R1, R2, R3;" for i in range(count)]
        lines.append(f"/*{16 * (count + 1):04x}*/ {extra or 'IADD3 R4, R4, 1, RZ'};")
        lines.append(f"/*{16 * (count + 2):04x}*/ BRA 0x10;")
        return "\n".join(lines)

    def test_full_fp32_loop_with_constant_setup(self):
        evidence = validate_fma_sass(self.code())
        self.assertEqual(evidence["counted_loop_ffma_instructions"], 256)
        self.assertTrue(evidence["counted_loop_uses_only_fp32_math"])

    def test_wrong_count_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_fma_sass(self.code(count=255))

    def test_tensor_math_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_fma_sass(self.code(extra="HMMA.16816 R1, R2, R3, R4"))

    def test_fp16_in_counted_loop_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_fma_sass(self.code(extra="HFMA2 R1, R1, R2, R3"))


class PlaybackTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0

    def timeline(self, timestamps=(0.1, 0.2, 0.3), duration=0.3):
        return PlaybackTimeline(timestamps, duration, clock=lambda: self.now)

    def test_delayed_ui_tick_reveals_all_recorded_points_up_to_that_time(self):
        playback = self.timeline((0.1, 0.21, 0.33, 0.55), 0.6)
        playback.play()
        self.now = 0.4
        position, count, finished = playback.tick()
        self.assertAlmostEqual(position, 0.4)
        self.assertEqual(count, 3)
        self.assertFalse(finished)

    def test_pause_excludes_paused_wall_time_and_resume_keeps_position(self):
        playback = self.timeline()
        playback.play()
        self.now = 0.15
        playback.pause()
        self.now = 20.0
        position, count, finished = playback.tick()
        self.assertAlmostEqual(position, 0.15)
        self.assertEqual(count, 1)
        self.assertFalse(finished)
        playback.play()
        self.now = 20.05
        position, count, _ = playback.tick()
        self.assertAlmostEqual(position, 0.2)
        self.assertEqual(count, 2)

    def test_completion_clamps_at_recorded_end_and_restart_returns_to_zero(self):
        playback = self.timeline()
        playback.play()
        self.now = 5
        self.assertEqual(playback.tick(), (0.3, 3, True))
        self.assertFalse(playback.running)
        playback.restart()
        self.assertEqual(playback.tick(), (0.0, 0, False))
        self.assertTrue(playback.running)

    def test_duration_cannot_cut_off_the_last_saved_sample(self):
        playback = self.timeline(duration=0.2)
        playback.play()
        self.now = 0.25
        self.assertEqual(playback.tick()[1:], (2, False))
        self.now = 0.3
        self.assertEqual(playback.tick(), (0.3, 3, True))

    def test_invalid_recording_times_are_rejected(self):
        for timestamps, duration in (((0.2, 0.1), 0.3), ((float('nan'),), 0.3), ((0.1,), -1)):
            with self.subTest(timestamps=timestamps, duration=duration), self.assertRaises(ValueError):
                self.timeline(timestamps, duration)


class ReportingTests(unittest.TestCase):
    def sample(self, phase, ops, ms):
        return {"phase": phase, "operations_per_launch": ops, "repeats": 1,
                "gpu_ms": ms, "tflops": ops / ms / 1e9}

    def test_average_is_total_work_over_total_time(self):
        rows = [self.sample("fma", 1e12, 200), self.sample("fma", 1e12, 400)]
        result = summarize(rows, {"fma": {"passed": True}}, "complete")["fma"]
        self.assertAlmostEqual(result["aggregate_tflops"], 2e12 / 0.6 / 1e12)
        self.assertEqual(result["best_tflops"], 5)
        self.assertFalse(result["best_reaches_5_32"])

    def test_report_contains_only_fma(self):
        result = summarize([self.sample("fma", 5e12, 1000)],
                           {"fma": {"passed": True}}, "complete")
        self.assertEqual(set(result), {"fma"})
        self.assertEqual(result["fma"]["best_tflops"], 5)

    def test_variable_work_windows_use_measured_total_operations(self):
        rows = [
            {"phase": "fma", "operations": 5e11, "gpu_ms": 100, "tflops": 5},
            {"phase": "fma", "operations": 3e11, "gpu_ms": 150, "tflops": 2},
        ]
        result = summarize(rows, {"fma": {"passed": True}}, "complete")["fma"]
        self.assertAlmostEqual(result["aggregate_tflops"], 3.2)
        self.assertEqual(result["best_tflops"], 5)
        self.assertFalse(result["best_reaches_5_32"])

    def test_peak_threshold_and_sustained_average_are_separate(self):
        result = summarize([self.sample("fma", 5.33e12, 1000), self.sample("fma", 4e12, 1000)],
                           {"fma": {"passed": True}}, "complete")["fma"]
        self.assertTrue(result["best_reaches_5_32"])
        self.assertFalse(result["aggregate_reaches_5_32"])

    def test_unvalidated_results_cannot_pass(self):
        for status, validations in (("failed", {"fma": {"passed": True}}), ("complete", {}), ("stopped", {})):
            with self.subTest(status=status, validations=validations):
                result = summarize([self.sample("fma", 6e12, 1000)], validations, status)["fma"]
                self.assertIsNone(result["best_reaches_5_32"])
                self.assertIsNone(result["aggregate_reaches_5_32"])


if __name__ == "__main__":
    unittest.main()
