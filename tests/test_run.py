"""Tests for log parsing in ar/run.py (stdlib only: python -m unittest)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ar"))

import run  # noqa: E402

LOG = """step 00323 (99.9%) | loss: 3.4 | ...
---
val_bpb:          1.184330
training_seconds: 300.4
peak_vram_mb:     11673.6
num_steps:        905
depth:            8
seed:             43
"""


class ParseSummary(unittest.TestCase):
    def test_ok(self):
        status, val, mem, steps = run.parse_summary(LOG, 43)
        self.assertEqual(status, "ok")
        self.assertAlmostEqual(val, 1.18433)
        self.assertAlmostEqual(mem, 11673.6 / 1024)
        self.assertEqual(steps, 905)

    def test_crash_when_no_val_bpb(self):
        self.assertEqual(run.parse_summary("Traceback ...\nOutOfMemoryError", 42)[0], "crash")

    def test_invalid_when_seed_differs(self):
        self.assertEqual(run.parse_summary(LOG, 42)[0], "invalid")

    def test_invalid_when_seed_line_removed(self):
        self.assertEqual(run.parse_summary(LOG.replace("seed:             43\n", ""), 43)[0], "invalid")

    def test_nan_is_a_crash(self):
        self.assertEqual(run.parse_summary(LOG.replace("1.184330", "nan"), 43)[0], "crash")

    def test_shared_when_gpu_had_other_process_before(self):
        log = "gpu_other_procs_before: 1\n" + LOG + "gpu_other_procs_after: 0\n"
        self.assertEqual(run.parse_summary(log, 43)[0], "shared")

    def test_shared_when_gpu_had_other_process_after(self):
        log = "gpu_other_procs_before: 0\n" + LOG + "gpu_other_procs_after: 2\n"
        self.assertEqual(run.parse_summary(log, 43)[0], "shared")

    def test_ok_when_gpu_was_exclusive(self):
        log = "gpu_other_procs_before: 0\n" + LOG + "gpu_other_procs_after: 0\n"
        self.assertEqual(run.parse_summary(log, 43)[0], "ok")


class Commands(unittest.TestCase):
    def test_defaults_are_upstream(self):
        self.assertEqual(run.local_command({}), ["uv", "run", "train.py"])
        self.assertEqual(run.code_files({}), ["train.py", "prepare.py"])

    def test_tpu_file_and_launcher(self):
        env = {"AR_TRAIN_FILE": "train_tpu_jax.py", "AR_RUN_CMD": "python3"}
        self.assertEqual(run.local_command(env), ["python3", "train_tpu_jax.py"])
        self.assertEqual(run.code_files(env), ["train_tpu_jax.py", "prepare.py"])


if __name__ == "__main__":
    unittest.main()
