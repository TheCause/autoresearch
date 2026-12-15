"""Tests for the keep/discard rule (stdlib only: python -m unittest)."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ar"))

import decide  # noqa: E402


class PooledSigma(unittest.TestCase):
    def test_none_when_no_group_has_two_runs(self):
        self.assertIsNone(decide.pooled_sigma({"a": [1.0], "b": [1.1]}))

    def test_single_group(self):
        # sample sd of [1.0, 1.2] = 0.141421...
        self.assertAlmostEqual(decide.pooled_sigma({"a": [1.0, 1.2]}), 0.1414213, places=6)

    def test_pools_by_degrees_of_freedom(self):
        groups = {"a": [1.0, 1.2], "b": [2.0, 2.0, 2.0], "c": [5.0]}
        # ss_a = 0.02 (df 1), ss_b = 0 (df 2) -> var = 0.02 / 3
        self.assertAlmostEqual(decide.pooled_sigma(groups), (0.02 / 3) ** 0.5, places=9)


class Verdict(unittest.TestCase):
    SIGMA = 0.003

    def test_needs_noise_floor_first(self):
        v = decide.verdict([1.18, 1.181, 1.179], [1.17], sigma=None)
        self.assertEqual(v.action, "baseline")

    def test_needs_reference_seeds(self):
        v = decide.verdict([1.18], [1.17], sigma=self.SIGMA)
        self.assertEqual(v.action, "baseline")

    def test_single_run_not_better_is_discarded(self):
        v = decide.verdict([1.180, 1.181, 1.179], [1.1805], sigma=self.SIGMA)
        self.assertEqual(v.action, "discard")

    def test_single_run_better_asks_for_confirmation(self):
        v = decide.verdict([1.180, 1.181, 1.179], [1.176], sigma=self.SIGMA)
        self.assertEqual(v.action, "confirm")
        self.assertEqual(v.more_seeds, 2)

    def test_small_gain_inside_noise_is_discarded_after_confirmation(self):
        # mean gain 0.002 < 2 * 0.003 * sqrt(1/3 + 1/3) = 0.0049
        v = decide.verdict([1.180, 1.181, 1.179], [1.177, 1.179, 1.178], sigma=self.SIGMA)
        self.assertEqual(v.action, "discard")

    def test_clear_gain_is_kept(self):
        v = decide.verdict([1.180, 1.181, 1.179], [1.172, 1.174, 1.173], sigma=self.SIGMA)
        self.assertEqual(v.action, "keep")

    def test_threshold_is_reported(self):
        v = decide.verdict([1.180, 1.181, 1.179], [1.172, 1.174, 1.173], sigma=self.SIGMA)
        self.assertAlmostEqual(v.threshold, 2 * 0.003 * (2 / 3) ** 0.5, places=9)

    def test_crash_only_candidate_is_discarded(self):
        v = decide.verdict([1.180, 1.181, 1.179], [], sigma=self.SIGMA)
        self.assertEqual(v.action, "discard")


class ReadResults(unittest.TestCase):
    def test_groups_by_commit_and_skips_crashes(self):
        rows = (
            "commit\tseed\tval_bpb\tmemory_gb\tnum_steps\tstatus\tplatform\tagent\tdescription\n"
            "aaaaaaa\t42\t1.180000\t11.4\t900\tok\trtx3090\tclaude\tbaseline\n"
            "aaaaaaa\t43\t1.182000\t11.4\t901\tok\trtx3090\tclaude\tbaseline\n"
            "bbbbbbb\t42\t0.000000\t0.0\t0\tcrash\trtx3090\tcodex\toom\n"
        )
        self.assertEqual(self._read(rows), {"aaaaaaa": [1.18, 1.182]})

    MIXED = (
        "commit\tseed\tval_bpb\tmemory_gb\tnum_steps\tstatus\tplatform\tagent\tdescription\n"
        "aaaaaaa\t42\t1.180000\t11.4\t900\tok\trtx3090\tclaude\tbaseline\n"
        "aaaaaaa\t42\t0.990000\t44.0\t950\tok\th100\tcodex\tbaseline\n"
    )

    def test_filters_one_platform(self):
        self.assertEqual(self._read(self.MIXED, "h100"), {"aaaaaaa": [0.99]})

    def test_refuses_mixed_platforms_without_choice(self):
        with self.assertRaises(ValueError):
            self._read(self.MIXED)

    @staticmethod
    def _read(rows, platform=None):
        with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as f:
            f.write(rows)
        try:
            return decide.read_groups(f.name, platform)
        finally:
            os.unlink(f.name)


if __name__ == "__main__":
    unittest.main()
