"""Hermetic tests for factor_screen.py multiple-testing threshold (Issue #21)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import factor_screen  # noqa: E402
from xs_features import FEATURES  # noqa: E402
from xs_nn_study import expected_max_sharpe  # noqa: E402


class TestFactorScreenMultipleTesting(unittest.TestCase):
    def test_bidirectional_screening_uses_two_times_feature_count(self):
        years = 3.5
        self.assertEqual(factor_screen.DIRECTIONS_PER_FEATURE, 2)
        got = factor_screen.screening_sharpe_bar(len(FEATURES), years)
        expected_two_sided = expected_max_sharpe(2 * len(FEATURES), years)
        naive_one_sided = expected_max_sharpe(len(FEATURES), years)
        self.assertAlmostEqual(got, expected_two_sided, places=12)
        self.assertGreater(got, naive_one_sided)


if __name__ == "__main__":
    unittest.main()
