"""Checks for the parts of the pipeline where a silent error would change the results."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from arch.univariate import StudentsT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import market_risk as mr


class MarketRiskTests(unittest.TestCase):
    def test_quantile_matches_arch_distribution(self):
        for nu in (5.0, 12.0):
            self.assertAlmostEqual(mr.student_t_quantile(0.05, nu), float(StudentsT().ppf(0.05, [nu])), places=8)

    def test_weekend_event_moves_to_next_trading_day(self):
        index = pd.DatetimeIndex(["2024-01-05", "2024-01-08"])
        self.assertEqual(list(mr.next_trading_days(["2024-01-06"], index)), [pd.Timestamp("2024-01-08")])

    def test_event_counts(self):
        flags = mr.event_calendar(mr.load_prices().index)
        self.assertEqual(flags[["FOMC", "CPI", "GDP"]].sum().tolist(), [14, 36, 36])

    def test_kupiec_accepts_exact_rate_and_rejects_large_excess(self):
        self.assertAlmostEqual(mr.kupiec(5, 100)["p_value"], 1.0)
        self.assertLess(mr.kupiec(60, 500)["p_value"], 0.001)

    def test_out_of_sample_var_ignores_the_future(self):
        rng = np.random.default_rng(0)
        x = pd.Series(rng.standard_t(8, 262), index=pd.bdate_range("2022-01-03", periods=262))
        changed = x.copy()
        changed.iloc[256:] = 25.0
        a, b = mr.out_of_sample_var(x), mr.out_of_sample_var(changed)
        np.testing.assert_allclose(a.iloc[:7], b.iloc[:7])


if __name__ == "__main__":
    unittest.main()
