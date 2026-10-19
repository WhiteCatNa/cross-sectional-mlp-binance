"""Missing funding must not be treated as a zero funding rate.

Hermetic: synthetic files in a temp directory only. Nothing under data/ or data_live/
is read, and nothing talks to the network.

The carry assertion below fails on the pre-fix code (fillna(0) plus an unconditional
rank) because a coin whose lookback contains no funding prints is summed as 0 and
placed on the long leg.
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from accounting import BARS_PER_DAY as D  # noqa: E402
from ensemble_strategy import Ensemble, H  # noqa: E402
from universe import DynamicMarket  # noqa: E402


def _market(specs, n_days=230):
    """specs: list of (symbol, funding_rate or None, drift). None writes no funding file."""
    tmp = tempfile.TemporaryDirectory()
    d = Path(tmp.name)
    idx = helpers.bar_index(n_days)
    for i, (sym, rate, drift) in enumerate(specs):
        close = helpers.deterministic_close(len(idx), drift=drift, wiggle=0.02, phase=0.7 * i)
        kl = helpers.klines_frame(idx, close, 1e8)
        fu = None if rate is None else helpers.standard_funding(idx, rate)
        helpers.write_symbol(d, sym, kl, fu)
    market = DynamicMarket([s for s, _, _ in specs], data_dir=d)
    return tmp, market, idx


class TestMissingFundingIsNotZero(unittest.TestCase):
    def test_empty_bucket_is_zero_and_long_hole_is_nan(self):
        idx = helpers.bar_index(10)
        close = helpers.deterministic_close(len(idx))
        # 8h pair, then a multi-day hole, then another 8h pair.
        times = pd.DatetimeIndex([idx[10], idx[12], idx[20], idx[22]])
        rates = [0.001, 0.0015, 0.002, 0.0025]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            helpers.write_symbol(
                d, "AAAUSDT", helpers.klines_frame(idx, close, 1e8),
                helpers.funding_frame(helpers.to_ms(times), rates))
            market = DynamicMarket(["AAAUSDT"], data_dir=d)

        self.assertAlmostEqual(market.funding[10, 0], 0.001, places=12)
        self.assertAlmostEqual(market.funding[12, 0], 0.0015, places=12)
        self.assertEqual(market.funding[11, 0], 0.0,
                         "a 4h bucket between two settlements 8h apart is legitimately 0")
        self.assertEqual(market.funding[21, 0], 0.0)
        self.assertTrue(np.isnan(market.funding[15, 0]),
                        "a bucket inside a gap longer than 8h is missing data, not zero funding")
        self.assertTrue(np.isnan(market.funding[0, 0]),
                        "bars before the first funding print are missing data, not zero")
        # exactly one full 8h after the last print, with no following settlement: not a legitimate empty bucket
        self.assertTrue(np.isnan(market.funding[24, 0]))
        # the 4h bar still inside the open interval after the last print is a legitimate 0
        self.assertEqual(market.funding[23, 0], 0.0)

    def test_absent_funding_file_is_nan(self):
        tmp, market, _ = _market([("AAAUSDT", 0.0001, 0.0002), ("MISSUSDT", None, 0.0002)], n_days=30)
        try:
            miss = market.symbols.index("MISSUSDT")
            self.assertTrue(np.isnan(market.funding[:, miss]).all(),
                            "a coin with no funding file must stay NaN, not be filled with 0")
            alive = market.alive[:, market.symbols.index("AAAUSDT")]
            self.assertTrue(np.isfinite(market.funding[alive, market.symbols.index("AAAUSDT")]).all(),
                            "observed settlements and the empty buckets between them stay finite")
        finally:
            tmp.cleanup()

    def test_carry_excludes_coin_whose_lookback_has_no_funding_data(self):
        """A period with no settlements must not be ranked as 0 funding (the long leg)."""
        n_days = 230
        tmp = tempfile.TemporaryDirectory()
        try:
            d = Path(tmp.name)
            idx = helpers.bar_index(n_days)
            specs = [("LOWUSDT", 0.0001, 0.0002), ("MIDUSDT", 0.0004, -0.0001),
                     ("HIGHUSDT", 0.0008, 0.00005), ("HOLEUSDT", 0.001, -0.0002)]
            for i, (sym, rate, drift) in enumerate(specs):
                close = helpers.deterministic_close(len(idx), drift=drift, wiggle=0.02, phase=0.8 * i)
                fu = helpers.standard_funding(idx, rate)
                # Drop every settlement that falls inside the hole. The 7-day carry
                # window at t_hole lies entirely inside it, so HOLEUSDT has no funding
                # data at that decision. Before the hole the prints are real.
                if sym == "HOLEUSDT":
                    t0 = int(helpers.to_ms(pd.DatetimeIndex([idx[1158]]))[0])
                    t1 = int(helpers.to_ms(pd.DatetimeIndex([idx[1260]]))[0])
                    fu = fu[(fu["calc_time"] < t0) | (fu["calc_time"] >= t1)].reset_index(drop=True)
                helpers.write_symbol(d, sym, helpers.klines_frame(idx, close, 1e8), fu)
            market = DynamicMarket([s for s, _, _ in specs], data_dir=d)
            ens = Ensemble(market, cost="flat", min_dqv=0, band=0.0, smooth=1.0,
                           max_net=None, target_vol=0.20)
            hole = market.symbols.index("HOLEUSDT")
            low = market.symbols.index("LOWUSDT")

            def ranked(t):
                c = ens.context(t)
                self.assertEqual(len(c["idx"]), market.N, "all four coins should be eligible")
                full = np.zeros(market.N)
                full[c["idx"]] = ens.carry(7, 5 / 16)(t, c)
                return full

            t_hole = 200 * D  # window is bars 1159..1200, inside the hole [1158, 1260)
            self.assertEqual(t_hole, 1200)
            full = ranked(t_hole)
            self.assertLessEqual(
                float(full[hole]), 0.0,
                "missing-funding coin was ranked as zero and placed on the long leg")
            self.assertGreater(
                float(full[low]), 0.0,
                "lowest observed funding should take the long leg once the missing coin is excluded")

            t_pre = 180 * D  # lookback ends at bar 1080, before the hole
            full_pre = ranked(t_pre)
            self.assertLess(float(full_pre[hole]), 0.0,
                            "before the hole the coin's observed funding is still ranked")
        finally:
            tmp.cleanup()

    def test_held_coin_with_missing_funding_has_finite_pnl(self):
        """Other sleeves may still hold a coin with no funding data.

        Unobserved buckets contribute 0 to the holding-period funding P&L (they are
        not invented, and they must not turn the portfolio return into NaN). Observed
        settlements in the same window are still charged.
        """
        tmp, market, idx = _market(
            [("AAAUSDT", 0.0002, 0.0004), ("MISSUSDT", None, -0.0004)], n_days=220)
        try:
            miss = market.symbols.index("MISSUSDT")
            self.assertTrue(np.isnan(market.funding[:, miss]).all(),
                            "a held coin with no funding file must keep NaN funding, not a fabricated 0")
            ens = Ensemble(market, cost="flat", min_dqv=0, band=0.0, smooth=1.0,
                           max_net=None, target_vol=0.20, budget={"trend": 1})
            seen = []

            def on_step(t, w, E, ar, fund, net, pos):
                seen.append((t, w.copy(), fund.copy(), net))

            t_incl = 200 * D
            df = ens.run((None, market.index[t_incl + H]), on_step=on_step)
            self.assertTrue(len(df) > 0 and np.isfinite(df["net"]).all(),
                            "missing funding on a held coin must leave P&L finite; "
                            "unobserved buckets contribute 0")
            held = [w[miss] for _, w, _, _ in seen if abs(w[miss]) > 1e-8]
            self.assertTrue(held, "sanity: the trend sleeve should actually hold the coin")
            for t, w, fund, net in seen:
                raw = market.funding[t + 1:t + H + 1, miss]
                self.assertTrue(np.isnan(raw).all())
                self.assertEqual(fund[miss], 0.0,
                                 "unobserved funding buckets contribute 0 to the holding-period charge")
                self.assertTrue(np.isfinite(net))
        finally:
            tmp.cleanup()

    def test_explicit_zero_settlements_stay_in_the_ranking(self):
        tmp, market, _ = _market(
            [("ZEROUSDT", 0.0, 0.0002), ("MIDUSDT", 0.0003, -0.0001), ("HIGHUSDT", 0.0008, 0.00005)],
            n_days=220)
        try:
            ens = Ensemble(market, cost="flat", min_dqv=0, band=0.0, smooth=1.0,
                           max_net=None, target_vol=0.20)
            t = 200 * D
            c = ens.context(t)
            full = np.zeros(market.N)
            full[c["idx"]] = ens.carry(7, 5 / 16)(t, c)
            zero = market.symbols.index("ZEROUSDT")
            self.assertTrue(np.isfinite(market.funding[:, zero]).all(),
                            "explicit 0 settlements are observed zeros, not missing data")
            self.assertGreater(float(full[zero]), 0.0,
                               "a coin with legitimate 0 funding stays eligible for the long leg")
        finally:
            tmp.cleanup()

    def test_coverage_counts_missing_coin_days_not_legitimate_zeros(self):
        idx = helpers.bar_index(6)  # 6 days, one of them will be a hole for BBB
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for sym, rate in (("AAAUSDT", 0.0001), ("BBBUSDT", 0.0002)):
                close = helpers.deterministic_close(len(idx), drift=0.0001)
                fu = helpers.standard_funding(idx, rate)
                if sym == "BBBUSDT":
                    # drop day index 3 (bars 18..23). Neighbouring days still have prints,
                    # and the gap is much longer than 8h, so that day is missing.
                    t0 = int(helpers.to_ms(pd.DatetimeIndex([idx[18]]))[0])
                    t1 = int(helpers.to_ms(pd.DatetimeIndex([idx[24]]))[0])
                    fu = fu[(fu["calc_time"] < t0) | (fu["calc_time"] >= t1)].reset_index(drop=True)
                helpers.write_symbol(d, sym, helpers.klines_frame(idx, close, 1e8), fu)
            market = DynamicMarket(["AAAUSDT", "BBBUSDT"], data_dir=d)
            cov = market.funding_coverage()
        # Day 2021-01-06 keeps its 16:00 print but the 20:00 bucket has no confirming
        # settlement within 8h (the next print is 2021-01-08), so that day is missing
        # as well as the fully empty 2021-01-07.
        self.assertEqual(cov["coin_days"], 12)
        self.assertEqual(cov["missing_coin_days"], 2)
        self.assertAlmostEqual(cov["fraction"], 2 / 12, places=12)
        top = cov["by_coin"].iloc[0]
        self.assertEqual(top["symbol"], "BBBUSDT")
        self.assertEqual(int(top["missing_coin_days"]), 2)
        early = market.funding_coverage(start="2021-01-04", end="2021-01-05")
        self.assertEqual(early["missing_coin_days"], 0)
        self.assertEqual(early["coin_days"], 4)
