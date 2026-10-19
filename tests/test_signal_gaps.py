"""Incomplete lookbacks and gaps are NaN, never a filled-in 0.

Synthetic prices only: nothing under data/ or data_live/, and no network.
The assertions below fail on the pre-fix code (truncated lookback, nan_to_num,
nanmean) and pass once a missing window is excluded instead of ranked.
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
import paper_trade  # noqa: E402


def _market(n_days=400, n=3):
    tmp = tempfile.TemporaryDirectory()
    symbols = ["AAAUSDT", "BBBUSDT", "CCCUSDT"][:n]
    d = Path(tmp.name)
    for i, sym in enumerate(symbols):
        helpers.simple_symbol(d, sym, n_days=n_days, phase=0.4 * i, drift=0.0002 * (i - 1))
    market = DynamicMarket(symbols, data_dir=d)
    ens = Ensemble(market, cost="flat", min_dqv=0, band=0.0, max_net=None, smooth=1.0)
    return tmp, ens


class TestPastReturnGaps(unittest.TestCase):
    def test_short_history_is_nan_not_the_bar_zero_return(self):
        tmp, ens = _market()
        self.addCleanup(tmp.cleanup)
        ens.logp[:, 0] = 0.0
        ens.logp[0, 0] = 4.0
        t = 12  # far short of 30 days
        r = ens.past_ret(t, 30, np.array([0]))
        self.assertTrue(
            np.isnan(r).all(),
            f"insufficient lookback must be NaN, not the return truncated at bar 0; got {r}",
        )

    def test_missing_endpoint_is_nan_not_zero(self):
        tmp, ens = _market()
        self.addCleanup(tmp.cleanup)
        t = D * 200
        ens.logp[:, :] = 0.0
        ens.logp[t, 0] = 0.4
        ens.logp[t - D * 30, 0] = np.nan
        r = ens.past_ret(t, 30, np.array([0, 1]))
        self.assertTrue(np.isnan(r[0]), f"missing endpoint must be NaN, not 0; got {r[0]}")
        self.assertTrue(np.isfinite(r[1]), f"a complete window must stay finite; got {r[1]}")

    def test_interior_gap_is_nan_not_the_endpoint_jump(self):
        tmp, ens = _market()
        self.addCleanup(tmp.cleanup)
        t = D * 200
        days = 30
        ens.logp[:, :] = 0.0
        ens.logp[t, 0] = 0.5
        ens.logp[t - 15, 0] = np.nan
        r = ens.past_ret(t, days, np.array([0, 1]))
        self.assertTrue(
            np.isnan(r[0]),
            f"a gap inside the window must be NaN, not the endpoint jump; got {r[0]}",
        )
        self.assertAlmostEqual(r[1], 0.0, places=12)

    def test_full_window_keeps_a_real_zero_return(self):
        tmp, ens = _market()
        self.addCleanup(tmp.cleanup)
        t = D * 200
        ens.logp[:, 0] = 1.0
        r = ens.past_ret(t, 30, np.array([0]))
        self.assertTrue(np.isfinite(r).all())
        self.assertAlmostEqual(float(r[0]), 0.0, places=12)


class TestCrossSectionExcludesMissing(unittest.TestCase):
    def test_missing_return_is_not_demeaned_as_zero(self):
        tmp, ens = _market()
        self.addCleanup(tmp.cleanup)
        t = D * 220
        days = 90
        ens.logp[:, :] = 0.0
        ens.logp[t, 0] = 0.30
        ens.logp[t, 1] = -0.10
        ens.logp[t - D * days, 2] = np.nan
        fn = ens.xs_momentum(days)
        w = fn(t, {"idx": np.array([0, 1, 2]), "vol30": np.ones(3)})
        self.assertEqual(
            w[2], 0.0,
            f"missing return was ranked as a real 0 and received weight {w[2]}",
        )
        finite = np.array([0.30, -0.10])
        finite = finite - finite.mean()
        expected = finite / np.abs(finite).sum()
        np.testing.assert_allclose(w[:2], expected, atol=1e-12)
        self.assertGreater(w[0], 0.0)
        self.assertLess(w[1], 0.0)

    def test_real_zero_return_stays_in_the_ranking(self):
        tmp, ens = _market()
        self.addCleanup(tmp.cleanup)
        t = D * 220
        ens.logp[:, :] = 0.0
        ens.logp[t, 0] = 0.40
        ens.logp[t, 1] = 0.0
        ens.logp[t, 2] = 0.10
        fn = ens.xs_momentum(30)
        w = fn(t, {"idx": np.array([0, 1, 2]), "vol30": np.ones(3)})
        scores = np.array([0.40, 0.0, 0.10])
        scores = scores - scores.mean()
        expected = scores / np.abs(scores).sum()
        np.testing.assert_allclose(w, expected, atol=1e-12)
        self.assertLess(w[1], 0.0, "a real 0 return is below the cross-section and must be ranked")

    def test_truncated_lookback_does_not_become_a_trend_sign(self):
        tmp, ens = _market()
        self.addCleanup(tmp.cleanup)
        ens.logp[:, 0] = 0.0
        ens.logp[0, 0] = -3.0
        fn = ens.tsmom(30)
        w = fn(12, {"idx": np.array([0]), "vol30": np.array([1.0])})
        self.assertEqual(
            w[0], 0.0,
            f"truncated lookback must not produce a trend sign; got {w[0]}",
        )


class TestMovingAverageFullWindow(unittest.TestCase):
    def test_short_history_does_not_shrink_the_slow_window(self):
        tmp, ens = _market()
        self.addCleanup(tmp.cleanup)
        t = D * 20  # fast 10d fits; slow 50d does not
        ens.logp[:, 0] = np.linspace(0.0, 2.0, ens.T)
        fn = ens.ma_cross(10, 50)
        w = fn(t, {"idx": np.array([0]), "vol30": np.array([1.0])})
        self.assertTrue(
            np.all(w == 0.0),
            f"incomplete MA window must not emit a sign from a shorter mean; got {w}",
        )

    def test_gap_is_not_dropped_from_the_mean(self):
        tmp, ens = _market()
        self.addCleanup(tmp.cleanup)
        t = D * 200
        ens.logp[:, 0] = np.linspace(0.0, 2.0, ens.T)
        ens.logp[t - D * 40, 0] = np.nan  # inside the 50d window, outside the 10d window
        fn = ens.ma_cross(10, 50)
        w = fn(t, {"idx": np.array([0]), "vol30": np.array([1.0])})
        self.assertTrue(
            np.all(w == 0.0),
            f"MA with a gap must be NaN, not the mean of the remaining bars; got {w}",
        )

    def test_complete_uptrend_still_long(self):
        tmp, ens = _market()
        self.addCleanup(tmp.cleanup)
        t = D * 200
        ens.logp[:, 0] = np.linspace(0.0, 2.0, ens.T)
        fn = ens.ma_cross(10, 50)
        w = fn(t, {"idx": np.array([0]), "vol30": np.array([1.0])})
        self.assertGreater(w[0], 0.0)


class TestUniverseGapInteraction(unittest.TestCase):
    """The 60-day all-finite universe rule is unchanged.

    A hole in the last 60 daily samples drops the coin from every family.
    A hole only in the 60–90 day tail leaves it in the universe and drops it
    from the 90-day ranking only.
    """

    def _ens_at(self):
        tmp, ens = _market(n_days=260)
        t = D * 200
        return tmp, ens, t

    def test_recent_daily_gap_removes_the_coin_from_the_universe(self):
        tmp, ens, t = self._ens_at()
        self.addCleanup(tmp.cleanup)
        ens.logp[t - D * 10, 2] = np.nan
        idx = ens.context(t)["idx"]
        self.assertNotIn(2, idx)

    def test_older_gap_stays_eligible_but_leaves_the_90d_ranking(self):
        tmp, ens, t = self._ens_at()
        self.addCleanup(tmp.cleanup)
        ens.logp[:, :] = 0.0
        ens.logp[t, 0] = 0.40
        ens.logp[t, 1] = 0.0
        ens.logp[t, 2] = 0.10
        ens.logp[t - D * 80, 2] = np.nan
        ctx = ens.context(t)
        self.assertIn(2, ctx["idx"])
        pos = list(ctx["idx"]).index(2)
        w90 = ens.xs_momentum(90)(t, ctx)
        w30 = ens.xs_momentum(30)(t, ctx)
        self.assertEqual(
            w90[pos], 0.0,
            f"90d gap must leave the 90d ranking; got {w90[pos]}",
        )
        self.assertNotEqual(w30[pos], 0.0, "30d window is complete, so the coin stays in that ranking")


class TestMarkAccountHoldMissingPrice(unittest.TestCase):
    def _book(self, nan_at):
        idx = pd.date_range("2024-01-01", periods=H + 1, freq="4h")
        close = np.ones((H + 1, 2)) * np.array([100.0, 50.0])
        close[-1] = np.array([110.0, 40.0])
        close[nan_at] = np.nan
        return type("E", (), {
            "close": close,
            "settle": close.copy(),
            "funding": np.zeros((H + 1, 2)),
            "index": idx,
            "symbols": ["AAAUSDT", "BBBUSDT"],
        })()

    def test_held_coin_with_missing_price_is_not_booked_as_zero(self):
        ens = self._book(nan_at=(H, 0))
        w = np.array([0.25, -0.10])
        try:
            drifted, mult = paper_trade.mark_account_hold(ens, 0, H, w)
        except Exception as e:
            self.assertEqual(type(e).__name__, "MissingMarkError", f"unexpected error: {e!r}")
            msg = str(e)
            self.assertIn("AAAUSDT", msg)
            self.assertIn("2024-01-01", msg)
            self.assertIn("WARNING", msg)
            self.assertNotIn("BBBUSDT", msg)
        else:
            self.fail(
                "missing price was marked as a return "
                f"(drifted={drifted}, multiple={mult}); refusing to treat missing as 0"
            )

    def test_missing_price_on_a_flat_coin_still_marks_the_rest(self):
        ens = self._book(nan_at=(H, 0))
        w = np.array([0.0, -0.10])
        drifted, mult = paper_trade.mark_account_hold(ens, 0, H, w)
        ar = np.array([0.0, ens.close[H, 1] / ens.close[0, 1] - 1.0])
        net = float(w @ ar)
        np.testing.assert_allclose(drifted, w * (1.0 + ar) / max(1.0 + net, 1e-6), atol=1e-12)
        self.assertAlmostEqual(mult, 1.0 + net, places=12)
        self.assertEqual(drifted[0], 0.0)


class TestMissingMarkStopsPaperRun(unittest.TestCase):
    def test_run_once_logs_the_coins_and_does_not_checkpoint(self):
        symbols = ["BTCUSDT", "ETHUSDT", "XRPUSDT"]
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            data_dir = base / "data_live"
            for i, sym in enumerate(symbols):
                helpers.simple_symbol(data_dir, sym, n_days=300, phase=0.7 * i, drift=0.0002 * (i - 1),
                                       quote_volume=2e8, funding_rate=0.0001 * (i + 1))
            last = helpers.bar_index(300)[-1]
            paths = dict(data_dir=data_dir, state_path=base / "state.json",
                         orders_path=base / "orders.csv", log_file=base / "log.txt")
            first = paper_trade.run_once(**paths, skip_update=True, now=last + pd.Timedelta(hours=2))
            self.assertEqual(first["status"], "ok")
            state_before = paths["state_path"].read_text()
            orders_before = paths["orders_path"].read_text()

            for i, sym in enumerate(symbols):
                helpers.simple_symbol(data_dir, sym, n_days=301, phase=0.7 * i, drift=0.0002 * (i - 1),
                                       quote_volume=2e8, funding_rate=0.0001 * (i + 1))
            last2 = helpers.bar_index(301)[-1]
            real = paper_trade.mark_account_hold

            def boom(*_a, **_k):
                raise paper_trade.MissingMarkError(
                    "WARNING: 持仓缺少可标记的价格或资金费，拒绝把缺失记为 0 收益。"
                    "币: BTCUSDT；区间 2024-06-01 00:00:00 -> 2024-06-02 00:00:00。"
                )

            paper_trade.mark_account_hold = boom
            try:
                result = paper_trade.run_once(**paths, skip_update=True, now=last2 + pd.Timedelta(hours=2))
            finally:
                paper_trade.mark_account_hold = real
            self.assertEqual(result["status"], "missing_mark")
            self.assertIn("BTCUSDT", result["error"])
            self.assertIn("2024-06-01", result["error"])
            log = paths["log_file"].read_text()
            self.assertIn("WARNING", log)
            self.assertIn("BTCUSDT", log)
            self.assertIn("2024-06-01", log)
            self.assertEqual(paths["state_path"].read_text(), state_before)
            self.assertEqual(paths["orders_path"].read_text(), orders_before)
