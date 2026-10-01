"""Review regressions for missing funding.

Hermetic: synthetic CSV fixtures only. Nothing under data/ or data_live/ is read.

These fail on 57a8acf (cumsum poisons labels; mark_account_hold dots NaN funding):

- a late-listed coin's forward-return labels stay NaN after its price exists
- a flat coin with no funding file makes the equity multiple NaN
- just above 50% NaN on the latest 4h bucket is not refused
- exactly 50% NaN still produces a NaN multiple and logs no warning
"""
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paper_trade  # noqa: E402
from accounting import BARS_PER_DAY as D  # noqa: E402
from ensemble_strategy import Ensemble, H  # noqa: E402
from universe import DynamicMarket  # noqa: E402
from xs_features import build_panel  # noqa: E402


def _book(data_dir: Path, spec, n_days: int = 5, start: str = "2021-01-04"):
    """spec: list of (symbol, has_funding). Same calendar for every coin."""
    idx = helpers.bar_index(n_days, start)
    for i, (sym, has_funding) in enumerate(spec):
        close = helpers.deterministic_close(len(idx), level=100.0 + 10.0 * i,
                                             drift=0.001 * (i + 1), wiggle=0.01, phase=0.3 * i)
        fu = helpers.standard_funding(idx, 0.0001 * (i + 1)) if has_funding else None
        helpers.write_symbol(data_dir, sym, helpers.klines_frame(idx, close, 1e8), fu)
    symbols = [s for s, _ in spec]
    market = DynamicMarket(symbols, data_dir=data_dir)
    ens = Ensemble(market, cost="flat", min_dqv=0, band=0.0, smooth=1.0,
                   max_net=None, target_vol=0.20)
    return market, ens


def _latest_nan_fraction(ens, t_to: int) -> float:
    live = np.isfinite(ens.close[t_to])
    n_live = int(live.sum())
    if n_live == 0:
        return 0.0
    return float((~np.isfinite(ens.funding[t_to][live])).sum()) / n_live


class TestLateListedLabels(unittest.TestCase):
    def test_late_listed_coin_has_finite_labels_when_price_exists(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            helpers.simple_symbol(d, "EARLYUSDT", n_days=80, start="2021-01-04",
                                   funding_rate=0.0001, phase=0.2)
            helpers.simple_symbol(d, "LATEUSDT", n_days=40, start="2021-02-13",
                                   funding_rate=0.0003, phase=1.1, level=80.0)
            m = DynamicMarket(["EARLYUSDT", "LATEUSDT"], data_dir=d)
            p = build_panel(m, min_dqv=0)
            late = p.symbols.index("LATEUSDT")
            early = p.symbols.index("EARLYUSDT")
            ready = []
            for b, t in enumerate(p.bars):
                end7 = t + 7 * D
                if end7 >= m.T:
                    continue
                if np.isfinite(m.close[t, late]) and np.isfinite(m.settle_close[end7, late]):
                    ready.append(b)
            self.assertTrue(ready, "fixture should contain a completed 7-day hold after listing")
            b = ready[len(ready) // 2]
            self.assertTrue(
                np.isfinite(p.fwd[1][b, early]),
                f"early coin h=1 label should be finite, got {p.fwd[1][b, early]}")
            self.assertTrue(
                np.isfinite(p.fwd[1][b, late]),
                f"late-listed coin h=1 label is NaN at {p.timestamps[b]} even though price exists: "
                f"{p.fwd[1][b, late]}")
            self.assertTrue(
                np.isfinite(p.fwd[7][b, late]),
                f"late-listed coin h=7 label is NaN at {p.timestamps[b]} even though price exists: "
                f"{p.fwd[7][b, late]}")
            pre = [i for i, t in enumerate(p.bars) if not np.isfinite(m.close[t, late])]
            self.assertTrue(pre, "fixture should include a decision before the late coin lists")
            self.assertTrue(np.isnan(p.fwd[1][pre[0], late]),
                            "a label is NaN when the coin's price is missing")
            self.assertTrue(np.isnan(p.fwd[7][pre[0], late]))


class TestPaperFundingStale(unittest.TestCase):
    def test_just_above_half_nan_funding_is_refused(self):
        """2 of 3 coins with a finite price have NaN funding on the latest 4h bucket."""
        with tempfile.TemporaryDirectory() as d:
            market, ens = _book(Path(d), [("AAAUSDT", True), ("BBBUSDT", False), ("CCCUSDT", False)])
            t_to = H
            frac = _latest_nan_fraction(ens, t_to)
            self.assertGreater(frac, 0.5, f"fixture fraction {frac} should be just above 1/2")
            self.assertLess(frac, 0.7)
            w = np.array([0.2, 0.0, 0.0])
            try:
                paper_trade.mark_account_hold(ens, 0, t_to, w)
            except Exception as exc:
                self.assertEqual(type(exc).__name__, "StaleFundingError")
                self.assertEqual(paper_trade.FUNDING_STALE_FRACTION, 0.5)
            else:
                self.fail(
                    "just above 50% NaN funding on the latest 4h bucket must be refused "
                    "as temporarily missing data; mark_account_hold returned instead")

    def test_at_half_nan_funding_is_marked_with_zero_and_warning(self):
        """Exactly 1 of 2 live coins has NaN funding. That is not whole-market stale.

        The held coin's missing buckets count as 0 and a WARNING names the coin
        and the missing timestamps.
        """
        with tempfile.TemporaryDirectory() as d:
            market, ens = _book(Path(d), [("AAAUSDT", True), ("MISSUSDT", False)])
            t_to = H
            frac = _latest_nan_fraction(ens, t_to)
            self.assertEqual(frac, 0.5)
            miss = market.symbols.index("MISSUSDT")
            funded = market.symbols.index("AAAUSDT")
            self.assertTrue(np.isnan(ens.funding[1:t_to + 1, miss]).all())
            self.assertTrue(np.isfinite(ens.funding[1:t_to + 1, funded]).all())
            w = np.zeros(market.N)
            w[funded] = 0.15
            w[miss] = -0.10
            log_path = Path(d) / "paper_trade.log"
            _, mult = paper_trade.mark_account_hold(ens, 0, t_to, w, log_file=log_path)
            self.assertTrue(np.isfinite(mult),
                            f"at or below 50% NaN must still mark; equity multiple was {mult}")
            block = ens.funding[1:t_to + 1]
            fund = np.where(np.abs(w) > 1e-12, np.nansum(block, axis=0), 0.0)
            self.assertEqual(fund[miss], 0.0)
            self.assertGreater(fund[funded], 0.0)
            ar = ens.settle[t_to] / ens.close[0] - 1.0
            net = float(w @ ar - w @ fund)
            self.assertAlmostEqual(mult, 1.0 + net, places=12)
            text = log_path.read_text()
            self.assertIn("WARNING: 持仓 MISSUSDT 缺少资金费，这些 4h 桶按 0 计入:", text)
            self.assertIn("MISSUSDT", text)
            self.assertIn(str(market.index[1]), text)
            self.assertIn(str(market.index[t_to]), text)
            self.assertNotIn("AAAUSDT", text)
            self.assertEqual(paper_trade.FUNDING_STALE_FRACTION, 0.5)

    def test_zero_weight_missing_funding_keeps_equity_finite(self):
        """A flat coin with no funding file must not turn 0 * NaN into a NaN multiple."""
        with tempfile.TemporaryDirectory() as d:
            market, ens = _book(Path(d), [("AAAUSDT", True), ("FLATUSDT", False)])
            t_to = H
            self.assertEqual(_latest_nan_fraction(ens, t_to), 0.5)
            funded = market.symbols.index("AAAUSDT")
            flat = market.symbols.index("FLATUSDT")
            w = np.zeros(market.N)
            w[funded] = 0.25
            self.assertEqual(w[flat], 0.0)
            self.assertTrue(np.isnan(ens.funding[:, flat]).all())
            _, mult = paper_trade.mark_account_hold(ens, 0, t_to, w)
            self.assertTrue(
                np.isfinite(mult),
                f"zero-weight coin with no funding file made the equity multiple NaN ({mult})")
            ar = ens.settle[t_to] / ens.close[0] - 1.0
            fund = np.nansum(ens.funding[1:t_to + 1], axis=0)
            fund[flat] = 0.0
            net = float(w @ ar - w @ fund)
            self.assertAlmostEqual(mult, 1.0 + net, places=12)
            self.assertTrue(np.isfinite(mult))

    def test_run_once_stale_funding_does_not_write_equity(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            market, _ = _book(d, [("AAAUSDT", True), ("BBBUSDT", False), ("CCCUSDT", False)],
                              n_days=40)
            ens = Ensemble(market, cost="flat", min_dqv=0, band=0.0, smooth=1.0,
                           max_net=None, target_vol=0.20)
            dec = ens.latest_decision(None)
            t_star = int(dec["t"])
            t_prev = t_star - H
            prev_ts = str(market.index[t_prev])
            state_path = d / "state.json"
            paper_trade.save_state({
                **paper_trade.DEFAULT_STATE,
                "paper_start": prev_ts,
                "last_decision_bar": t_prev,
                "last_decision_time": prev_ts,
                "positions": {s: 0.0 for s in market.symbols},
                "equity": 1.0,
                "peak_equity": 1.0,
            }, state_path)
            now = market.index[-1] + pd.Timedelta(hours=5)
            with mock.patch.object(paper_trade, "build_market", return_value=market):
                result = paper_trade.run_once(
                    data_dir=d, state_path=state_path, orders_path=d / "orders.csv",
                    log_file=None, skip_update=True, now=now)
            self.assertEqual(
                result["status"], "stale_funding",
                "more than 50% NaN funding must refuse the mark and leave the account unwritten")
            saved = paper_trade.load_state(state_path)
            self.assertEqual(saved["last_decision_time"], prev_ts)
            self.assertEqual(saved["equity"], 1.0)
            self.assertFalse((d / "orders.csv").exists())


class TestBelowHalfAlsoMarks(unittest.TestCase):
    def test_one_of_three_nan_is_below_half_and_marks(self):
        """1 of 3 = 1/3 <= 0.5. The missing held coin is charged 0 and logged."""
        with tempfile.TemporaryDirectory() as d:
            market, ens = _book(Path(d), [("AAAUSDT", True), ("BBBUSDT", True), ("MISSUSDT", False)])
            t_to = H
            frac = _latest_nan_fraction(ens, t_to)
            self.assertLess(frac, 0.5)
            miss = market.symbols.index("MISSUSDT")
            w = np.array([0.05, -0.05, 0.20])
            log_path = Path(d) / "paper_trade.log"
            _, mult = paper_trade.mark_account_hold(ens, 0, t_to, w, log_file=log_path)
            self.assertTrue(np.isfinite(mult), f"equity multiple was {mult}")
            text = log_path.read_text()
            self.assertIn("WARNING: 持仓 MISSUSDT 缺少资金费，这些 4h 桶按 0 计入:", text)
            self.assertIn(str(market.index[1]), text)
            self.assertEqual(float(np.nansum(ens.funding[1:t_to + 1, miss])), 0.0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    unittest.main()
