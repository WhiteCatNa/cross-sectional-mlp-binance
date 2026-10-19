"""前向跟踪的实盘口径：每日文件类数据滞后、逐日决策日志记账、2022 缺口检查（合成数据，不读 data/、data_live/）"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import xs_moo_forward as fwd  # noqa: E402
from ensemble_strategy import Ensemble  # noqa: E402
from universe import DynamicMarket  # noqa: E402

D = helpers.BARS_PER_DAY


class ExtrasLagTest(unittest.TestCase):
    def test_lag_shifts_premium_and_metrics_by_whole_days(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            idx = helpers.bar_index(30)
            vals = np.arange(len(idx), dtype=float)
            helpers.write_symbol(d, "AAAUSDT", helpers.klines_frame(idx, 100.0),
                                 premium=helpers.premium_frame(idx, vals), metrics=helpers.metrics_frame(idx, vals + 1))
            m0 = DynamicMarket(["AAAUSDT"], data_dir=d, extras=True, extras_lag_days=0)
            m2 = DynamicMarket(["AAAUSDT"], data_dir=d, extras=True, extras_lag_days=2)
            self.assertTrue(np.isnan(m2.premium[:2 * D]).all())
            np.testing.assert_array_equal(m2.premium[2 * D:, 0], m0.premium[:-2 * D, 0])
            np.testing.assert_array_equal(m2.oi[2 * D:, 0], m0.oi[:-2 * D, 0])
            np.testing.assert_array_equal(m2.close, m0.close)          # K 线、资金费不受影响
            np.testing.assert_array_equal(m2.funding, m0.funding)


class PitLedgerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        for k in range(6):
            helpers.simple_symbol(d, f"S{k}USDT", n_days=300, phase=k * 1.3, drift=0.0003 * (k - 2.5),
                                  funding_rate=0.0001 * (k - 2))
        self.m = DynamicMarket([f"S{k}USDT" for k in range(6)], data_dir=d)
        self.old = fwd.DECISIONS
        fwd.DECISIONS = d / "decisions.csv"

    def tearDown(self):
        fwd.DECISIONS = self.old
        self.tmp.cleanup()

    def _log_every_decision(self):
        ens = Ensemble(self.m, budget={'xsmom': 1.0, 'trend': 1.0})
        start = str(self.m.index[200 * D])
        log = []
        ref = ens.run((start, None), on_step=lambda t, w, **_: log.append((t, w.copy())))
        rows = [{'decision': str(self.m.index[t]),
                 'weights': json.dumps({s: float(v) for s, v in zip(self.m.symbols, w) if abs(v) > 1e-12})}
                for t, w in log]
        return ref, pd.DataFrame(rows)

    def test_ledger_reproduces_backtest_when_every_decision_is_logged(self):
        ref, log = self._log_every_decision()
        pit = fwd.pit_returns(self.m, log)
        self.assertGreater(ref['turnover'].sum(), 0)
        self.assertEqual(len(pit), len(ref))
        np.testing.assert_allclose(pit['net'].values, ref['net'].values, atol=1e-12)
        np.testing.assert_allclose(pit['turnover'].values, ref['turnover'].values, atol=1e-12)

    def test_missing_day_holds_previous_positions_without_trading(self):
        ref, log = self._log_every_decision()
        pit = fwd.pit_returns(self.m, log.drop(index=5))
        self.assertEqual(len(pit), len(ref))
        self.assertFalse(pit['logged'].iloc[5])
        self.assertEqual(pit['turnover'].iloc[5], 0.0)
        np.testing.assert_allclose(pit['net'].values[:5], ref['net'].values[:5], atol=1e-12)

    def test_log_decision_keeps_first_seen(self):
        dec = {'timestamp': self.m.index[250 * D], 'weights': np.array([0.1, -0.1, 0, 0, 0, 0.0])}
        fwd.log_decision('c', dec, self.m)
        fwd.log_decision('c', {**dec, 'weights': np.array([0.5, -0.5, 0, 0, 0, 0.0])}, self.m)
        fwd.log_decision('other', dec, self.m)
        log = pd.read_csv(fwd.DECISIONS)
        self.assertEqual(list(log['config']), ['c', 'other'])
        self.assertEqual(json.loads(log['weights'].iloc[0]), {'S0USDT': 0.1, 'S1USDT': -0.1})


class GapCheckTest(unittest.TestCase):
    def test_gap_inside_window_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            idx = helpers.bar_index(120, "2022-01-01")
            kl = helpers.klines_frame(idx, 100.0)
            gap = (idx >= "2022-02-26") & (idx < "2022-02-28")
            helpers.write_symbol(d, "GAPUSDT", kl[~gap])
            helpers.write_symbol(d, "OKUSDT", kl)
            m = DynamicMarket(["GAPUSDT", "OKUSDT"], data_dir=d)
            self.assertEqual(fwd.check_gaps(m), ["GAPUSDT"])


if __name__ == "__main__":
    unittest.main()
