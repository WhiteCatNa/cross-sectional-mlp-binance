"""审查后修复的回归测试（合成数据，不读项目 data/ 或 data_live/，不联网）"""
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
import config_rl  # noqa: E402
from accounting import funding_buckets, hold, performance  # noqa: E402
from data_loader import load_funding_rate  # noqa: E402
import ensemble_strategy  # noqa: E402
from ensemble_strategy import (DEFAULT_CONFIG, ROUND6, Ensemble, H, expected_decision_time,  # noqa: E402
                               result_dir, selected_splits, write_summary)
from universe import DynamicMarket  # noqa: E402
import paper_trade  # noqa: E402


def two_coin_market(d: Path, n_days=300, start="2021-01-04"):
    helpers.simple_symbol(d, "AAAUSDT", n_days=n_days, start=start, drift=0.0002, funding_rate=0.0001)
    helpers.simple_symbol(d, "BBBUSDT", n_days=n_days, start=start, phase=1.7, drift=-0.0001, funding_rate=0.0002)
    return DynamicMarket(["AAAUSDT", "BBBUSDT"], data_dir=d)


class TestDecisionGrid(unittest.TestCase):
    def test_first_decision_aligned_to_decision_hour(self):
        with tempfile.TemporaryDirectory() as d:
            m = two_coin_market(Path(d), start="2021-01-04 04:00")   # 第 LOOKBACK_BARS 根 K 线落在 04:00
            new = Ensemble(m).decision_bars()
            old = Ensemble(m, decision_hour=None).decision_bars()
            self.assertEqual(m.index[new[0]].hour, 0)
            self.assertTrue(all(m.index[t].hour == 0 for t in new))
            self.assertEqual(old[0], config_rl.LOOKBACK_BARS)
            self.assertEqual(m.index[old[0]].hour, 4)
            # 以日期字符串为起点的区间（验证 / 测试的写法）同样对齐
            t0 = Ensemble(m).decision_bars("2021-06-01")[0]
            self.assertEqual(m.index[t0], pd.Timestamp("2021-06-02 00:00"))

    def test_latest_decision_equals_later_continuous_run(self):
        """今天在网格点 t* 上作出的决策，必须与数据补齐后连续回测在 t* 上的决策完全一致"""
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            m1 = two_coin_market(Path(d1), n_days=300)
            latest = Ensemble(m1).latest_decision()
            m2 = two_coin_market(Path(d2), n_days=302)                 # 多两天：t* 的持有期已经结束
            seen = {}
            Ensemble(m2).run((None, None), on_step=lambda t, w, **_: seen.__setitem__(t, w.copy()))
            self.assertIn(latest["t"], seen)
            np.testing.assert_allclose(seen[latest["t"]], latest["weights"], atol=1e-12)
            self.assertEqual(latest["timestamp"].hour, 0)


class TestSummaryUpsert(unittest.TestCase):
    def test_partial_run_keeps_other_splits(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "summary.csv"
            write_summary(p, pd.DataFrame({"split": ["train", "val", "test"], "sharpe_ratio": [1.0, 2.0, 3.0]}))
            write_summary(p, pd.DataFrame({"split": ["val"], "sharpe_ratio": [2.5]}))
            out = pd.read_csv(p)
            self.assertEqual(list(out["split"]), ["train", "val", "test"])
            self.assertEqual(list(out["sharpe_ratio"]), [1.0, 2.5, 3.0])


class TestAccounting(unittest.TestCase):
    def test_hold_identity_vector_and_scalar_cost(self):
        w, pos = np.array([0.3, -0.2]), np.array([0.1, 0.0])
        ar, fund = np.array([0.02, -0.01]), np.array([0.001, -0.0005])
        for rate in (np.array([0.001, 0.002]), 0.0009):
            net, new_pos, turnover, cost = hold(w, pos, ar, fund, rate)
            exp_cost = float(np.abs(w - pos) @ rate) if np.ndim(rate) else 0.4 * 0.0009
            self.assertAlmostEqual(turnover, 0.4, places=12)
            self.assertAlmostEqual(cost, exp_cost, places=12)
            self.assertAlmostEqual(net, float(w @ ar - w @ fund - exp_cost), places=12)
            np.testing.assert_allclose(new_pos, w * (1 + ar) / (1 + net), atol=1e-12)

    def test_performance_matches_hand_computation(self):
        r = np.array([0.01, -0.02, 0.015, 0.0])
        m = performance(r, 365)
        eq = np.cumprod(1 + r)
        self.assertAlmostEqual(m["total_return"], eq[-1] - 1, places=12)
        e = np.r_[1.0, eq]
        self.assertAlmostEqual(m["max_drawdown"], (e / np.maximum.accumulate(e) - 1).min(), places=12)

    def test_funding_buckets_sum_and_last(self):
        t = pd.DatetimeIndex(["2021-01-01 00:00:00.004", "2021-01-01 02:00", "2021-01-01 04:00"])
        ms = (t - pd.Timestamp(0)) // pd.Timedelta("1ms")
        s = funding_buckets(ms, [0.001, 0.002, 0.004], how="sum")
        last = funding_buckets(ms, [0.001, 0.002, 0.004], how="last")
        self.assertAlmostEqual(s[pd.Timestamp("2021-01-01 00:00")], 0.003, places=12)
        self.assertAlmostEqual(last[pd.Timestamp("2021-01-01 00:00")], 0.002, places=12)
        self.assertAlmostEqual(s[pd.Timestamp("2021-01-01 04:00")], 0.004, places=12)


class TestLegacyFundingPath(unittest.TestCase):
    def test_data_loader_keeps_off_grid_settlements(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            t = pd.DatetimeIndex(["2022-11-10 00:00", "2022-11-10 02:00", "2022-11-10 04:00", "2022-11-10 06:00"])
            helpers.funding_frame(helpers.to_ms(t), [-0.02, -0.02, -0.02, -0.02]).to_csv(d / "SOLUSDT_funding.csv.gz", index=False)
            f = load_funding_rate("SOLUSDT", data_dir=d)
            self.assertAlmostEqual(f.loc["2022-11-10 00:00", "funding_settle"], -0.04, places=12)
            self.assertAlmostEqual(f.loc["2022-11-10 04:00", "funding_settle"], -0.04, places=12)
            self.assertAlmostEqual(f["funding_settle"].sum(), -0.08, places=12)


class TestConfigAndDefaults(unittest.TestCase):
    def test_shared_constants_have_one_source(self):
        for name in ("SYMBOLS", "DATA_DIR", "RESULTS_DIR", "LOOKBACK_BARS", "TRADING_FEE", "SLIPPAGE",
                     "REBALANCE_INTERVAL", "MAX_LEVERAGE", "INITIAL_CAPITAL"):
            self.assertIs(getattr(config_rl, name), getattr(config, name), name)

    def test_class_defaults_are_the_production_config(self):
        with tempfile.TemporaryDirectory() as d:
            e = Ensemble(two_coin_market(Path(d)))
            for k in ("target_vol", "smooth", "cost", "min_dqv", "band", "max_net", "decision_hour"):
                self.assertEqual(getattr(e, k), DEFAULT_CONFIG[k], k)

    def test_round6_requires_premium_data(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            helpers.simple_symbol(d, "AAAUSDT")
            helpers.simple_symbol(d, "BBBUSDT", phase=1.0)
            m = DynamicMarket(["AAAUSDT", "BBBUSDT"], data_dir=d, extras=True)   # 没有 *_premium.csv.gz
            with self.assertRaises(ValueError):
                Ensemble(m, budget=ROUND6)

    def test_result_dir_names(self):
        self.assertEqual(result_dir().name, "dyn60_tiered_liq50m_band0.005_g3_n0.5_tv0.045")
        self.assertEqual(result_dir(target_vol=0.20).name, "dyn60_tiered_liq50m_band0.005_g3_n0.5")
        self.assertEqual(result_dir(decision_hour=None, target_vol=0.20).name,
                         "dyn60_tiered_liq50m_band0.005_g3_n0.5_grid-legacy")
        self.assertEqual(result_dir("legacy16", "flat", 0, 0, None, None, target_vol=0.20).name, "legacy16_flat")


class TestLiveTiming(unittest.TestCase):
    def test_expected_decision_time(self):
        self.assertEqual(expected_decision_time("2026-09-29 05:56"), pd.Timestamp("2026-09-29 00:00"))
        self.assertEqual(expected_decision_time("2026-09-29 03:59"), pd.Timestamp("2026-09-28 00:00"))
        self.assertEqual(expected_decision_time("2026-09-29 04:00"), pd.Timestamp("2026-09-29 00:00"))
        self.assertEqual(expected_decision_time(pd.Timestamp("2026-09-29 12:00", tz="Asia/Shanghai")),
                         pd.Timestamp("2026-09-29 00:00"))

    def test_paper_equity_counts_only_since_start(self):
        df = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=4, freq="D"), "net": [-0.5, 0.1, -0.1, 0.1]})
        eq, peak = paper_trade.paper_equity(df, "2026-01-02")
        self.assertAlmostEqual(eq, 1.1 * 0.9 * 1.1, places=12)
        self.assertAlmostEqual(peak, 1.1, places=12)
        self.assertEqual(paper_trade.paper_equity(df, None), (1.0, 1.0))



class TestDefaultRunSkipsHeldOutTest(unittest.TestCase):
    """无参数运行不得计算或打印 2025-09 之后（测试集）的绩效。"""

    def test_selected_splits_keep_test_behind_flag(self):
        self.assertEqual(selected_splits(), ["train", "val"])
        self.assertEqual(selected_splits("train,val", evaluate_test=False), ["train", "val"])
        self.assertEqual(selected_splits("train,val", evaluate_test=True), ["train", "val", "test"])
        with self.assertRaises(ValueError):
            selected_splits("train,val,test", evaluate_test=False)

    def test_naming_test_in_splits_exits_without_running(self):
        def fail_run(*_a, **_k):
            raise AssertionError("run() should not be called")

        with patch.object(Ensemble, "run", fail_run):
            with self.assertRaises(SystemExit):
                ensemble_strategy.main(["--splits", "train,val,test"])

    def test_no_argument_run_does_not_score_after_2025_09(self):
        start = "2023-06-01"
        # 行情跨过 2025-09，这样若默认仍跑测试集，输出里一定会出现该区间的决策
        n_days = (pd.Timestamp("2026-01-15") - pd.Timestamp(start)).days + 1
        with tempfile.TemporaryDirectory() as raw, tempfile.TemporaryDirectory() as out:
            data = Path(raw)
            helpers.simple_symbol(data, "AAAUSDT", n_days=n_days, start=start, drift=0.0002, funding_rate=0.0001)
            helpers.simple_symbol(data, "BBBUSDT", n_days=n_days, start=start, phase=1.7,
                                  drift=-0.0001, funding_rate=0.0002)
            market = DynamicMarket(["AAAUSDT", "BBBUSDT"], data_dir=data)
            self.assertGreaterEqual(market.index.max(), pd.Timestamp("2025-09-01"))

            calls = []
            real_run = Ensemble.run

            def spy(self, split, on_step=None):
                start_end = ensemble_strategy.SPLITS[split] if isinstance(split, str) else split
                calls.append((split, start_end[0], start_end[1]))
                return real_run(self, split, on_step=on_step)

            buf = io.StringIO()
            with patch.object(ensemble_strategy, "DynamicMarket", lambda *a, **k: market), \
                 patch.object(ensemble_strategy, "OUT_DIR", Path(out)), \
                 patch.object(Ensemble, "run", spy), \
                 redirect_stdout(buf):
                ensemble_strategy.main([])

            text = buf.getvalue()
            self.assertNotIn("目标达成", text)
            self.assertNotIn("测试集", text)
            self.assertEqual([c[0] for c in calls], ["train", "val"])
            for split, _start, end in calls:
                self.assertIsNotNone(end)
                self.assertLessEqual(pd.Timestamp(end), pd.Timestamp("2025-08-31"))
            files = list(Path(out).rglob("*.csv"))
            self.assertGreaterEqual(len(files), 1)
            cutoff = pd.Timestamp("2025-09-01")
            for path in files:
                df = pd.read_csv(path)
                self.assertNotIn("test", set(df["split"]) if "split" in df.columns else set())
                if "timestamp" in df.columns and len(df):
                    self.assertLess(pd.to_datetime(df["timestamp"]).max(), cutoff)
                self.assertFalse(path.name.startswith("returns_test"))


class TestMLPDrawdownRule(unittest.TestCase):
    def test_drawdown_delever_is_opt_in(self):
        import position_manager as pm
        old = config.DRAWDOWN_DELEVER
        try:
            config.DRAWDOWN_DELEVER = False
            self.assertAlmostEqual(pm.calculate_dynamic_position(1.0, current_drawdown=0.30),
                                   pm.calculate_dynamic_position(1.0, current_drawdown=0.0), places=12)
            config.DRAWDOWN_DELEVER = True          # 旧行为：回撤超过上限后仓位压到 20%
            self.assertAlmostEqual(pm.calculate_dynamic_position(1.0, current_drawdown=0.30),
                                   0.2 * config.MAX_POSITION_SIZE, places=12)
        finally:
            config.DRAWDOWN_DELEVER = old


if __name__ == "__main__":
    unittest.main()
