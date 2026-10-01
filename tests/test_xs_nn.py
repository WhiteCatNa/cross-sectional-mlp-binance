"""横截面神经网络研究的回归测试（合成数据，不读项目 data/，不联网）"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from accounting import BARS_PER_DAY as D  # noqa: E402
from ensemble_strategy import Ensemble  # noqa: E402
from universe import DynamicMarket  # noqa: E402
import xs_models  # noqa: E402
import xs_nn_study  # noqa: E402
from xs_features import FEATURES, build_panel, xs_rank  # noqa: E402

SYMS = ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT", "FFFUSDT"]


def market(d: Path, n_days=260, extras=True):
    for k, s in enumerate(SYMS):
        helpers.simple_symbol(d, s, n_days=n_days, phase=0.9 * k, drift=0.0002 * (k - 2),
                              funding_rate=0.0001 * (k + 1), with_extras=extras)
    return DynamicMarket(SYMS, data_dir=d, extras=extras)


class TestFeaturePanel(unittest.TestCase):
    def test_features_use_only_past_data(self):
        """数据多出 30 天时，重叠日期上的特征、可交易掩码、排名必须完全相同"""
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            short, long_ = build_panel(market(Path(d1), 230)), build_panel(market(Path(d2), 260))
            n = len(short.timestamps)
            self.assertTrue((long_.timestamps[:n] == short.timestamps).all())
            np.testing.assert_array_equal(short.mask, long_.mask[:n])
            np.testing.assert_allclose(short.raw, long_.raw[:n], rtol=0, atol=1e-12, equal_nan=True)
            np.testing.assert_allclose(short.X, long_.X[:n], rtol=0, atol=1e-12)

    def test_forward_return_label(self):
        with tempfile.TemporaryDirectory() as d:
            m = market(Path(d))
            p = build_panel(m)
            b, i = len(p.bars) // 2, 3
            t = p.bars[b]
            exp = m.settle_close[t + D, i] / m.close[t, i] - 1 - m.funding[t + 1:t + D + 1, i].sum()
            self.assertAlmostEqual(p.fwd[1][b, i], exp, places=12)
            self.assertEqual(p.label_end[1][b], m.index[t + D] + pd.Timedelta("4h"))
            self.assertTrue(np.isnan(p.fwd[7][-1]).all())            # 持有期超出数据末尾
            self.assertTrue(pd.isna(p.label_end[7][-1]))

    def test_all_features_present_and_ranked(self):
        with tempfile.TemporaryDirectory() as d:
            p = build_panel(market(Path(d)))
            self.assertEqual(p.raw.shape[2], len(FEATURES))
            self.assertTrue(p.mask[-1].all())
            self.assertTrue((np.abs(p.X) <= 1).all())
            self.assertTrue((p.X[~p.mask] == 0).all())
            # 合成数据带溢价与持仓量文件：永续合约特有特征在最后一天有值
            for name in ('fund_surprise', 'oi_chg_1d', 'ls_account', 'taker_ratio'):
                self.assertTrue(np.isfinite(p.feature(name)[-1]).all(), name)

    def test_xs_rank(self):
        raw = np.array([[[3.0], [1.0], [np.nan], [2.0], [9.0]]])
        mask = np.array([[True, True, True, True, False]])
        x = xs_rank(raw, mask)[0, :, 0]
        np.testing.assert_allclose(x, [1.0, -1.0, 0.0, 0.0, 0.0])


class TestModelsAndLosses(unittest.TestCase):
    def test_daily_rank_ic(self):
        y = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
        m = np.ones_like(y, dtype=bool)
        self.assertAlmostEqual(xs_models.daily_rank_ic(y * 10, y, m)[0], 1.0)
        self.assertAlmostEqual(xs_models.daily_rank_ic(-y, y, m)[0], -1.0)
        self.assertTrue(np.isnan(xs_models.daily_rank_ic(y, y, m, min_n=7)[0]))

    def test_listnet_loss_prefers_correct_order(self):
        y = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0]])
        v = torch.ones_like(y, dtype=torch.bool)
        good = xs_models.listnet_loss(y * 3, y, v)
        bad = xs_models.listnet_loss(-y * 3, y, v)
        self.assertLess(float(good), float(bad))
        # 无效的币不影响损失
        y2, v2 = torch.cat([y, torch.tensor([[99.0]])], 1), torch.cat([v, torch.tensor([[False]])], 1)
        self.assertAlmostEqual(float(xs_models.listnet_loss(torch.cat([y * 3, torch.tensor([[50.0]])], 1), y2, v2)),
                               float(good), places=6)

    def test_sharpe_objective_charges_turnover(self):
        torch.manual_seed(0)
        s = torch.randn(30, 6)
        m = torch.ones(30, 6, dtype=torch.bool)
        r = torch.randn(30, 6) * 0.01
        cheap = xs_models.sharpe_objective(s, m, r, torch.zeros(30, 6))
        dear = xs_models.sharpe_objective(s, m, r, torch.full((30, 6), 0.01))
        self.assertGreater(float(dear), float(cheap))
        w = xs_models.portfolio_weights(s, m)
        np.testing.assert_allclose(w.sum(1).numpy(), 0, atol=1e-6)
        np.testing.assert_allclose(w.abs().sum(1).numpy(), 1, atol=1e-6)

    def test_seed_ensemble_is_scale_free(self):
        a = np.array([[1.0, 2.0, 3.0, np.nan]])
        out = xs_models.ensemble_scores([a, 1000 * a[:, ::-1][:, [1, 2, 3, 0]]])
        self.assertTrue(np.isnan(out[0, 3]))
        np.testing.assert_allclose(out[0, :3], 0.0, atol=1e-12)   # 两个种子排序相反、尺度不同：平均后抵消

    def test_every_model_trains_and_predicts(self):
        rng = np.random.default_rng(0)
        B, N, F = 60, 8, 5
        X = rng.uniform(-1, 1, (B, N, F))
        r = 0.01 * X[:, :, 0] + 0.001 * rng.standard_normal((B, N))
        blk = lambda s: {'X': X[s], 'mask': np.ones((X[s].shape[0], N), bool), 'y': r[s], 'r1': r[s],
                         'cost': np.full((X[s].shape[0], N), 1e-3)}
        tr, va = blk(slice(0, 45)), blk(slice(45, None))
        for kind, fit in xs_models.FIT.items():
            pred = fit(tr, va, seed=0)(X[45:], np.ones((15, N), bool))
            self.assertEqual(pred.shape, (15, N), kind)
            self.assertTrue(np.isfinite(pred).all(), kind)


class TestWalkForward(unittest.TestCase):
    def test_training_labels_known_before_refit_and_purged(self):
        with tempfile.TemporaryDirectory() as d:
            p = build_panel(market(Path(d), 400, extras=False))
            refit = p.timestamps[300]
            for h in (1, 7):
                tr, va = xs_nn_study.split_rows(p, refit, h)
                self.assertTrue((p.label_end[h][np.r_[tr, va]] <= refit).all())
                self.assertTrue((p.label_end[h][tr] <= p.timestamps[va[0]]).all())
                self.assertLess(tr.max(), va.min())

    def test_prediction_windows_follow_refits(self):
        """第 i 个模型只预测 [REFITS[i], REFITS[i+1]) 内的决策日，且窗口首尾相接、不重叠"""
        class Stub:
            timestamps = pd.date_range("2021-06-01", "2025-08-31", freq="D")
        covered = []
        for i, r in enumerate(xs_nn_study.REFITS):
            rows = xs_nn_study.predict_rows(Stub, i)
            stamps = Stub.timestamps[rows]
            self.assertTrue((stamps >= r).all())
            if i + 1 < len(xs_nn_study.REFITS):
                self.assertTrue((stamps < xs_nn_study.REFITS[i + 1]).all())
            covered.extend(rows)
        self.assertEqual(len(covered), len(set(covered)))
        self.assertEqual(Stub.timestamps[min(covered)], xs_nn_study.REFITS[0])
        self.assertEqual(max(covered), len(Stub.timestamps) - 1)


class TestEnsembleSignalFamily(unittest.TestCase):
    def test_external_scores_long_top_short_bottom(self):
        with tempfile.TemporaryDirectory() as d:
            m = market(Path(d), extras=False)
            scores = np.tile(np.arange(m.N, dtype=float), (m.T, 1))     # 币的下标就是打分
            e = Ensemble(m, budget={'xs': 1}, signals={'xs': scores}, max_net=None)
            t = e.decision_bars()[-1]
            w, E = e.target_weights(t)
            self.assertTrue(E.all())
            k = int(round(0.3 * m.N))
            self.assertTrue((w[-k:] > 0).all() and (w[:k] < 0).all())
            np.testing.assert_allclose(w[k:-k], 0.0)
            self.assertNotIn('xs', Ensemble(m).families)               # 不传 signals 时族不变
            with self.assertRaises(ValueError):
                Ensemble(m, signals={'carry': scores})


if __name__ == "__main__":
    unittest.main()


class TestForwardBudgetRule(unittest.TestCase):
    def test_decide_requires_all_three(self):
        import forward_budgets
        base = {'sharpe_ratio': 1.0, 'max_drawdown': -0.05, 'cum_return': 0.03}
        good = {'sharpe_ratio': 1.2, 'max_drawdown': -0.04, 'cum_return': 0.04}
        self.assertTrue(all(ok for _, ok in forward_budgets.decide({'round5': base, 'trend1_carry2': good})))
        deeper = dict(good, max_drawdown=-0.06)
        self.assertFalse(all(ok for _, ok in forward_budgets.decide({'round5': base, 'trend1_carry2': deeper})))
        losing = dict(good, cum_return=-0.01)
        self.assertFalse(all(ok for _, ok in forward_budgets.decide({'round5': base, 'trend1_carry2': losing})))
