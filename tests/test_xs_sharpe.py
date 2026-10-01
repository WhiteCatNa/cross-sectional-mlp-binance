"""部署一致的夏普损失研究的回归测试（合成数据，不读项目 data/，不联网）"""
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
from ensemble_strategy import Ensemble  # noqa: E402
from universe import DynamicMarket  # noqa: E402
import xs_models  # noqa: E402
import xs_nn_study  # noqa: E402
import xs_sharpe  # noqa: E402
import xs_sharpe_study  # noqa: E402
from xs_features import build_panel  # noqa: E402

SYMS = ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT", "FFFUSDT"]


def market(d: Path, n_days=260, extras=True):
    for k, s in enumerate(SYMS):
        helpers.simple_symbol(d, s, n_days=n_days, phase=0.9 * k, drift=0.0002 * (k - 2),
                              funding_rate=0.0001 * (k + 1), with_extras=extras)
    return DynamicMarket(SYMS, data_dir=d, extras=extras)


def random_walk_market(d: Path, n_days=260, daily_vol=0.03, seed=0):
    """随机游走价格（日波动约 3%），使线性组合缩放到 20% 波动时总杠杆远低于上限"""
    rng = np.random.default_rng(seed)
    idx = helpers.bar_index(n_days)
    for k, s in enumerate(SYMS):
        close = 100 * np.exp(np.cumsum(rng.standard_normal(len(idx)) * daily_vol / np.sqrt(6)))
        helpers.write_symbol(d, s, helpers.klines_frame(idx, close), helpers.standard_funding(idx, 0.0001 * (k - 2)))
    return DynamicMarket(SYMS, data_dir=d)


def rand_inputs(T=40, N=7, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(T, N, generator=g, dtype=dtype)
    trade = torch.rand(T, N, generator=g) > 0.2
    r1 = torch.randn(T, N, generator=g, dtype=dtype) * 0.02 + 0.002 * s       # 打分有一点信息
    cost = torch.full((T, N), 1e-3, dtype=dtype)
    a = torch.randn(T, N, N, generator=g, dtype=dtype) * 0.3
    cov = a @ a.transpose(1, 2) + 0.05 * torch.eye(N, dtype=dtype)
    return s, trade, r1, cost, cov


class TestDeploySharpeLoss(unittest.TestCase):
    def test_weights_demeaned_unit_gross_and_masked(self):
        s, trade, *_ = rand_inputs()
        w = xs_models.portfolio_weights(s, trade)
        np.testing.assert_allclose(w.sum(1).numpy(), 0, atol=1e-12)
        np.testing.assert_allclose(w.abs().sum(1).numpy(), 1, atol=1e-12)
        self.assertTrue((w[~trade] == 0).all())
        # 部署用的 numpy 映射与损失里的 torch 映射相同
        sn = np.where(trade.numpy(), s.numpy(), np.nan)
        for b in range(len(sn)):
            np.testing.assert_allclose(xs_sharpe.linear_weights(sn[b]), w[b].numpy(), atol=1e-12)
        np.testing.assert_array_equal(xs_sharpe.linear_weights(np.array([1.0, np.nan])), [0.0, 0.0])

    def test_cost_makes_loss_worse(self):
        s, trade, r1, cost, cov = rand_inputs()
        free = xs_sharpe.deploy_sharpe_loss(s, trade, r1, cost * 0, cov, 0.1)
        paid = xs_sharpe.deploy_sharpe_loss(s, trade, r1, cost, cov, 0.1)
        double = xs_sharpe.deploy_sharpe_loss(s, trade, r1, cost, cov, 0.1, cost_mult=2.0)
        self.assertGreater(float(paid), float(free))
        self.assertGreater(float(double), float(paid))
        self.assertGreater(float(xs_sharpe.deploy_sharpe_loss(s, trade, r1, cost)),
                           float(xs_sharpe.deploy_sharpe_loss(s, trade, r1, cost * 0)))

    def test_gradient_flows(self):
        s, trade, r1, cost, cov = rand_inputs()
        base = torch.randn(len(s), dtype=s.dtype) * 0.01
        for kw in ({}, {'cov': cov, 'vol_target': 0.1}, {'cov': cov, 'vol_target': 0.1, 'base': base}):
            x = s.clone().requires_grad_(True)
            xs_sharpe.deploy_sharpe_loss(x, trade, r1, cost, **kw).backward()
            self.assertTrue(torch.isfinite(x.grad).all(), kw.keys())
            self.assertGreater(float(x.grad.abs().sum()), 0, kw.keys())

    def test_smoothing_formula(self):
        """exec_0 = w_0；exec_t = 0.5·w_t + 0.5·exec_{t−1}，不可交易的币当期为 0"""
        s, trade, *_ = rand_inputs(T=37)
        w = xs_models.portfolio_weights(s, trade)
        ex = xs_sharpe.smooth_exec(w, trade, 0.5).numpy()
        W, M = w.numpy(), trade.numpy()
        ref = np.zeros_like(W)
        ref[0] = W[0]
        for t in range(1, len(W)):
            ref[t] = np.where(M[t], 0.5 * W[t] + 0.5 * ref[t - 1], 0.0)
        np.testing.assert_allclose(ex, ref, atol=1e-12)
        # 全部可交易时就是 Ensemble 的平滑公式
        full = torch.ones_like(trade)
        ex = xs_sharpe.smooth_exec(w, full, 0.5).numpy()
        np.testing.assert_allclose(ex[1:], 0.5 * W[1:] + 0.5 * ex[:-1], atol=1e-12)

    def test_net_return_definition(self):
        s, trade, r1, cost, _ = rand_inputs(T=12)
        net, gross, c, to = xs_sharpe.simulate_net(s, trade, r1, cost, cost_mult=2.0, parts=True)
        ex = xs_sharpe.smooth_exec(xs_models.portfolio_weights(s, trade), trade)
        dw = torch.cat([ex[:1], ex[1:] - ex[:-1]]).abs()
        np.testing.assert_allclose(gross.numpy(), (ex * r1).sum(1).numpy(), atol=1e-12)
        np.testing.assert_allclose(net.numpy(), (gross - 2 * (dw * cost).sum(1)).numpy(), atol=1e-12)
        np.testing.assert_allclose(to.numpy(), dw.sum(1).numpy(), atol=1e-12)

    def test_vol_scaling_hits_target(self):
        s, trade, r1, cost, cov = rand_inputs()
        w = xs_sharpe.vol_scale(xs_models.portfolio_weights(s, trade), cov, 0.10)
        vol = torch.einsum('bn,bnm,bm->b', w, cov, w).sqrt()
        np.testing.assert_allclose(vol.numpy(), 0.10, rtol=1e-10)
        np.testing.assert_allclose(w.sum(1).numpy(), 0, atol=1e-12)        # 缩放不改变多空中性

    def test_combo_objective(self):
        s, trade, r1, cost, cov = rand_inputs()
        base = torch.randn(len(s), dtype=s.dtype) * 0.01
        net = xs_sharpe.simulate_net(s, trade, r1, cost, cov, 0.1)
        c = net / net.std() + base / base.std()
        got = xs_sharpe.deploy_sharpe_loss(s, trade, r1, cost, cov, 0.1, base=base)
        self.assertAlmostEqual(float(got), float(-(c.mean() / c.std())), places=10)


class TestDeployment(unittest.TestCase):
    def test_linear_signal_ensemble_outputs_linear_weights(self):
        with tempfile.TemporaryDirectory() as d:
            m = market(Path(d), extras=False)
            scores = np.tile(np.arange(m.N, dtype=float) ** 2, (m.T, 1))
            scores[:, 1] = np.nan                                         # 打分缺失的币不持仓
            e = xs_sharpe.LinearSignalEnsemble(m, budget={'xs': 1}, signals={'xs': scores}, max_net=None)
            t = e.decision_bars()[-1]
            c = e.context(t)
            self.assertEqual(len(c['idx']), m.N)
            raw = e.families['xs'][0](t, c)
            ok = np.isfinite(scores[t])
            exp = np.zeros(m.N)
            exp[ok] = scores[t, ok] - scores[t, ok].mean()
            exp /= np.abs(exp).sum()
            np.testing.assert_allclose(raw, exp, atol=1e-12)
            w, E = e.target_weights(t)                                     # 之后只差一个正的缩放
            np.testing.assert_allclose(w / np.abs(w).sum(), exp, atol=1e-12)
            # 原 Ensemble 仍是前后 30% 的排序映射
            self.assertEqual(len(np.unique(np.round(np.abs(Ensemble(m, budget={'xs': 1}, signals={'xs': scores})
                                                            .families['xs'][0](t, c) * c['vol30']), 12))), 2)

    def test_deploy_context_matches_ensemble(self):
        with tempfile.TemporaryDirectory() as d:
            m = market(Path(d), extras=False)
            p = build_panel(m)
            trade, cov = xs_sharpe.deploy_context(m, p)
            self.assertFalse((trade & ~p.mask).any())
            self.assertTrue(trade[-1].all())
            e = Ensemble(m)
            for b in (len(p.bars) - 1, len(p.bars) - 40):
                c = e.context(p.bars[b])
                np.testing.assert_array_equal(np.flatnonzero(trade[b]), np.intersect1d(c['idx'], np.flatnonzero(p.mask[b])))
                np.testing.assert_allclose(cov[b][np.ix_(c['idx'], c['idx'])], c['cov'], rtol=1e-6)

    def test_simulation_matches_deployment_without_band(self):
        """不调仓区间为 0 时：模拟的执行权重 = 部署的执行权重，模拟毛收益 = 部署净收益 + 成本（逐日精确）"""
        with tempfile.TemporaryDirectory() as d:
            m = random_walk_market(Path(d), n_days=400)
            p = build_panel(m, min_dqv=0)
            trade, cov = xs_sharpe.deploy_context(m, p, min_dqv=0)
            score = np.where(p.mask, np.random.default_rng(1).standard_normal(p.mask.shape), np.nan)
            e = xs_sharpe.LinearSignalEnsemble(m, target_vol=0.2, budget={'xs': 1}, min_dqv=0, band=0.0,
                                               signals={'xs': xs_nn_study.to_signal(m, p, score)})
            ws = []
            dep = e.run((None, None), on_step=lambda **k: ws.append(k['w'].copy()))
            pos = pd.Index(p.timestamps).get_indexer(pd.DatetimeIndex(dep['timestamp']))
            self.assertTrue((pos >= 0).all() and (np.diff(pos) == 1).all() and len(pos) > 50)
            self.assertGreater((dep['gross'] > 0).mean(), 0.5)
            self.assertLess(dep['gross'].max(), 3.0)                      # 总杠杆上限没有生效
            t = lambda a, dt=torch.float64: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)
            args = (t(score[pos]), t(trade[pos], torch.bool), t(p.fwd[1][pos]), t(p.cost[pos]), t(cov[pos]))
            s = torch.where(torch.isfinite(args[0]), args[0], torch.zeros_like(args[0]))
            tr = args[1] & torch.isfinite(args[0])
            ex = xs_sharpe.smooth_exec(xs_sharpe.vol_scale(xs_models.portfolio_weights(s, tr), args[4], 0.2), tr)
            # 协方差按 float32 存储，只差舍入误差
            np.testing.assert_allclose(ex.numpy(), np.array(ws), atol=1e-7)
            net, gross, c, to = (x.numpy() for x in xs_sharpe.simulate_net(*args, vol_target=0.2, parts=True))
            np.testing.assert_allclose(gross, dep['net'].values + dep['cost'].values, atol=1e-8)
            self.assertGreater(np.corrcoef(net, dep['net'].values)[0, 1], 0.99)


class TestWalkForward(unittest.TestCase):
    def test_inner_validation_min_days_and_purge(self):
        with tempfile.TemporaryDirectory() as d:
            p = build_panel(market(Path(d), 400, extras=False))
            refit = p.timestamps[300]
            tr, va = xs_sharpe.split_rows_min(p, refit, 1)
            self.assertEqual(len(va), xs_sharpe.MIN_INNER_DAYS)           # 20% 不足 90 天时取 90 天
            self.assertTrue((p.label_end[1][np.r_[tr, va]] <= refit).all())
            self.assertTrue((p.label_end[1][tr] <= p.timestamps[va[0]]).all())
            self.assertLess(tr.max(), va.min())
            # 20% 已超过最小天数时与 xs_nn_study.split_rows 完全相同
            for got, exp in zip(xs_sharpe.split_rows_min(p, refit, 1, min_days=5), xs_nn_study.split_rows(p, refit, 1)):
                np.testing.assert_array_equal(got, exp)
            with self.assertRaises(ValueError):
                xs_sharpe.split_rows_min(p, refit, 1, min_days=10_000)

    def test_training_uses_only_labels_known_at_refit(self):
        """把重训时点之后才知道的标签、round5 收益全部换成垃圾，第一个重训时点的预测必须逐位不变"""
        with tempfile.TemporaryDirectory() as d:
            m = market(Path(d), 420, extras=False)
            p = build_panel(m)
            refit = xs_nn_study.REFITS[0]
            self.assertLess(p.timestamps[0], refit)
            self.assertGreater(p.timestamps[-1], refit)
            trade, cov = xs_sharpe.deploy_context(m, p)
            base = np.random.default_rng(0).standard_normal(len(p.timestamps)) * 0.01
            torch.set_num_threads(1)
            out = []
            for poison in (False, True):
                q = build_panel(m)
                b = base.copy()
                if poison:
                    late = ~np.asarray(q.label_end[1] <= refit)
                    q.fwd[1][late] = np.random.default_rng(2).standard_normal(q.fwd[1][late].shape)
                    b[late] = 1.0
                xs_sharpe_study._S.update(p=q, trade=trade, cov=cov, base=b)
                v, i, seed, rows, pred, info = xs_sharpe_study._job(('sharpe_combo', 0, 0))
                self.assertTrue((q.timestamps[rows] >= refit).all())
                self.assertTrue(np.isfinite(pred[q.mask[rows]]).all())
                self.assertGreaterEqual(info['n_va'], xs_sharpe.MIN_INNER_DAYS)
                out.append(pred)
            np.testing.assert_array_equal(out[0], out[1])

    def test_every_variant_trains(self):
        rng = np.random.default_rng(0)
        B, N, F = 80, 8, 5
        X = rng.uniform(-1, 1, (B, N, F))
        r = 0.01 * X[:, :, 0] + 0.002 * rng.standard_normal((B, N))
        a = rng.standard_normal((B, N, N)) * 0.02
        cov = (a @ a.transpose(0, 2, 1) + 1e-3 * np.eye(N)).astype(np.float32)

        def blk(s):
            n = X[s].shape[0]
            return {'X': X[s], 'mask': np.ones((n, N), bool), 'trade': np.ones((n, N), bool), 'y': r[s], 'r1': r[s],
                    'cost': np.full((n, N), 1e-4), 'cov': cov[s], 'base': rng.standard_normal(n) * 0.01}
        tr, va = blk(slice(0, 60)), blk(slice(60, None))
        for name in xs_sharpe.VARIANTS:
            fit = xs_sharpe.fit_variant(name, tr, va, seed=0)
            pred = fit(X[60:], np.ones((20, N), bool))
            self.assertEqual(pred.shape, (20, N), name)
            self.assertTrue(np.isfinite(pred).all(), name)
            self.assertGreaterEqual(fit.info['best_step'], 1, name)
        # 没有 dropout：训练与推断模式下输出相同
        model = xs_models.PerCoin(xs_models._mlp([F, 32, 16], dropout=0.0))
        self.assertFalse(any(isinstance(mod, torch.nn.Dropout) for mod in model.modules()))

    def test_decide_uses_cumulative_tests(self):
        rows = []
        for v in xs_sharpe.VARIANTS:
            for period, solo in (('train_oos', 1.5 if v == 'sharpe_lin_vs' else 0.5), ('val', 0.3)):
                rows.append({'variant': v, 'period': period, 'solo_sharpe_ratio': solo, 'combo_sharpe_ratio': 1.0,
                             'round5_sharpe_ratio': 0.5, 'years': 2.49})
        ens = pd.DataFrame(rows + [{'variant': 'orig_rank', 'period': 'train_oos', 'solo_sharpe_ratio': 9.0,
                                    'combo_sharpe_ratio': 9.0, 'round5_sharpe_ratio': 0.5, 'years': 2.49}])
        text = xs_sharpe_study.decide(ens)
        self.assertIn('**sharpe_lin_vs**', text)                          # 诊断项不参与选择
        self.assertIn('13 个零能力策略', text)
        self.assertIn('**采用**', text)
        ens.loc[(ens.variant == 'sharpe_lin_vs') & (ens.period == 'train_oos'), 'solo_sharpe_ratio'] = 1.0
        self.assertIn('**不采用**', xs_sharpe_study.decide(ens))          # 1.0 < 13 个变体的门槛 ≈ 1.06


if __name__ == "__main__":
    unittest.main()
