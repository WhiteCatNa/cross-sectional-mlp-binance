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
from ensemble_strategy import ROUND5, Ensemble, metrics  # noqa: E402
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
        r5 = torch.randn(s.shape, dtype=s.dtype) * 0.05 * trade
        for kw in ({}, {'cov': cov, 'vol_target': 0.1}, {'cov': cov, 'vol_target': 0.1, 'r5': r5}):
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
        """combo：该族缩放到 10% + R5 -> 缩放到 20% -> 净敞口上限 -> 平滑 -> 按总仓位扣成本，取负夏普"""
        s, trade, r1, cost, cov = rand_inputs()
        r5 = torch.randn(s.shape, dtype=s.dtype) * 0.05 * trade + 0.3 * trade / trade.sum(1, keepdim=True)
        w = xs_sharpe.vol_scale(xs_models.portfolio_weights(s, trade), cov, 0.10)
        tot = xs_sharpe.cap_net(xs_sharpe.vol_scale(w + r5, cov, 0.20), 0.5)
        np.testing.assert_allclose(torch.einsum('bn,bnm,bm->b', tot, cov, tot).sqrt().numpy()
                                   [(tot.sum(1).abs() < 0.5 - 1e-9).numpy()], 0.20, rtol=1e-10)
        self.assertTrue((tot.sum(1).abs() <= 0.5 + 1e-12).all())
        ex = xs_sharpe.smooth_exec(tot, trade)
        dw = torch.cat([ex[:1], ex[1:] - ex[:-1]]).abs()
        net = (ex * r1).sum(1) - (dw * cost).sum(1)
        got = xs_sharpe.deploy_sharpe_loss(s, trade, r1, cost, cov, 0.1, r5=r5)
        self.assertAlmostEqual(float(got), float(-(net.mean() / net.std())), places=10)
        with self.assertRaises(ValueError):                                # combo 需要单位波动缩放
            xs_sharpe.deploy_sharpe_loss(s, trade, r1, cost, cov, None, r5=r5)

    def test_cap_net_matches_ensemble(self):
        rng = np.random.default_rng(3)
        W = rng.standard_normal((200, 7)) * 0.3 + rng.choice([-0.4, 0.0, 0.4], (200, 1))
        got = xs_sharpe.cap_net(torch.as_tensor(W), 0.5).numpy()
        for b in range(len(W)):
            np.testing.assert_allclose(got[b], Ensemble.cap_net(type('E', (), {'max_net': 0.5})(), W[b].copy()),
                                       atol=1e-12)
        self.assertGreater((np.abs(W.sum(1)) > 0.5).mean(), 0.3)          # 上限确实触发过
        np.testing.assert_array_equal(xs_sharpe.cap_net(torch.as_tensor(W), None).numpy(), W)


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


    def test_combo_simulation_matches_deployment_without_band(self):
        """round5 + 该族：R5 与模拟的目标权重 = Ensemble.target_weights；不调仓区间为 0 时执行权重逐日相同"""
        with tempfile.TemporaryDirectory() as d:
            m = random_walk_market(Path(d), n_days=400)
            p = build_panel(m, min_dqv=0)
            trade, cov = xs_sharpe.deploy_context(m, p, min_dqv=0)
            r5 = xs_sharpe.round5_unit_weights(m, p, trade, min_dqv=0)
            live = trade.sum(1) >= 2
            self.assertGreater(live.sum(), 200)
            self.assertGreater(np.abs(r5[live]).sum(1).min(), 0)
            self.assertEqual(np.abs(r5[~live]).sum(), 0)
            score = np.where(p.mask, np.random.default_rng(1).standard_normal(p.mask.shape), np.nan)
            e = xs_sharpe.LinearSignalEnsemble(m, target_vol=0.2, budget={**ROUND5, 'xs': 1}, min_dqv=0, band=0.0,
                                               signals={'xs': xs_nn_study.to_signal(m, p, score)})
            t = lambda a, dt=torch.float64: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)
            tw = xs_sharpe.target_weights(t(score), t(trade, torch.bool), t(cov), 0.10, t(r5)).numpy()
            for b in range(len(p.bars) - 300, len(p.bars), 7):
                np.testing.assert_allclose(tw[b], e.target_weights(p.bars[b])[0], atol=1e-6)
            ws = []
            dep = e.run((None, None), on_step=lambda **k: ws.append(k['w'].copy()))
            self.assertLess(dep['gross'].max(), 3.0)                      # 总杠杆上限没有生效
            pos = pd.Index(p.timestamps).get_indexer(pd.DatetimeIndex(dep['timestamp']))
            self.assertTrue((pos >= 0).all() and (np.diff(pos) == 1).all() and len(pos) > 50)
            args = (t(score[pos]), t(trade[pos], torch.bool), t(p.fwd[1][pos]), t(p.cost[pos]), t(cov[pos]))
            ex = xs_sharpe.smooth_exec(xs_sharpe.target_weights(*args[:2], args[4], 0.10, t(r5[pos])), args[1])
            np.testing.assert_allclose(ex.numpy(), np.array(ws), atol=1e-6)
            net, gross, c, to = (x.numpy() for x in xs_sharpe.simulate_net(*args, vol_target=0.10, r5=t(r5[pos]),
                                                                           parts=True))
            np.testing.assert_allclose(gross, dep['net'].values + dep['cost'].values, atol=1e-6)


class TestEvaluationWiring(unittest.TestCase):
    def test_ensemble_eval_deploy_classes_and_round5(self):
        """变体与 orig_linear 用 LinearSignalEnsemble、orig_rank 用 Ensemble；round5 列始终是原 Ensemble 的 round5"""
        with tempfile.TemporaryDirectory() as d:
            m = random_walk_market(Path(d), n_days=400)
            p = build_panel(m)
            score = np.where(p.mask, np.random.default_rng(1).standard_normal(p.mask.shape), np.nan)
            sig = xs_nn_study.to_signal(m, p, score)
            spans = {'train_oos': (str(p.timestamps[120].date()), str(p.timestamps[250].date())),
                     'val': (str(p.timestamps[250].date()), None)}
            old = xs_sharpe_study.PERIODS
            xs_sharpe_study.PERIODS = spans
            try:
                base_runs = {}
                lin = xs_sharpe_study.ensemble_eval(m, 'sharpe_lin', sig, xs_sharpe.LinearSignalEnsemble, 'linear',
                                                    base_runs)
                rank = xs_sharpe_study.ensemble_eval(m, 'orig_rank', sig, Ensemble, 'rank', base_runs)
            finally:
                xs_sharpe_study.PERIODS = old
            for rows, cls in ((lin, xs_sharpe.LinearSignalEnsemble), (rank, Ensemble)):
                for row in rows:
                    span = spans[row['period']]
                    solo = metrics(cls(m, target_vol=0.20, budget={'xs': 1}, signals={'xs': sig}).run(span))
                    combo = metrics(cls(m, target_vol=0.20, budget={**ROUND5, 'xs': 1}, signals={'xs': sig}).run(span))
                    r5 = metrics(Ensemble(m, target_vol=0.20).run(span))
                    self.assertAlmostEqual(row['solo_sharpe_ratio'], solo['sharpe_ratio'], places=12)
                    self.assertAlmostEqual(row['combo_sharpe_ratio'], combo['sharpe_ratio'], places=12)
                    self.assertAlmostEqual(row['round5_sharpe_ratio'], r5['sharpe_ratio'], places=12)
            # 线性与排序部署确实不同
            self.assertNotAlmostEqual(lin[0]['solo_sharpe_ratio'], rank[0]['solo_sharpe_ratio'], places=6)

    def test_round5_returns_aligned_and_causal(self):
        """round5_returns 在面板行 b 的值 = Ensemble.run 在 timestamps[b] 那一行的 net，且只依赖 label_end[1][b] 之前的价格"""
        with tempfile.TemporaryDirectory() as d:
            m = random_walk_market(Path(d), n_days=300)
            p = build_panel(m)
            base = xs_sharpe.round5_returns(m, p, None)
            run = Ensemble(m, target_vol=0.20).run((None, None))
            ref = pd.Series(run['net'].values, index=pd.DatetimeIndex(run['timestamp']))
            ok = np.isfinite(base)
            self.assertGreater(ok.sum(), 100)
            np.testing.assert_array_equal(base[ok], ref.loc[p.timestamps[ok]].values)
            b = int(np.flatnonzero(ok)[len(np.flatnonzero(ok)) // 2])
            cut = p.label_end[1][b]
            short = DynamicMarket(SYMS, data_dir=Path(d), end=str(cut))
            early = xs_sharpe.round5_returns(short, p, None)
            keep = ok & np.asarray(p.label_end[1] <= cut)
            self.assertTrue(keep[b])
            np.testing.assert_allclose(early[keep], base[keep], rtol=1e-10, atol=1e-14)

    def test_main_loads_market_only_until_val_end(self):
        calls = []
        old = xs_sharpe_study.DynamicMarket
        xs_sharpe_study.DynamicMarket = lambda *a, **k: calls.append((a, k)) or 'm'
        try:
            self.assertEqual(xs_sharpe_study.load_market(), 'm')
        finally:
            xs_sharpe_study.DynamicMarket = old
        self.assertEqual(calls[0][1]['end'], xs_sharpe_study.config.VAL_END)
        self.assertTrue(calls[0][1]['extras'])

    def test_interpretation_notes(self):
        info = pd.DataFrame({'variant': ['sharpe_lin'] * 3 + ['sharpe_combo'] * 2, 'best_step': [5, 30, 200, 10, 12]})
        text = xs_sharpe_study.interpretation_notes(info)
        self.assertIn('| sharpe_lin | 3 |', text)
        self.assertIn('| sharpe_combo | 2 |', text)
        self.assertIn('100%', text)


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
        """把重训时点之后才知道的标签、之后日期的 round5 目标权重全部换成垃圾，第一个重训时点的预测必须逐位不变"""
        with tempfile.TemporaryDirectory() as d:
            m = market(Path(d), 420, extras=False)
            p = build_panel(m)
            refit = xs_nn_study.REFITS[0]
            self.assertLess(p.timestamps[0], refit)
            self.assertGreater(p.timestamps[-1], refit)
            trade, cov = xs_sharpe.deploy_context(m, p)
            r5 = xs_sharpe.round5_unit_weights(m, p, trade)
            torch.set_num_threads(1)
            out = []
            for poison in (False, True):
                q = build_panel(m)
                r = r5.copy()
                if poison:
                    late = ~np.asarray(q.label_end[1] <= refit)
                    q.fwd[1][late] = np.random.default_rng(2).standard_normal(q.fwd[1][late].shape)
                    r[late] = 1.0
                xs_sharpe_study._S.update(p=q, trade=trade, cov=cov, r5=r)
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
                    'cost': np.full((n, N), 1e-4), 'cov': cov[s],
                    'r5': (rng.standard_normal((n, N)) * 0.02).astype(np.float32)}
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
