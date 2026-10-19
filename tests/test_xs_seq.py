"""STEC + TFT 序列研究的回归测试（合成数据，不读项目 data/，不联网）"""
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from accounting import BARS_PER_DAY as D  # noqa: E402
from universe import DynamicMarket  # noqa: E402
from xs_features import build_panel  # noqa: E402
from xs_seq import CHANNELS, HORIZON, path_returns, sequences, step_features  # noqa: E402
import xs_seq_models as M  # noqa: E402
import xs_seq_study  # noqa: E402

SYMS = ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT", "FFFUSDT"]


def market(d: Path, n_days=260):
    for k, s in enumerate(SYMS):
        helpers.simple_symbol(d, s, n_days=n_days, phase=0.9 * k, drift=0.0002 * (k - 2),
                              funding_rate=0.0001 * (k + 1), with_extras=True)
    return DynamicMarket(SYMS, data_dir=d, extras=True)


class TestSequenceData(unittest.TestCase):
    def test_step_features_use_only_past_data(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            a, b = build_panel(market(Path(d1), 230)), build_panel(market(Path(d2), 260))
            Fa, Fb = step_features(a), step_features(b)
            self.assertEqual(Fa.shape[2], len(CHANNELS))
            np.testing.assert_array_equal(Fa, Fb[:len(Fa)])
            self.assertTrue(np.isfinite(Fb).all())

    def test_sequences_order_and_padding(self):
        F = np.arange(10, dtype=np.float32).reshape(10, 1, 1) * np.ones((10, 2, 3), np.float32)
        s = sequences(F, np.array([2, 9]), L=4)
        self.assertEqual(s.shape, (2, 2, 4, 3))
        np.testing.assert_array_equal(s[0, 0, :, 0], [0, 0, 1, 2])          # 第 -1 步补 0，时间升序
        np.testing.assert_array_equal(s[1, 1, :, 2], [6, 7, 8, 9])

    def test_path_returns_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            m = market(Path(d))
            p = build_panel(m)
            Y, known = path_returns(m, p.bars)
            b, i, h = len(p.bars) // 2, 2, 3
            t = p.bars[b]
            s, e = t + (h - 1) * D, t + h * D
            exp = m.settle_close[e, i] / m.close[s, i] - 1 - m.funding[s + 1:e + 1, i].sum()
            self.assertAlmostEqual(Y[b, i, h - 1], exp, places=12)
            self.assertTrue(np.isnan(Y[-1]).all())
            self.assertTrue(((known == p.label_end[7]) | (known.isna() & p.label_end[7].isna())).all())

    def test_zscore_paths(self):
        Y = np.array([[[1.0, 2.0], [3.0, np.nan], [5.0, 6.0]]])
        z = xs_seq_study.zscore_paths(Y, np.array([[True, True, False]]))
        np.testing.assert_allclose(z[0, :2, 0], [-1, 1])
        self.assertTrue(np.isnan(z[0, 2]).all() and np.isnan(z[0, :, 1]).all())   # 第 2 期只有 1 个有效币：无横截面信息


def toy_batch(days=2, coins=5, L=12, C=len(CHANNELS), seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(days * coins, L, C, generator=g)
    day = torch.arange(days).repeat_interleave(coins)
    coin = torch.arange(coins).repeat(days)
    return x, day, coin


class TestModels(unittest.TestCase):
    def test_shapes_and_params(self):
        x, day, coin = toy_batch()
        for kind in M.MODELS:
            model = M.build(kind, x.shape[2], 60).eval()
            self.assertEqual(tuple(model(x, day, coin, 2)['pred'].shape), (len(x), HORIZON), kind)
            self.assertLess(M.n_params(model), 50_000, kind)

    def test_graph_mixes_within_a_day_only(self):
        """stec_tft：同一天的币通过图互相影响，不同天之间不能有任何信息流"""
        torch.manual_seed(0)
        model = M.build('stec_tft', len(CHANNELS), 60).eval()
        x, day, coin = toy_batch()
        x2 = x.clone()
        x2[day == 1] += 3.0                                               # 改变第 2 天全部币的输入
        with torch.no_grad():
            a, b = model(x, day, coin, 2)['pred'], model(x2, day, coin, 2)['pred']
            torch.testing.assert_close(a[day == 0], b[day == 0])
            x3 = x.clone()
            x3[(day == 0) & (coin == 4)] += 3.0                               # 改变第 1 天的一个币
            c = model(x3, day, coin, 2)['pred']
        others = (day == 0) & (coin != 4)
        self.assertGreater(float((c[others] - a[others]).abs().max()), 1e-6)

    def test_tft_has_no_cross_coin_channel(self):
        torch.manual_seed(0)
        model = M.build('tft', len(CHANNELS), 60).eval()
        x, day, coin = toy_batch()
        x3 = x.clone()
        x3[0] += 3.0
        with torch.no_grad():
            torch.testing.assert_close(model(x, day, coin, 2)['pred'][1:], model(x3, day, coin, 2)['pred'][1:])

    def test_cascade_output_and_loss(self):
        torch.manual_seed(0)
        model = M.build('stec_tft', len(CHANNELS), 60).eval()
        x, day, coin = toy_batch()
        with torch.no_grad():
            out = model(x, day, coin, 2)
        k = M.CASCADE_SPLIT
        torch.testing.assert_close(out['pred'][:, :k], out['q1'][:, :k])
        torch.testing.assert_close(out['pred'][:, k:], out['q2'][:, k:])
        y, ok = torch.zeros(len(x), HORIZON), torch.ones(len(x), HORIZON, dtype=torch.bool)
        exp = M.CASCADE_LAMBDA[0] * (out['q1'][:, :k] ** 2).mean() + M.CASCADE_LAMBDA[1] * (out['q2'][:, k:] ** 2).mean()
        torch.testing.assert_close(M.loss_fn('stec_tft', out, y, ok), exp)
        y2 = y.clone()
        y2[:, -1] = float('nan')                                              # 无效标签（NaN）不计入、也不污染损失
        ok[:, -1] = False
        exp2 = M.CASCADE_LAMBDA[0] * (out['q1'][:, :k] ** 2).mean() + \
            M.CASCADE_LAMBDA[1] * (out['q2'][:, k:-1] ** 2).mean()
        torch.testing.assert_close(M.loss_fn('stec_tft', out, y2, ok), exp2)

    def test_fit_and_predict(self):
        rng = np.random.default_rng(0)
        B, N = 60, 6
        F = rng.standard_normal((B, N, len(CHANNELS))).astype(np.float32)
        mask = np.ones((B, N), bool)
        mask[:, 5] = False
        Yz = np.where(mask[..., None], rng.standard_normal((B, N, HORIZON)), np.nan)
        for kind in M.MODELS:
            predict = M.fit(kind, F, mask, Yz, np.arange(40), np.arange(40, 50), seed=0, max_epochs=2)
            scores, path = predict(np.arange(50, 60), return_path=True)
            self.assertTrue(np.isfinite(scores[:, :5]).all() and np.isnan(scores[:, 5]).all(), kind)
            np.testing.assert_allclose(scores[:, :5], path[:, :5].sum(axis=2), rtol=1e-6)
            self.assertLessEqual(predict.epochs, 2)


if __name__ == "__main__":
    unittest.main()


class TestStecformerParts(unittest.TestCase):
    def test_series_decomp(self):
        x = torch.randn(3, 20, 2)
        s, t = M.SeriesDecomp(7)(x)
        torch.testing.assert_close(s + t, x)
        c = torch.full((1, 20, 1), 2.5)
        torch.testing.assert_close(M.SeriesDecomp(7)(c)[1], c)              # 常数序列的趋势就是它自己

    def test_autocorrelation_finds_period(self):
        torch.manual_seed(0)
        ac = M.AutoCorrelation(4, 1)
        with torch.no_grad():                                               # Q、K 取恒等映射，只看时滞选择
            for lin in (ac.q, ac.k):
                lin.weight.copy_(torch.eye(4))
                lin.bias.zero_()
            t = torch.arange(64, dtype=torch.float32)
            x = torch.sin(2 * math.pi * t / 8).view(1, 64, 1).repeat(1, 1, 4)
            ac(x, x, x)
        self.assertTrue(all(int(d) % 8 == 0 for d in ac.last_delays[0]))   # 周期 8 的序列只会选 8 的倍数

    def test_stecformer_graph_within_day_and_cascade(self):
        torch.manual_seed(0)
        model = M.build('stecformer', len(CHANNELS), 60).eval()
        x, day, coin = toy_batch(L=20)
        x2 = x.clone()
        x2[day == 1] += 3.0
        with torch.no_grad():
            a, b = model(x, day, coin, 2), model(x2, day, coin, 2)
        torch.testing.assert_close(a['pred'][day == 0], b['pred'][day == 0])
        k = M.CASCADE_SPLIT
        torch.testing.assert_close(a['pred'][:, :k], a['q1'][:, :k])
        torch.testing.assert_close(a['pred'][:, k:], a['q2'][:, k:])


class TestForwardModelCache(unittest.TestCase):
    def test_saved_model_reloads_to_identical_predictions(self):
        import tempfile as tf
        import xs_seq_forward
        rng = np.random.default_rng(1)
        B, N = 50, 5
        F = rng.standard_normal((B, N, len(CHANNELS))).astype(np.float32)
        mask = np.ones((B, N), bool)
        Yz = rng.standard_normal((B, N, HORIZON))
        old = xs_seq_forward.MODEL_DIR
        with tf.TemporaryDirectory() as d:
            try:
                xs_seq_forward.MODEL_DIR = Path(d)
                for kind in ('stec_tft', 'stecformer'):
                    predict = M.fit(kind, F, mask, Yz, np.arange(30), np.arange(30, 40), seed=3, max_epochs=1)
                    torch.save(predict.model.state_dict(), Path(d) / f"{kind}_seed3.pt")
                    again = xs_seq_forward.load_predictor(kind, 3, F, mask)
                    np.testing.assert_allclose(again(np.arange(40, 50)), predict(np.arange(40, 50)), rtol=1e-6)
            finally:
                xs_seq_forward.MODEL_DIR = old

    def test_stec_tft_is_always_a_candidate(self):
        import xs_seq_forward
        self.assertIn('stec_tft', xs_seq_forward.candidates())
