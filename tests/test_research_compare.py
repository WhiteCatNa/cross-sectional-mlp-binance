"""描述性对比研究（stec_topk / loss_compare）的回归测试（合成数据，不读项目 data/，不联网）"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ensemble_strategy import Ensemble  # noqa: E402
from universe import DynamicMarket  # noqa: E402
from loss_compare import fit_mse  # noqa: E402
from stec_topk import TopK  # noqa: E402

SYMS = ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT", "FFFUSDT"]


def market(d: Path, n_days=260):
    for k, s in enumerate(SYMS):
        helpers.simple_symbol(d, s, n_days=n_days, phase=0.9 * k, drift=0.0002 * (k - 2), funding_rate=0.0001 * (k + 1))
    return DynamicMarket(SYMS, data_dir=d)


class TestTopK(unittest.TestCase):
    def test_top30_long_short_matches_deployment(self):
        """前 30% 多空必须与 Ensemble.xs_score（现行部署）逐位相同，stec_topk 的其他 k 才和部署口径可比"""
        with tempfile.TemporaryDirectory() as d:
            m = market(Path(d))
            scores = np.random.default_rng(0).standard_normal((m.T, m.N))
            kw = dict(budget={'xs': 1}, signals={'xs': scores}, target_vol=0.045)
            a = Ensemble(m, **kw).run((None, None))['net'].values
            b = TopK(m, 'p30', 'ls', **kw).run((None, None))['net'].values
            self.assertGreater(len(a), 10)
            np.testing.assert_array_equal(a, b)

    def _weights(self, m, k, mode):
        scores = np.tile(np.arange(m.N, dtype=float), (m.T, 1))     # 币的下标就是打分
        e = TopK(m, k, mode, budget={'xs': 1}, signals={'xs': scores}, max_net=None)
        t = e.decision_bars()[-1]
        c = e.context(t)
        self.assertEqual(len(c['idx']), m.N)
        return e.families['xs'][0](t, c)

    def test_long_only_selects_top_k(self):
        with tempfile.TemporaryDirectory() as d:
            m = market(Path(d))
            w = self._weights(m, 2, 'long')
            self.assertTrue((w[-2:] > 0).all())
            np.testing.assert_array_equal(w[:-2], 0.0)
            self.assertTrue((self._weights(m, 'all', 'long') > 0).all())
            self.assertTrue((self._weights(m, 10, 'long') > 0).all())      # k 超过可交易币数时取全部

    def test_long_short_clips_k_to_half(self):
        with tempfile.TemporaryDirectory() as d:
            m = market(Path(d))
            w = self._weights(m, 10, 'ls')                                 # 6 个币时每边最多 3 个
            self.assertTrue((w[3:] > 0).all() and (w[:3] < 0).all())
            w = self._weights(m, 1, 'ls')
            self.assertTrue(w[-1] > 0 and w[0] < 0)
            np.testing.assert_array_equal(w[1:-1], 0.0)

    def test_rejects_unknown_mode(self):
        with tempfile.TemporaryDirectory() as d:
            m = market(Path(d))
            with self.assertRaises(ValueError):
                TopK(m, 3, 'short', budget={'xs': 1}, signals={'xs': np.zeros((m.T, m.N))})


class TestMseTwin(unittest.TestCase):
    def _block(self, rng, b=40, n=6, f=5):
        trade = rng.random((b, n)) > 0.2
        X = rng.standard_normal((b, n, f)).astype(np.float32)
        r1 = 0.01 * X[:, :, 0] + 0.002 * rng.standard_normal((b, n))
        return {'X': X, 'trade': trade, 'r1': np.where(trade, r1, np.nan)}

    def test_deterministic_and_masked(self):
        rng = np.random.default_rng(1)
        tr, va = self._block(rng), self._block(rng)
        X, mask = va['X'], va['trade']
        p1, p2 = fit_mse(tr, va, seed=3)(X, mask), fit_mse(tr, va, seed=3)(X, mask)
        np.testing.assert_array_equal(p1, p2)
        self.assertTrue(np.isnan(p1[~mask]).all())
        self.assertTrue(np.isfinite(p1[mask]).all())

    def test_learns_a_simple_signal(self):
        """标签由第 0 个特征决定时，训练后的打分应与该特征正相关"""
        rng = np.random.default_rng(2)
        tr, va = self._block(rng, b=120), self._block(rng, b=60)
        pred = fit_mse(tr, va, seed=0)(va['X'], va['trade'])
        ok = va['trade']
        self.assertGreater(np.corrcoef(pred[ok], va['X'][:, :, 0][ok])[0, 1], 0.5)


if __name__ == "__main__":
    unittest.main()
