"""横截面注意力模型的测试（合成数据）"""
import contextlib
import io
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import (CrossSectionalAttention, cross_sectional_target, predict_attention,  # noqa: E402
                   prepare_panel, train_attention)
from strategy import CrossSectionalMLPStrategy  # noqa: E402


class TestAttentionModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = CrossSectionalAttention(6).eval()
        self.x = torch.randn(4, 10, 6)
        self.mask = torch.ones(4, 10, dtype=torch.bool)
        self.mask[:, 3] = False

    def test_shape_and_permutation_equivariance(self):
        with torch.no_grad():
            y = self.model(self.x, self.mask)
            perm = torch.randperm(10)
            yp = self.model(self.x[:, perm], self.mask[:, perm])
        self.assertEqual(tuple(y.shape), (4, 10))
        self.assertTrue(torch.allclose(y[:, perm], yp, atol=1e-5), "打乱币的顺序，输出应同样打乱")

    def test_masked_coin_does_not_influence_others(self):
        x2 = self.x.clone()
        x2[:, 3] += 100.0
        with torch.no_grad():
            y, y2 = self.model(self.x, self.mask), self.model(x2, self.mask)
        keep = self.mask[0]
        self.assertTrue(torch.allclose(y[:, keep], y2[:, keep], atol=1e-5))

    def test_cross_sectional_target_demeans_over_valid_only(self):
        y = np.array([[0.01, 0.03, 9.9], [0.0, 0.02, 0.04]])
        mask = np.array([[True, True, False], [True, True, True]])
        out = cross_sectional_target(y, mask)
        np.testing.assert_allclose(out[0], [-0.01, 0.01, 0.0], atol=1e-12)
        np.testing.assert_allclose(out[1].sum(), 0.0, atol=1e-12)


class TestAttentionTraining(unittest.TestCase):
    def test_learns_a_cross_sectional_signal(self):
        """目标是第一个特征相对横截面均值的偏离：训练后留出时点上的预测应与目标高度相关"""
        rng = np.random.default_rng(0)
        torch.manual_seed(0)
        X = rng.normal(size=(400, 8, 4))
        y = 0.01 * (X[:, :, 0] - X[:, :, 0].mean(axis=1, keepdims=True)) + rng.normal(scale=0.002, size=(400, 8))
        mask = np.ones((400, 8), dtype=bool)
        yc = cross_sectional_target(y, mask)
        model = train_attention(X[:300], yc[:300], mask[:300], X[300:350], yc[300:350], mask[300:350],
                                epochs=40, verbose=False)
        pred = predict_attention(model, X[350:], mask[350:])
        self.assertGreater(np.corrcoef(pred.ravel(), yc[350:].ravel())[0, 1], 0.7)

    def test_strategy_end_to_end_with_attention(self):
        rng = np.random.default_rng(1)
        torch.manual_seed(1)
        index = pd.date_range("2022-01-01", periods=600, freq="4h")
        cols = CrossSectionalMLPStrategy().feature_cols
        data = {}
        for s in ("AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT"):
            df = pd.DataFrame(rng.normal(size=(600, len(cols))), index=index, columns=cols)
            df["return_next"] = rng.normal(scale=0.01, size=600)
            df.iloc[:5, 0] = np.nan                                     # 开头几行特征缺失
            data[s] = df
        strat = CrossSectionalMLPStrategy(model_type="attention")
        with contextlib.redirect_stdout(io.StringIO()):
            strat.train(data, train_end_date=index[500])
        preds = strat.predict_all(data)
        self.assertEqual(set(preds), set(data))
        self.assertTrue(all(np.isfinite(p).all() for p in preds.values()))
        self.assertTrue(all(p.index.min() == index[5] for p in preds.values()), "特征缺失的时点不应有预测")
        X, _, mask, _, _ = prepare_panel(data, cols, target_col=None)
        self.assertEqual(int(mask[:5].sum()), 0)


if __name__ == "__main__":
    unittest.main()
