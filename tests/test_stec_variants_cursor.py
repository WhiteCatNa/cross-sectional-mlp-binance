"""stec_variants_cursor 的结构变体：形状、按日隔离、损失（合成数据）"""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import stec_opt  # noqa: E402
import xs_seq_models as M  # noqa: E402
from stec_variants_cursor import VARIANTS, cascade_mse, listnet  # noqa: E402

N_IN, N_NODES, L, H = 5, 12, 20, M.HORIZON


def batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    day = torch.tensor([0] * 7 + [1] * 9 + [2] * 6)
    coin = torch.cat([torch.randperm(N_NODES, generator=g)[:k] for k in (7, 9, 6)])
    return torch.randn(len(day), L, N_IN, generator=g), day, coin, 3


class TestVariants(unittest.TestCase):
    def build(self, kind):
        torch.manual_seed(0)
        return VARIANTS[kind]['build'](N_IN, N_NODES, dict(stec_opt.BASE)).eval()

    def test_shapes_and_day_isolation(self):
        for kind in VARIANTS:
            m = self.build(kind)
            x, day, coin, nd = batch()
            out = m(x, day, coin, nd)
            self.assertEqual(out['pred'].shape, (len(day), H))
            x2 = x.clone()
            x2[day == 1] += 3.0                                    # 改动第 1 天的币，其他日的输出不应变
            out2 = m(x2, day, coin, nd)
            keep = day != 1
            torch.testing.assert_close(out['pred'][keep], out2['pred'][keep])
            self.assertFalse(torch.allclose(out['pred'][~keep], out2['pred'][~keep]))

    def test_xattn_uses_cross_section(self):
        m = self.build('v_stec_xattn')
        x, day, coin, nd = batch()
        x2 = x.clone()
        x2[1] += 3.0                                               # 同一天另一个币变了，第 0 条的输出应变
        self.assertFalse(torch.allclose(m(x, day, coin, nd)['pred'][0], m(x2, day, coin, nd)['pred'][0]))

    def test_losses(self):
        x, day, coin, nd = batch()
        y = torch.randn(len(day), H)
        y[0, 3] = float('nan')
        ok = torch.isfinite(y)
        for kind in VARIANTS:
            m = self.build(kind).train()
            out = m(x, day, coin, nd)
            loss = VARIANTS[kind]['loss'](kind, out, y, ok)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
        with torch.no_grad():
            self.assertAlmostEqual(float(cascade_mse('x', out, y, ok)), float(M.loss_fn('stec_tft', out, y, ok)), places=6)

    def test_listnet_prefers_correct_order(self):
        t = torch.arange(8.0)
        day = torch.zeros(8, dtype=torch.long)
        self.assertLess(float(listnet(t, t, day)), float(listnet(-t, t, day)))
        self.assertEqual(float(listnet(t[:3], t[:3], day[:3])), 0.0)  # 币太少的日子跳过


if __name__ == '__main__':
    unittest.main()
