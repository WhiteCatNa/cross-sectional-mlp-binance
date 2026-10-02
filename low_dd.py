"""低回撤模式：在第五轮组合（ensemble_strategy.Ensemble）上叠加风控层，目标是回撤 < 5%、年化 10%~15%

不修改 ensemble_strategy.py，只继承 Ensemble，在它的回测循环里给目标仓位乘一个敞口系数：
1. 实际波动反馈：用基础仓位（乘系数前）过去 RV_DAYS 天的毛收益估计实际波动，
   实际波动高于 target_vol 时按比例降仓（事前协方差在行情突变时滞后）
2. 回撤减仓：回撤从过去 PEAK_DAYS 天的权益高点算起（会随时间复位，不会像历史高点那样永久触发），
   回撤在 dd_start 以内满仓，到 dd_full 时降到 dd_floor，中间线性
两个系数相乘。系数只用 close[t] 及之前已实现的收益，没有未来信息。

预注册的选择规则（写在看结果之前）：
- 只用训练集和验证集选择；测试集和 9 月之后的前向数据只做最终检查
- 候选须满足：验证集年化 >= 10%，训练集年化 > 0
- 在候选中选 max(|训练集最大回撤|, |验证集最大回撤|) 最小的；相差 0.5 个百分点以内时选训练集夏普高的
- 另外按组件汇总（开 vs 关的中位数），只有在多数设置下都降低回撤的组件才算有效，避免从大量组合里挑出偶然最好的

结论（2026-09-29，结果在 results/lowdd/）：不采用任何叠加层或新风险预算，低回撤模式 = 第五轮原配置 + 低目标波动
（python ensemble_strategy.py --target-vol 0.04，回撤优先时 0.03）。原因：
- 两个叠加层降低回撤主要靠降敞口，按单位波动算回撤没有改善（训练集 回撤/波动 中位 1.37 关 vs 1.45~1.52 开）
- 预注册规则的选择随调仓时刻翻转（04:00 网格选 套利+rv，00:00 网格选 趋势1+套利2 无叠加层）
- 选中的 趋势1+套利2 tv4% 在测试集 +3.9%/夏普 0.94/回撤 -4.9%，不如参照 第五轮 tv4% 的 +7.7%/1.62/-3.5%
- 仅调仓时刻不同，训练集回撤就在 -4.3%~-7.0% 之间，验证集年化 10.2%~12.6%：回撤 5% 附近的差异都在噪声内
"""
import argparse
import itertools
from dataclasses import dataclass, asdict
from typing import Dict, Optional

import numpy as np
import pandas as pd

import config_rl as config
from ensemble_strategy import Ensemble, metrics, H

OUT_DIR = config.RESULTS_DIR / "lowdd"
BUDGETS = {
    'round5': {'trend': 1, 'xsmom': 1, 'carry': 1},
    'carry2': {'trend': 1, 'xsmom': 1, 'carry': 2},
    'trend1_carry2': {'trend': 1, 'carry': 2},
    'carry_only': {'carry': 1},
}


@dataclass
class Overlay:
    rv_days: Optional[int] = 30  # None 关闭实际波动反馈
    rv_floor: float = 0.25
    peak_days: Optional[int] = 90  # None 关闭回撤减仓
    dd_start: float = 0.02
    dd_full: float = 0.04
    dd_floor: float = 0.25


class LowDDEnsemble(Ensemble):
    def __init__(self, market, overlay: Overlay = None, **kw):
        super().__init__(market, **kw)
        self.overlay = overlay or Overlay(rv_days=None, peak_days=None)

    def exposure(self, equity: list, shadow: list) -> float:
        o, mult = self.overlay, 1.0
        if o.rv_days and len(shadow) >= 10:
            rv = np.std(shadow[-o.rv_days:]) * np.sqrt(365 * 6 / H)
            if rv > 0:
                mult *= float(np.clip(self.target_vol / rv, o.rv_floor, 1.0))
        if o.peak_days:
            window = equity[-(o.peak_days * 6 // H + 1):]
            dd = 1 - equity[-1] / max(window)
            if dd > o.dd_start:
                frac = min((dd - o.dd_start) / (o.dd_full - o.dd_start), 1.0)
                mult *= 1 - frac * (1 - o.dd_floor)
        return mult

    def _decide(self, t, prev_w, pos):
        """顺序：平滑（用自己保存的未缩放状态，忽略 prev_w）-> 乘敞口系数 -> 不调仓区间 -> 不可交易清仓。
        区间必须在乘系数之后判断：它把"保持不动"的币设成当前持仓 pos（已缩放），若先判断区间再乘系数，
        这些币每步都会被再乘一次系数、在不交易时持续缩水"""
        band, self.band = self.band, 0.0
        try:
            base, E = super()._decide(t, self._u, pos)               # 只做平滑和清仓
        finally:
            self.band = band
        mult = self.exposure(self._equity, self._shadow)
        w = base * mult
        if self.band > 0:
            keep = np.abs(w - pos) < self.band
            w = np.where(keep, pos, w)
        w[~E] = 0.0
        self._u = w / mult                                           # 平滑状态 = 区间/清仓之后、除掉系数，与 Ensemble 在系数为 1 时完全一致
        self._mults.append(mult)
        return w, E

    def run(self, split, on_step=None) -> pd.DataFrame:
        """用 Ensemble.run 的回测循环与记账，只经 _decide 与 on_step 接入；overlay 全关时逐位复现 Ensemble.run"""
        self._u, self._equity, self._shadow, self._mults = None, [1.0], [], []

        def track(**kw):
            self._equity.append(self._equity[-1] * (1 + kw['net']))
            self._shadow.append(float(self._u @ kw['ar'] - self._u @ kw['fund']))  # 未缩放仓位的毛收益，估计实际波动
            if on_step is not None:
                on_step(**kw)

        df = super().run(split, on_step=track)
        df['mult'] = self._mults[:len(df)]
        return df


def build_market():
    from universe import DynamicMarket
    from download import SYMBOLS
    return DynamicMarket(SYMBOLS, extras=False)


BASE_KW = dict(cost='tiered', min_dqv=50e6, band=0.005)  # 第五轮的币池、成本、不调仓区间


def check_consistency(market) -> float:
    """overlay 全关时应与 Ensemble.run 逐位一致；ensemble_strategy 改动循环时这里会报出差异"""
    a = Ensemble(market, target_vol=0.2, max_net=0.5, **BASE_KW).run('val')['net'].values
    b = LowDDEnsemble(market, target_vol=0.2, max_net=0.5, **BASE_KW).run('val')['net'].values
    return float(np.max(np.abs(a - b)))


def yearly_mdd(df: pd.DataFrame) -> Dict[int, float]:
    out = {}
    for y, g in df.groupby(pd.to_datetime(df['timestamp']).dt.year):
        e = np.concatenate([[1.0], np.cumprod(1 + g['net'].values)])
        out[int(y)] = float((e / np.maximum.accumulate(e) - 1).min())
    return out


def sweep(market) -> pd.DataFrame:
    overlays = {
        'none': Overlay(rv_days=None, peak_days=None),
        'rv': Overlay(peak_days=None),
        'dd': Overlay(rv_days=None),
        'rv+dd': Overlay(),
    }
    rows = []
    for (bname, budget), max_net, (oname, ov), tv in itertools.product(
            BUDGETS.items(), [0.5, 0.25, 0.1], overlays.items(), [0.04, 0.05, 0.06, 0.07, 0.08, 0.10]):
        ens = LowDDEnsemble(market, overlay=ov, target_vol=tv, max_net=max_net, budget=budget, **BASE_KW)
        row = {'budget': bname, 'max_net': max_net, 'overlay': oname, 'target_vol': tv}
        for s in ['train', 'val']:
            x = metrics(ens.run(s))
            row.update({f'{s}_ann': x['annual_return'], f'{s}_sharpe': x['sharpe_ratio'],
                        f'{s}_mdd': x['max_drawdown'], f'{s}_vol': x['volatility']})
        rows.append(row)
    return pd.DataFrame(rows)


def select(res: pd.DataFrame) -> pd.Series:
    """预注册规则"""
    cand = res[(res.val_ann >= 0.10) & (res.train_ann > 0)].copy()
    cand['worst_mdd'] = np.maximum(cand.train_mdd.abs(), cand.val_mdd.abs())
    best = cand.worst_mdd.min()
    near = cand[cand.worst_mdd <= best + 0.005]
    return near.sort_values('train_sharpe', ascending=False).iloc[0]


def main():
    p = argparse.ArgumentParser(description="低回撤模式")
    p.add_argument('--sweep', action='store_true', help='跑参数网格并按预注册规则选择（只用训练/验证集）')
    p.add_argument('--final', action='store_true', help='用选定配置跑训练/验证/测试集（测试集只看一次）')
    args = p.parse_args()
    market = build_market()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    diff = check_consistency(market)
    print(f"一致性检查（overlay 关闭 vs Ensemble.run）：最大逐步差 {diff:.2e}")
    assert diff < 1e-12, "LowDDEnsemble.run 与 Ensemble.run 不一致，ensemble_strategy 的回测循环可能已改动"

    if args.sweep:
        res = sweep(market)
        res.to_csv(OUT_DIR / "sweep.csv", index=False)
        pick = select(res)
        pick.to_csv(OUT_DIR / "selected.csv", header=['value'])
        print(pick.to_string())


if __name__ == "__main__":
    main()
