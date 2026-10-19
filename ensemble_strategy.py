"""多策略族、参数分散的风险等权组合（规则版，可做空）

三个策略族，每族内部用多组参数等权（减少只挑一组"最好参数"的选择偏差）：
- trend  时间序列趋势：sign(过去 L 天收益)，L ∈ {30,60,90,120}；均线交叉 (10,50)/(20,100)/(30,150)
- xsmom  横截面动量：过去 L 天收益 / 单币波动，横截面去均值、多空中性，L ∈ {30,60,90}
- carry  资金费套利：做多过去 d 天资金费最低的 k 个币、做空最高的 k 个，(d,k) ∈ {(3,5),(7,5),(14,5),(7,3)}
         （k 按 16 币时的比例随可交易币数缩放：5/16、3/16；16 币时与原定义完全相同）
         回看窗口里任一 4h 桶没有资金费数据（NaN）的币不参与本期排序，缺失不会被当成 0 去做多。
         其他策略族仍可能持有它：持有期只加总已观测到的结算，没观测到的桶按 0 计入盈亏（不臆造收付，净收益保持有限）
每个成员与每个族都先缩放到 10% 年化波动，三族相加后整体缩放到 TARGET_VOL，再对目标仓位做指数平滑（SMOOTH）。

币池（--universe）：
- legacy16  rl_environment.load_market()：16 币时间交集，与 RL 环境完全一致
- dyn16 / dyn60  universe.DynamicMarket：动态币池，允许晚上市/下架；每个决策点只在可交易币上计算信号与协方差，
  不可交易（下架、流动性不足、上市未满 150 天）的币当期清仓
成本（--cost）：flat = 手续费 + 统一滑点；tiered = 手续费 + 按过去 30 天日成交额分档的滑点（universe.SLIPPAGE_TIERS）

默认配置：dyn60 + tiered + 日成交额 >= 5000 万 + 不调仓区间 0.5% + 净敞口 <= 50%（第五轮），
          风险预算 --preset round5 = 三族等权（默认）；--preset round6 = 趋势 1 + 资金费套利 2 + 资金费意外 1
          （第六轮：训练/验证夏普 1.26 / 2.20，但测试集 0.79 < 第五轮 1.80，按"新方案须在样本外胜出"未替换默认）
复现早期 16 币版本：--universe legacy16 --cost flat --min-dqv 0 --band 0 --max-net -1

时间约定与成本口径与 rl_environment.TradingEnvironment 一致：close[t] 决策（只用 <=t 的数据），
持有到 close[t+H]，持有期资金费按真实结算点计入，成本 = 换手 ×(手续费+滑点)，总杠杆 <= MAX_LEVERAGE。

子策略与参数只按训练/验证集选择；测试集只用于事先指定候选的最终评估。
命令行默认只跑 train,val。测试集（2025-09 之后）和「目标达成」打印都要显式 --evaluate-test，默认关闭。
"""
import argparse
import warnings
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd

import config_rl as config
from accounting import BAR, BARS_PER_DAY as D, hold, performance
from rl_environment import load_market
from universe import DynamicMarket, SLIPPAGE_TIERS

OUT_DIR = config.RESULTS_DIR / "ensemble"
ROUND5 = {'trend': 1, 'xsmom': 1, 'carry': 1}                     # 第五轮：三族等权
ROUND6 = {'trend': 1, 'carry': 2, 'funding_surprise': 1}          # 第六轮：去掉横截面动量，套利加倍，加入资金费意外
PRESETS = {'round5': ROUND5, 'round6': ROUND6}
FEE = config.TRADING_FEE + config.SLIPPAGE
H = config.REBALANCE_INTERVAL
# 决策 K 线的开盘时刻（UTC）：在这根 K 线收盘（04:00 UTC）时按收盘价调仓，训练/验证/测试/前向/模拟盘都用它
DECISION_HOUR_UTC = 0
# 研究阶段（README 里训练/验证/测试与稳健性、差距诊断、神经网络研究的数字）使用的目标波动；复现这些结果的脚本显式传入它
RESEARCH_TARGET_VOL = 0.20
# 生产配置的唯一来源：Ensemble 的构造默认值、命令行默认值、forward_test / paper_trade 都取自这里。
# target_vol 0.045（2026-10-01）：用户要求回撤 10% 以内；在训练/验证集上按事先定的规则（两段最大回撤都 <= 8%、
# 给样本外留 2 个百分点余量）取最大的目标波动，见 README"低回撤配置"
DEFAULT_CONFIG = dict(target_vol=0.045, smooth=0.5, unit_vol=0.10, cost='tiered', min_dqv=50e6, band=0.005,
                      max_gross=None, max_net=0.5, budget=None, decision_hour=DECISION_HOUR_UTC)
SPLITS = {'train': (None, config.TRAIN_END), 'val': (config.TRAIN_END, config.VAL_END), 'test': (config.VAL_END, None)}
# 无参数运行只看训练/验证。测试集是 VAL_END（2025-08-31）之后的区间，不进默认值。
DEFAULT_SPLITS = 'train,val'


class Ensemble:
    CARRY_SPEC = ((3, 5 / 16), (7, 5 / 16), (14, 5 / 16), (7, 3 / 16))

    def __init__(self, market, target_vol: float = DEFAULT_CONFIG['target_vol'],
                 smooth: float = DEFAULT_CONFIG['smooth'], unit_vol: float = DEFAULT_CONFIG['unit_vol'],
                 cost: str = DEFAULT_CONFIG['cost'], min_dqv: float = DEFAULT_CONFIG['min_dqv'],
                 band: float = DEFAULT_CONFIG['band'], max_gross: float = DEFAULT_CONFIG['max_gross'],
                 max_net: float = DEFAULT_CONFIG['max_net'], budget: Dict[str, float] = DEFAULT_CONFIG['budget'],
                 decision_hour: Optional[int] = DEFAULT_CONFIG['decision_hour'],
                 signals: Optional[Dict[str, np.ndarray]] = None):
        """budget:  各策略族的风险预算（族名 -> 权重），默认 ROUND5（三族等权）
        decision_hour: 决策 K 线的开盘时刻（UTC 小时，默认 0）；每个区间的第一个决策对齐到这个时刻，之后每 H 根一次。
                 None 表示旧网格（第一个决策取区间起点之后的第一根 K 线：训练集落在 00:00，验证/测试集落在 04:00）
        默认值即生产配置（DEFAULT_CONFIG）。legacy16（rl_environment.MarketArrays）没有成交额，须显式传 cost='flat', min_dqv=0
        min_dqv: 只交易过去 30 天日成交额中位数 >= min_dqv 的币（需动态币池）
        band:    单币目标权重与当前持仓差小于 band 时不调（不可交易的币仍强制清仓）
        max_gross / max_net: 总杠杆 / 净敞口上限（None 表示总杠杆用 MAX_LEVERAGE、净敞口不限）
        signals: 外部横截面打分 {族名: [T, N] 数组，NaN 表示无打分}（如 xs_nn_study 的走步预测），
                 每个作为一个只含 xs_score 成员的策略族；只有在 budget 里给了权重才会使用"""
        self.m = market
        self.index, self.close, self.funding = market.index, market.close, market.funding
        self.settle = getattr(market, 'settle_close', market.close)
        self.logp = np.log(self.close)
        self.T, self.N = self.close.shape
        self.target_vol, self.smooth, self.unit_vol = target_vol, smooth, unit_vol
        self.dynamic = hasattr(market, 'eligible')
        if cost == 'tiered' and not self.dynamic:
            raise ValueError("tiered 成本需要动态币池（dyn16 / dyn60）提供成交额")
        self.cost = cost
        if min_dqv > 0 and not self.dynamic:
            raise ValueError("min_dqv 需要动态币池（dyn16 / dyn60）提供成交额")
        self.min_dqv, self.band = min_dqv, band
        self.max_gross = config.MAX_LEVERAGE if max_gross is None else max_gross
        self.max_net = max_net
        self.decision_hour = decision_hour
        self.families: Dict[str, list] = {
            'trend': [self.tsmom(L) for L in (30, 60, 90, 120)]
                     + [self.ma_cross(f, sl) for f, sl in ((10, 50), (20, 100), (30, 150))],
            'xsmom': [self.xs_momentum(L) for L in (30, 60, 90)],
            'carry': [self.carry(d, frac) for d, frac in self.CARRY_SPEC],
        }
        if hasattr(market, 'premium'):
            self.families['funding_surprise'] = [self.funding_surprise()]
        for name, scores in (signals or {}).items():
            if name in self.families:
                raise ValueError(f"外部打分的族名 {name} 与内置策略族重名")
            self.families[name] = [self.xs_score(scores)]
        self.budget = dict(ROUND5 if budget is None else budget)
        missing = [k for k, v in self.budget.items() if v and k not in self.families]
        if missing:
            raise ValueError(f"风险预算里的策略族 {missing} 不可用（funding_surprise 需要 DynamicMarket(extras=True)）")
        if self.budget.get('funding_surprise') and not np.isfinite(market.premium).any():
            raise ValueError("funding_surprise 需要溢价指数数据，但当前数据目录里没有（data_live/ 不含 *_premium.csv.gz）")

    # ---------------------------------------------------------- 时点上下文（均只看 <= t）
    def context(self, t):
        """可交易子集 E 及其日收益矩阵；窗口内有缺失的币剔除（协方差需要完整样本）

        最近 60 个日收益（t, t-D, …, t-60D 的差分）必须全部有限，否则该币当期离开整个币池：
        所有策略族和协方差都看不到它，权重被清成 0。缺口愈合、这 60 个日收益再次全部有限之后，
        下一决策点可以回来，所以币会在币池边界上进出。这是币池规则，本修复不改它。

        信号层是另一条规则，只作用于回看比这 60 天更长、或窗口内有非有限价格的成员
        （横截面动量 90 日、趋势 90/120 日、慢均线 100/150 日，以及任何未满长度的窗口）：
        该成员的信号为 NaN，这个币不进入该成员的横截面排序，权重为 0；币仍留在币池里，
        其它成员照常使用。两条规则不合并：60 日内的日收益缺口继续剔除整币，而不是改成“只剔这个信号”。
        """
        E = self.m.eligible(t) if self.dynamic else np.ones(self.N, dtype=bool)
        if self.min_dqv > 0:
            E = E & (self.m.daily_quote_volume(t) >= self.min_dqv)
        i = t - D * np.arange(61)[::-1]
        i = i[i >= 0]
        daily = np.diff(self.logp[i], axis=0)                     # 最近 60 天
        E = E & np.isfinite(daily).all(axis=0) & np.isfinite(self.logp[t])
        idx = np.flatnonzero(E)
        d60 = daily[:, idx]
        vol30 = np.maximum(d60[-30:].std(axis=0) * np.sqrt(365), 0.05)  # 下限 5% 年化，防止价格停滞的币被除以 ~0 放大
        return {'E': E, 'idx': idx, 'd60': d60, 'vol30': vol30, 'cov': np.cov(d60, rowvar=False) * 365
                if len(idx) > 1 else np.eye(len(idx)) * 1e-4}

    @staticmethod
    def scale(w, cov, target, max_gross):
        if not np.any(w):
            return w
        w = w * (target / np.sqrt(max(w @ cov @ w, 1e-12)))
        g = np.abs(w).sum()
        return w * (max_gross / g) if g > max_gross else w

    def past_ret(self, t, days, idx):
        """恰好 days 天的对数收益：logp[t] - logp[t - D*days]。

        回看不够（t < D*days，不把起点裁到第 0 根）或闭区间 [t - D*days, t] 里有任一非有限价格时，
        该币为 NaN。缺失不填 0：填成 0 再做横截面去均值会变成多头或空头。
        """
        idx = np.asarray(idx)
        out = np.full(len(idx), np.nan)
        span = D * days
        if len(idx) == 0 or t < span:
            return out
        window = self.logp[t - span:t + 1, idx]
        ok = np.isfinite(window).all(axis=0)
        out[ok] = self.logp[t, idx][ok] - self.logp[t - span, idx][ok]
        return out

    def mean_log_price(self, t, days, idx):
        """对数价格在恰好 D*days 根 K 线上的均值（含 t，从 t - D*days + 1 到 t）。

        窗口不许变短：历史不足 D*days 根，或窗口内有任一非有限价格，该币为 NaN。
        不用 nanmean（它会跳过缺失、把窗口悄悄缩短），也不把起点裁到 0。
        """
        idx = np.asarray(idx)
        out = np.full(len(idx), np.nan)
        n = D * days
        if len(idx) == 0 or t + 1 < n:
            return out
        window = self.logp[t - n + 1:t + 1, idx]
        ok = np.isfinite(window).all(axis=0)
        if np.any(ok):
            out[ok] = window[:, ok].mean(axis=0)
        return out

    # ---------------------------------------------------------- 子策略（t, ctx -> 子集 E 上的原始权重）
    def tsmom(self, days):
        def fn(t, c):
            r = self.past_ret(t, days, c['idx'])
            # 时间序列信号没有横截面排序。NaN 表示这个成员不持有该币（权重 0），
            # 不是把缺失收益填成 0 再取 sign。真实的 0 收益仍然是 sign 0。
            out = np.zeros(len(c['idx']))
            ok = np.isfinite(r)
            out[ok] = np.sign(r[ok])
            return out / c['vol30']
        return fn

    def ma_cross(self, fast_days, slow_days):
        def fn(t, c):
            diff = self.mean_log_price(t, fast_days, c['idx']) - self.mean_log_price(t, slow_days, c['idx'])
            out = np.zeros(len(c['idx']))
            ok = np.isfinite(diff)
            out[ok] = np.sign(diff[ok])
            return out / c['vol30']
        return fn

    def xs_momentum(self, days):
        """横截面动量。收益为 NaN 的币不进入这一期排序（权重 0），不去均值。

        每个回看各自排序：90 日窗口有缺口只剔出 90 日这个成员，30/60 日不受影响。
        """
        def fn(t, c):
            s = self.past_ret(t, days, c['idx']) / c['vol30']
            w = np.zeros(len(c['idx']))
            ok = np.isfinite(s)
            if int(ok.sum()) < 2:
                return w
            x = s[ok] - s[ok].mean()
            a = np.abs(x).sum()
            if a > 0:
                w[ok] = x / a
            return w
        return fn

    def carry(self, days, frac):
        """资金费套利。k 仍按全部可交易币数缩放。回看窗口没有完整资金费观测的币不参与排序；
        观测到的币不够同时排成多空两侧时，这个成员空仓，而不是用缺失值去补齐名额。"""
        def fn(t, c):
            n = len(c['idx'])
            k = max(1, int(round(frac * n)))
            w = np.zeros(n)
            if n < 2 * k:
                return w
            window = self.funding[max(t - D * days + 1, 0):t + 1, c['idx']]
            ok = np.isfinite(window).all(axis=0)
            if int(ok.sum()) < 2 * k:
                return w
            # 全部可交易币都有数据时，与原先 np.argsort(window.sum(0)) 的并列次序相同
            observed = window[:, ok].sum(axis=0)
            order = np.flatnonzero(ok)[np.argsort(observed)]
            w[order[:k]], w[order[-k:]] = 1.0, -1.0
            return w / c['vol30']
        return fn

    def funding_surprise(self, frac=5 / 16):
        """资金费"意外"：近 1 天平均溢价指数（下一次资金费的预测）减去过去 7 天资金费按 4h 桶的平均。
        意外为正（资金费在升温）的币做空、为负的做多；按 1/波动加权。第六轮研究选出，只用 <= t 的数据。
        单位注意：后一项是每个 4h 桶的平均，对 8 小时结算的币约为每次结算费率的一半、对 4 小时结算的币等于每次费率，
        两项并不同单位。研究结论针对的正是这个定义，因此保持原样，只在这里注明。
        7 天窗口里任一 4h 桶为 NaN 时，求和为 NaN，该币本期不参与排序，不会被当成资金费为 0。
        与旧的 fillna(0) 相比，只有窗口里真的出现缺失时，第六轮的持仓才会不同。"""
        def fn(t, c):
            idx = c['idx']
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                predicted = np.nanmean(self.m.premium[max(t - D + 1, 0):t + 1, idx], axis=0)
            trailing = self.funding[max(t - 7 * D + 1, 0):t + 1, idx].sum(axis=0) / (7 * D)
            score = -(predicted - trailing)
            n, ok = len(idx), np.isfinite(score)
            w = np.zeros(n)
            k = max(1, int(round(frac * ok.sum())))
            if ok.sum() < 2 * k:
                return w
            valid = np.argsort(np.where(ok, score, np.nan))[:ok.sum()]
            w[valid[-k:]], w[valid[:k]] = 1.0, -1.0
            return w / c['vol30']
        return fn

    def xs_score(self, scores, frac=0.3):
        """外部打分：可交易币里打分最高的 frac 做多、最低的 frac 做空，按 1/波动加权
        （Liu-Tsyvinski-Wu 2022 的 30/40/30 分组）；打分缺失的币不持仓"""
        def fn(t, c):
            s = scores[t, c['idx']]
            ok = np.flatnonzero(np.isfinite(s))
            w = np.zeros(len(c['idx']))
            k = max(1, int(round(frac * len(ok))))
            if len(ok) < 2 * k:
                return w
            order = ok[np.argsort(s[ok], kind='stable')]
            w[order[:k]], w[order[-k:]] = -1.0, 1.0
            return w / c['vol30']
        return fn

    def target_weights(self, t):
        c = self.context(t)
        w = np.zeros(self.N)
        if len(c['idx']) < 2:
            return w, c['E']
        unit = lambda x: self.scale(x, c['cov'], self.unit_vol, max_gross=10.0)
        total = np.zeros(len(c['idx']))
        for name, members in self.families.items():
            b = self.budget.get(name, 0.0)
            if b:
                total += b * unit(sum(unit(fn(t, c)) for fn in members) / len(members))
        w[c['idx']] = self.scale(total, c['cov'], self.target_vol, max_gross=self.max_gross)
        return self.cap_net(w), c['E']

    def cap_net(self, w):
        """净敞口超限时按比例缩小多头（或空头）一侧"""
        if self.max_net is None:
            return w
        net = w.sum()
        if net > self.max_net:
            longs = w > 0
            w[longs] *= max(w[longs].sum() - (net - self.max_net), 0.0) / w[longs].sum()
        elif net < -self.max_net:
            shorts = w < 0
            w[shorts] *= max(-w[shorts].sum() - (-net - self.max_net), 0.0) / -w[shorts].sum()
        return w

    def cost_rate(self, t):
        """每币单边成本率；不可交易的币（只会被平仓）按最高档滑点计"""
        if self.cost == 'flat':
            return np.full(self.N, FEE)
        slip = self.m.slippage(t)
        return config.TRADING_FEE + np.where(np.isfinite(slip), slip, max(x for _, x in SLIPPAGE_TIERS))

    # ---------------------------------------------------------- 回测
    def decision_bars(self, start=None, end=None, include_open: bool = False) -> range:
        """决策 K 线的下标。起点取 max(start 之后的第一根, LOOKBACK_BARS)，再对齐到开盘时刻为 decision_hour 的 K 线，
        之后每 H 根一次。include_open=False 时只含持有期在 end 之前结束的决策；True 时还含最后一个持有期尚未结束的决策点"""
        lo = max(0 if start is None else int(self.index.searchsorted(pd.Timestamp(start), side='right')),
                 config.LOOKBACK_BARS)
        end_idx = self.T if end is None else int(self.index.searchsorted(pd.Timestamp(end), side='right'))
        hi = end_idx if include_open else end_idx - H
        if self.decision_hour is not None and lo < hi:
            off = np.flatnonzero(np.asarray(self.index[lo:hi].hour) == self.decision_hour)
            if len(off) == 0:
                return range(0)
            lo += int(off[0])
        return range(lo, hi, H)

    def _decide(self, t, prev_w, pos):
        """第 t 根 K 线的执行权重：目标权重 -> 指数平滑 -> 不调仓区间 -> 不可交易的币清仓。返回 (权重, 可交易掩码)"""
        target, E = self.target_weights(t)
        target = np.nan_to_num(target)
        w = target if prev_w is None else self.smooth * target + (1 - self.smooth) * prev_w
        if self.band > 0:                                        # 不调仓区间：变化太小就保持当前持仓
            keep = np.abs(w - pos) < self.band
            w = np.where(keep, pos, w)
        w[~E] = 0.0                                              # 不可交易的币必须清仓
        return w, E

    def run(self, split, on_step: Optional[Callable] = None) -> pd.DataFrame:
        """split: 'train' / 'val' / 'test'，或 (start, end) 元组（end=None 表示到数据末尾）
        on_step: 可选回调，每个决策点调用一次 on_step(t=, w=, E=, ar=, fund=, net=, pos=)，pos 为调仓前的漂移仓位"""
        start, end = SPLITS[split] if isinstance(split, str) else split
        pos, prev_w, rows = np.zeros(self.N), None, []
        for t in self.decision_bars(start, end):
            w, E = self._decide(t, prev_w, pos)
            prev_w = w
            ar = np.nan_to_num(self.settle[t + H] / self.close[t] - 1)  # 持有期内下架按最后价格结算
            # 缺失桶（NaN）按 0 计入：不臆造没看到的资金费收付，也不让缺失把组合净收益变成 NaN。
            # 窗口里已经观测到的结算照常收取。资金费套利不会因为这个 0 去新开仓（见 carry）。
            fund = np.nansum(self.funding[t + 1:t + H + 1], axis=0)
            net, new_pos, turnover, cost = hold(w, pos, ar, fund, self.cost_rate(t))
            if on_step is not None:
                on_step(t=t, w=w, E=E, ar=ar, fund=fund, net=net, pos=pos)
            pos = new_pos
            rows.append({'timestamp': self.index[t], 'net': net, 'turnover': turnover, 'cost': cost,
                         'gross': float(np.abs(w).sum()), 'n_eligible': int(E.sum()),
                         'n_held': int((np.abs(w) > 1e-6).sum())})
        self.last_weights, self.last_positions = prev_w, pos      # 最后决策点的目标仓位 / 持有期末漂移后的仓位
        return pd.DataFrame(rows)

    def latest_decision(self, start=None) -> dict:
        """回放 start 之后的全部网格决策，再在最后一个网格点 t*（持有期可能尚未结束）上作出决策。
        实盘 / 模拟盘应按这个结果调仓：它与连续回测在 t* 上会作出的决策完全一致（平滑、不调仓区间的状态都连续）"""
        history = self.run((start, None))
        bars = self.decision_bars(start, None, include_open=True)
        if len(bars) == 0:
            raise ValueError("数据不足以作出任何决策")
        t_star = bars[-1]
        if len(history):
            prev_w, pos = self.last_weights, self.last_positions
            assert int(self.index.get_loc(history['timestamp'].iloc[-1])) + H == t_star
        else:
            prev_w, pos = None, np.zeros(self.N)
        w, E = self._decide(t_star, prev_w, pos)
        return {'t': t_star, 'timestamp': self.index[t_star], 'weights': w, 'eligible': E,
                'positions': pos, 'history': history}


def result_dir(universe: str = 'dyn60', cost: str = DEFAULT_CONFIG['cost'], min_dqv: float = DEFAULT_CONFIG['min_dqv'],
               band: float = DEFAULT_CONFIG['band'], max_gross=DEFAULT_CONFIG['max_gross'],
               max_net=DEFAULT_CONFIG['max_net'], preset: str = 'round5',
               decision_hour=DEFAULT_CONFIG['decision_hour'], target_vol: float = DEFAULT_CONFIG['target_vol']):
    """一个配置的结果目录（main() 与 gap_analysis 共用，避免手抄目录名）；旧决策网格的结果带 _grid-legacy 后缀，
    目标波动不是研究阶段的 20% 时带 _tv 后缀（研究阶段的目录名保持不变）"""
    tag = f"{universe}_{cost}"
    if min_dqv or band or max_gross or max_net is not None:
        tag += f"_liq{min_dqv / 1e6:g}m_band{band:g}_g{max_gross or config.MAX_LEVERAGE:g}_n{max_net}"
    if preset != 'round5':
        tag += f"_{preset}"
    if decision_hour is None:
        tag += "_grid-legacy"
    elif decision_hour != DECISION_HOUR_UTC:
        tag += f"_h{decision_hour:02d}"
    if target_vol != RESEARCH_TARGET_VOL:
        tag += f"_tv{target_vol:g}"
    return OUT_DIR / tag


def expected_decision_time(now=None, decision_hour: int = DECISION_HOUR_UTC) -> pd.Timestamp:
    """按墙上时钟（UTC），此刻应当已经可以作出的最近一个决策：已收盘的、开盘时刻为 decision_hour 的 K 线"""
    now = pd.Timestamp.now('UTC') if now is None else pd.Timestamp(now)
    now = now.tz_convert('UTC').tz_localize(None) if now.tzinfo is not None else now
    t = (now - BAR).floor('D') + pd.Timedelta(hours=decision_hour)
    if t + BAR > now:
        t -= pd.Timedelta('1D')
    return t


def write_summary(path, report: pd.DataFrame) -> pd.DataFrame:
    """按区间更新汇总文件：只替换本次运行的区间，其余区间保留（旧版会用本次的几行整体覆盖）"""
    if path.exists():
        old = pd.read_csv(path)
        report = pd.concat([old[~old['split'].isin(report['split'])], report], ignore_index=True)
    order = {'train': 0, 'val': 1, 'test': 2}
    report = report.sort_values('split', key=lambda x: x.map(order).fillna(9)).reset_index(drop=True)
    report.to_csv(path, index=False)
    return report


def metrics(df: pd.DataFrame) -> Dict[str, float]:
    r = df['net'].values
    ppy = 365 * D / H
    years = len(r) / ppy
    out = performance(r, ppy)
    out.update({
        'avg_turnover': df['turnover'].mean(), 'avg_gross': df['gross'].mean(),
        'cost_per_year': df['cost'].sum() / years,
        'avg_eligible': df['n_eligible'].mean(), 'avg_held': df['n_held'].mean(),
    })
    return out


def selected_splits(splits: str = DEFAULT_SPLITS, evaluate_test: bool = False):
    """本次要计算的区间。默认 train,val。

    测试集（config.VAL_END 之后，即 2025-09 起）只在 evaluate_test 为真时加入。
    splits 里写出 test 但没有打开该开关时拒绝，避免沿用旧的默认值再算一遍测试集。
    「目标达成」打印由调用方同样放在这个开关后面。
    """
    names = []
    for raw in str(splits).split(','):
        name = raw.strip()
        if not name:
            continue
        if name not in SPLITS:
            raise ValueError(f"未知区间 {name!r}，可选: {', '.join(SPLITS)}")
        if name not in names:
            names.append(name)
    if 'test' in names and not evaluate_test:
        raise ValueError(
            "测试集（2025-09 之后）只在显式传入 --evaluate-test 时计算，目标达成情况也只在那时打印"
        )
    if evaluate_test and 'test' not in names:
        names.append('test')
    if not names:
        raise ValueError(f"至少指定一个区间（默认 {DEFAULT_SPLITS}）")
    return names


def main(argv=None):
    d = DEFAULT_CONFIG
    p = argparse.ArgumentParser()
    p.add_argument('--target-vol', type=float, default=d['target_vol'])
    p.add_argument('--smooth', type=float, default=d['smooth'], help='目标仓位指数平滑系数，1 表示不平滑')
    p.add_argument('--preset', choices=list(PRESETS), default='round5',
                   help='风险预算预设；round6 在训练/验证更好但测试集更差（信号衰减 + 换手成本），未取代 round5')
    p.add_argument('--universe', choices=['legacy16', 'dyn16', 'dyn60'], default='dyn60')
    p.add_argument('--cost', choices=['flat', 'tiered'], default=d['cost'])
    p.add_argument('--splits', default=DEFAULT_SPLITS,
                   help='逗号分隔，默认 train,val。不要把 test 写在这里；测试集用 --evaluate-test')
    p.add_argument('--evaluate-test', action='store_true',
                   help='显式评估测试集（2025-09 之后）并打印目标达成情况；默认关闭')
    p.add_argument('--min-dqv', type=float, default=d['min_dqv'], help='最低日成交额（USDT），需动态币池；legacy16 须设 0')
    p.add_argument('--band', type=float, default=d['band'], help='单币不调仓区间（权益占比）')
    p.add_argument('--max-gross', type=float, default=d['max_gross'])
    p.add_argument('--max-net', type=float, default=d['max_net'], help='净敞口上限；负数表示不限')
    p.add_argument('--decision-hour', type=int, default=d['decision_hour'],
                   help='决策 K 线的开盘时刻（UTC 小时）；-1 表示旧决策网格（训练 00:00、验证/测试 04:00）')
    args = p.parse_args(argv)
    try:
        splits = selected_splits(args.splits, args.evaluate_test)
    except ValueError as exc:
        p.error(str(exc))
    if args.max_net is not None and args.max_net < 0:
        args.max_net = None
    decision_hour = None if args.decision_hour < 0 else args.decision_hour

    if args.universe == 'legacy16':
        market = load_market()
    else:
        from download import SYMBOLS
        market = DynamicMarket(list(config.SYMBOLS) if args.universe == 'dyn16' else SYMBOLS,
                               extras=args.preset != 'round5')
    ens = Ensemble(market, target_vol=args.target_vol, smooth=args.smooth, cost=args.cost,
                   min_dqv=args.min_dqv, band=args.band, max_gross=args.max_gross, max_net=args.max_net,
                   budget=PRESETS[args.preset], decision_hour=decision_hour)
    out = result_dir(args.universe, args.cost, args.min_dqv, args.band, args.max_gross, args.max_net,
                     args.preset, decision_hour, args.target_vol)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in splits:
        df = ens.run(split)
        df.to_csv(out / f"returns_{split}.csv", index=False)
        rows.append({'split': split, 'preset': args.preset, 'universe': args.universe, 'cost': args.cost,
                     'target_vol': args.target_vol, 'smooth': args.smooth,
                     'decision_hour': -1 if decision_hour is None else decision_hour, **metrics(df)})
    report = pd.DataFrame(rows)
    write_summary(out / f"summary_tv{args.target_vol}_sm{args.smooth}.csv", report)

    fmt = report.copy()
    for c in ['total_return', 'annual_return', 'max_drawdown', 'volatility', 'cost_per_year']:
        fmt[c] = fmt[c].map('{:.2%}'.format)
    for c in ['sharpe_ratio', 'calmar', 'avg_turnover', 'avg_gross', 'smooth', 'avg_eligible', 'avg_held']:
        fmt[c] = fmt[c].map('{:.2f}'.format)
    pd.set_option('display.width', 200)
    print(fmt.to_string(index=False))

    # 目标对照只跟显式的测试集评估走，无参数运行（以及只跑 train/val）不打印
    if not args.evaluate_test or 'test' not in set(report.split):
        return
    test = report[report.split == 'test'].iloc[0]
    print("\n目标达成情况（测试集，样本外）:")
    for name, ok in [
        ('跑赢空仓（夏普 > 0）', test.sharpe_ratio > 0),
        ('年化收益 >= 100%', test.annual_return >= config.TARGET_ANNUAL_RETURN),
        ('夏普率 >= 3.0', test.sharpe_ratio >= config.TARGET_SHARPE_RATIO),
        ('最大回撤 < 5%', abs(test.max_drawdown) < config.TARGET_MAX_DRAWDOWN),
    ]:
        print(f"  {'✓' if ok else '✗'} {name}")


if __name__ == "__main__":
    main()
