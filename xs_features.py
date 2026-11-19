"""横截面特征面板：逐日决策网格上的币种特征与未来收益标签（严格只用 <= t 的数据）

特征的选择依据见 results/xs_nn/PREREGISTRATION.md：
- 动量 / 反转：Liu-Tsyvinski-Wu (2022) 的 1-4 周动量，Zaremba 等 (2021) 的日度动量/反转，
  Poh 等 (2021) 的波动率标准化收益与 Baz 等 (2015) 的 MACD 指标
- 波动 / 尾部 / 流动性：Gu-Kelly-Xiu (2020)、Cakici 等 (2024) 里最重要的一类预测变量
- 永续合约特有：资金费、溢价指数、持仓量、大户多空比、主动买卖量比
标准化（Gu-Kelly-Xiu 的做法）：每个决策时点在当期可交易币上横截面排名并映射到 [-1, 1]，缺失填 0（即横截面中位数）。

日频量都以决策 K 线为终点：第 d 天 = 截至第 d 个决策 K 线（含）的最近 6 根 4h K 线。
"""
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd

import config_rl as config
from accounting import BAR, BARS_PER_DAY as D
from universe import SLIPPAGE_TIERS

FEATURES: List[str] = [
    'r_4h', 'r_1d', 'r_3d', 'r_7d', 'r_14d', 'r_28d', 'r_56d',
    'nr_1d', 'nr_7d', 'nr_28d',
    'baz_8_24', 'baz_16_48', 'baz_32_96', 'baz',
    'hi_28', 'lo_28', 'vol_7', 'vol_28', 'beta_28', 'idio_28', 'max_28', 'min_28', 'skew_28',
    'dvol_30', 'dvol_trend', 'amihud_28', 'age',
    'fund_1d', 'fund_7d', 'fund_28d', 'fund_surprise', 'premium_1d',
    'oi_chg_1d', 'oi_chg_7d', 'oi_to_vol', 'ls_account', 'ls_chg_7d', 'taker_ratio',
]
HORIZONS = (1, 7)
BAZ_PAIRS = ((8, 24), (16, 48), (32, 96))


@dataclass
class Panel:
    bars: np.ndarray                 # [B] 决策 K 线下标（开盘时刻为 decision_hour 的 K 线）
    timestamps: pd.DatetimeIndex     # [B]
    symbols: List[str]
    X: np.ndarray                    # [B, N, F] 横截面排名特征，范围 [-1, 1]，缺失与不可交易为 0
    raw: np.ndarray                  # [B, N, F] 原始特征
    mask: np.ndarray                 # [B, N] 当期可交易
    cost: np.ndarray                 # [B, N] 单边成本率（手续费 + 分档滑点）
    fwd: Dict[int, np.ndarray] = field(default_factory=dict)        # {h: [B, N]} 未来 h 天做多总收益
    label_end: Dict[int, np.ndarray] = field(default_factory=dict)  # {h: [B]} 标签完全可知的时刻（NaT 表示不可知）

    def feature(self, name: str) -> np.ndarray:
        return self.raw[:, :, FEATURES.index(name)]


def _window(a: np.ndarray, t: np.ndarray, how: str) -> np.ndarray:
    """第 t 根 K 线（含）之前 D 根的和或均值（忽略 NaN，全缺失为 NaN）"""
    ok = np.isfinite(a)
    cs = np.vstack([np.zeros((1, a.shape[1])), np.cumsum(np.where(ok, a, 0.0), axis=0)])
    cn = np.vstack([np.zeros((1, a.shape[1])), np.cumsum(ok, axis=0)])
    lo = np.maximum(t + 1 - D, 0)
    s, n = cs[t + 1] - cs[lo], cn[t + 1] - cn[lo]
    if how == 'sum':
        return np.where(n > 0, s, np.nan)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def _log(x):
    x = np.asarray(x, dtype=float)
    return np.log(np.where(x > 0, x, np.nan))


def raw_features(m, t_all: np.ndarray) -> Dict[str, pd.DataFrame]:
    """在决策 K 线序列 t_all（连续的每天一根）上计算原始特征；每一行只用到该行及更早的数据"""
    idx = m.index[t_all]
    frame = lambda a: pd.DataFrame(a, index=idx, columns=m.symbols)
    logp = np.log(m.close)
    C = frame(logp[t_all])
    dret = C.diff()
    f: Dict[str, pd.DataFrame] = {'r_4h': frame(logp[t_all] - logp[np.maximum(t_all - 1, 0)])}
    for k in (1, 3, 7, 14, 28, 56):
        f[f'r_{k}d'] = C - C.shift(k)
    vol7 = dret.rolling(7, min_periods=5).std()
    vol28 = dret.rolling(28, min_periods=20).std()
    f['nr_1d'] = f['r_1d'] / vol28
    f['nr_7d'] = f['r_7d'] / (vol28 * np.sqrt(7))
    f['nr_28d'] = f['r_28d'] / (vol28 * np.sqrt(28))

    # Baz 等 (2015)：MACD / 63 天价格标准差，再除以该信号过去 252 天的标准差；合成信号用响应函数 φ 取平均
    P = np.exp(C)
    pstd = P.rolling(63, min_periods=20).std()
    phis = []
    for s, l in BAZ_PAIRS:
        xi = (P.ewm(alpha=1 / s).mean() - P.ewm(alpha=1 / l).mean()) / pstd
        y = xi / xi.rolling(252, min_periods=60).std()
        f[f'baz_{s}_{l}'] = y
        phis.append(y * np.exp(-y ** 2 / 4) / 0.89)
    f['baz'] = sum(phis) / len(phis)

    f['hi_28'] = C - C.rolling(28, min_periods=20).max()
    f['lo_28'] = C - C.rolling(28, min_periods=20).min()
    f['vol_7'], f['vol_28'] = vol7, vol28
    # 对等权市场（当日所有有价格的币）的 28 天贝塔与特质波动；市场收益只在该币有收益的日子里参与计算
    mkt = pd.DataFrame(np.broadcast_to(dret.mean(axis=1).values[:, None], dret.shape),
                       index=idx, columns=m.symbols).where(dret.notna())
    roll = lambda x: x.rolling(28, min_periods=20)
    mx, my = roll(dret).mean(), roll(mkt).mean()
    cov = roll(dret * mkt).mean() - mx * my
    var_m = roll(mkt ** 2).mean() - my ** 2
    var_x = roll(dret ** 2).mean() - mx ** 2
    beta = cov / var_m.where(var_m > 1e-12)
    f['beta_28'] = beta
    f['idio_28'] = np.sqrt((var_x - beta ** 2 * var_m).clip(lower=0))
    f['max_28'] = dret.rolling(28, min_periods=20).max()
    f['min_28'] = dret.rolling(28, min_periods=20).min()
    f['skew_28'] = dret.rolling(28, min_periods=20).skew()

    qv = frame(_window(m.quote_vol, t_all, 'sum'))
    qv = qv.where(qv > 0)
    f['dvol_30'] = np.log(qv.rolling(30, min_periods=20).median())
    f['dvol_trend'] = np.log(qv.rolling(7, min_periods=5).mean() / qv.rolling(28, min_periods=20).mean())
    f['amihud_28'] = np.log((dret.abs() / qv).rolling(28, min_periods=20).mean() * 1e9 + 1e-12)
    age = (t_all[:, None] - m.first_idx[None, :]) / D
    f['age'] = frame(np.where(age >= 0, age, np.nan))

    fund1 = frame(_window(m.funding, t_all, 'sum'))
    f['fund_1d'] = fund1
    f['fund_7d'] = fund1.rolling(7, min_periods=5).sum()
    f['fund_28d'] = fund1.rolling(28, min_periods=20).sum()
    nan = frame(np.full((len(t_all), m.N), np.nan))
    if hasattr(m, 'premium'):
        prem = frame(_window(m.premium, t_all, 'mean'))
        f['premium_1d'] = prem
        # 与 Ensemble.funding_surprise 同一定义：近 1 天平均溢价 − 过去 7 天资金费按 4h 桶的平均
        f['fund_surprise'] = prem - fund1.rolling(7, min_periods=7).sum() / (7 * D)
        oi = frame(_log(m.oi_value[t_all]))
        f['oi_chg_1d'] = oi - oi.shift(1)
        f['oi_chg_7d'] = oi - oi.shift(7)
        f['oi_to_vol'] = oi - np.log(qv.rolling(7, min_periods=5).mean())
        ls = frame(m.top_ls_account[t_all])
        f['ls_account'] = ls
        f['ls_chg_7d'] = ls - ls.shift(7)
        f['taker_ratio'] = frame(_log(_window(m.taker_ls_vol, t_all, 'mean')))
    else:
        for k in ('premium_1d', 'fund_surprise', 'oi_chg_1d', 'oi_chg_7d', 'oi_to_vol',
                  'ls_account', 'ls_chg_7d', 'taker_ratio'):
            f[k] = nan
    assert set(f) == set(FEATURES), set(f) ^ set(FEATURES)
    return {k: f[k].replace([np.inf, -np.inf], np.nan) for k in FEATURES}


def xs_rank(raw: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """[B, N, F] -> 每个时点在 mask 内的币上按特征排名映射到 [-1, 1]（平均秩处理并列）；缺失、不可交易、样本不足 2 个时为 0"""
    B, N, F = raw.shape
    if N < 2 or B == 0:
        return np.zeros_like(raw, dtype=float)
    row_ok = mask.sum(axis=1) >= 2
    valid = mask[:, :, None] & ~np.isnan(raw) & row_ok[:, None, None]
    n = valid.sum(axis=1)
    w2 = np.where(valid, raw, np.nan).transpose(0, 2, 1).reshape(B * F, N)
    n2 = n.reshape(B * F)
    order = np.argsort(w2, axis=1, kind='quicksort')
    s = np.take_along_axis(w2, order, axis=1)
    idx = np.arange(N)[None, :]
    neq = (s[:, 1:] != s[:, :-1]) | np.isnan(s[:, 1:])
    pad = np.ones((B * F, 1), dtype=bool)
    first = np.maximum.accumulate(np.where(np.concatenate([pad, neq], axis=1), idx, 0), axis=1)
    last = np.minimum.accumulate(np.where(np.concatenate([neq, pad], axis=1), idx, N - 1)[:, ::-1], axis=1)[:, ::-1]
    r_sorted = 1.0 + 0.5 * (first + last)
    r = np.empty_like(r_sorted)
    np.put_along_axis(r, order, r_sorted, axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        z = 2.0 * (r - 1.0) / (n2[:, None] - 1.0) - 1.0
    v2 = valid.transpose(0, 2, 1).reshape(B * F, N)
    z = np.where(v2 & (n2[:, None] >= 2) & np.isfinite(z), z, 0.0)
    return z.reshape(B, F, N).transpose(0, 2, 1)


def forward_returns(m, bars: np.ndarray, h_days: int):
    """未来 h 天做多的总收益：settle[t+hD] / close[t] − 1 − 持有期资金费。

    持有窗口里缺失的 4h 资金费桶按 0（与 Ensemble.run 的 nansum 一致）。
    上市前或断档处的 NaN 不能顺着 cumsum 把之后的标签全部变成 NaN。
    标签为 NaN 只因为价格缺失：决策时 close 或期末 settle 非有限，或持有期超出样本。
    返回 (收益 [B, N], 标签完全可知的时刻 [B])"""
    hb = h_days * D
    cf = np.vstack([np.zeros((1, m.N)), np.nancumsum(m.funding, axis=0)])
    end = bars + hb
    ok = end < m.T
    e = np.where(ok, end, 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = m.settle_close[e] / m.close[bars] - 1 - (cf[e + 1] - cf[bars + 1])
    r[~ok] = np.nan
    bad_px = ~np.isfinite(m.close[bars])
    if ok.any():
        bad_px[ok] |= ~np.isfinite(m.settle_close[end[ok]])
    r[bad_px] = np.nan
    known = pd.DatetimeIndex(np.where(ok, m.index[e] + BAR, pd.NaT))
    return r, known


def build_panel(m, min_dqv: float = 50e6, decision_hour: int = 0) -> Panel:
    """m: universe.DynamicMarket（extras=True 时才有永续合约特有特征，否则这些特征全为缺失，排名后为 0）"""
    t_all = np.flatnonzero(np.asarray(m.index.hour) == decision_hour)
    t_all = t_all[t_all >= D]
    feats = raw_features(m, t_all)
    raw = np.stack([feats[k].values for k in FEATURES], axis=2)
    mask = np.zeros((len(t_all), m.N), dtype=bool)
    cost = np.zeros((len(t_all), m.N))
    worst = max(x for _, x in SLIPPAGE_TIERS)
    for b, t in enumerate(t_all):
        mask[b] = m.eligible(t) & (m.daily_quote_volume(t) >= min_dqv) & np.isfinite(m.close[t])
        slip = m.slippage(t)
        cost[b] = config.TRADING_FEE + np.where(np.isfinite(slip), slip, worst)
    p = Panel(bars=t_all, timestamps=m.index[t_all], symbols=list(m.symbols), X=xs_rank(raw, mask),
              raw=raw, mask=mask, cost=cost)
    for h in HORIZONS:
        p.fwd[h], p.label_end[h] = forward_returns(m, t_all, h)
    return p
