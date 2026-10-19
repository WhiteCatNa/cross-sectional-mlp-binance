"""序列输入与多期路径标签（STEC + TFT 研究，设计见 results/xs_seq2seq/PREREGISTRATION.md）

- step_features：每个决策日、每个币的 14 个通道（时间序列通道 + 横截面排名通道），只用 <= 当日的数据
- sequences：取每个决策日之前 L 天的通道值，拼成 [日, 币, L, 通道] 序列（早于数据起点的步补 0）
- path_returns：未来 H 天逐日的做多总收益（价格 − 资金费，下架按最后价格结算）
"""
import warnings
from typing import Tuple

import numpy as np
import pandas as pd

from accounting import BAR, BARS_PER_DAY as D
from xs_features import FEATURES, Panel

SEQ_LEN = 63            # 输入序列长度（决策日）
HORIZON = 7             # 预测未来 7 天的逐日收益
CLIP = 5.0
TS_CHANNELS = ['nr_1d', 'nr_7d', 'nr_28d', 'nr_56d', 'baz_8_24', 'baz_16_48', 'baz_32_96', 'mkt_nr_1d']
RANK_CHANNELS = ['r_28d', 'r_56d', 'vol_28', 'fund_7d', 'dvol_30', 'oi_chg_7d']
CHANNELS = TS_CHANNELS + RANK_CHANNELS


def step_features(p: Panel) -> np.ndarray:
    """[B, N, C]：时间序列通道（波动标准化收益、Baz MACD、市场状态）截断在 ±CLIP、缺失为 0；
    排名通道直接取 Panel.X（可交易币上的横截面排名，[-1, 1]，不可交易为 0）"""
    with np.errstate(invalid='ignore', divide='ignore'):
        ts = {k: p.feature(k) for k in ('nr_1d', 'nr_7d', 'nr_28d', 'baz_8_24', 'baz_16_48', 'baz_32_96')}
        ts['nr_56d'] = p.feature('r_56d') / (p.feature('vol_28') * np.sqrt(56))
    with warnings.catch_warnings():                      # 没有可交易币的日子均值为空
        warnings.simplefilter('ignore', RuntimeWarning)
        mkt = np.nanmean(np.where(p.mask, np.clip(ts['nr_1d'], -CLIP, CLIP), np.nan), axis=1)
    ts['mkt_nr_1d'] = np.broadcast_to(mkt[:, None], p.mask.shape)
    chans = [np.clip(np.nan_to_num(ts[k], nan=0.0, posinf=0.0, neginf=0.0), -CLIP, CLIP) for k in TS_CHANNELS]
    chans += [p.X[:, :, FEATURES.index(k)] for k in RANK_CHANNELS]
    return np.stack(chans, axis=2).astype(np.float32)


def sequences(F: np.ndarray, rows: np.ndarray, L: int = SEQ_LEN) -> np.ndarray:
    """F [B, N, C] -> [len(rows), N, L, C]：第 r 个输出取决策日 rows[r]-L+1 .. rows[r]（时间升序），早于第 0 天的步补 0"""
    rows = np.asarray(rows)
    idx = rows[:, None] - np.arange(L - 1, -1, -1)[None, :]          # [R, L]
    out = F[np.clip(idx, 0, None)]                                   # [R, L, N, C]
    out[idx < 0] = 0.0
    return np.ascontiguousarray(out.transpose(0, 2, 1, 3))


def path_returns(m, bars: np.ndarray, H: int = HORIZON) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    """[B, N, H]：第 h 期 = 决策 K 线 t+(h-1)D 收盘到 t+hD 收盘的做多总收益 settle[t+hD] / close[t+(h-1)D] − 1 − 期间资金费；
    起点已下架（close 为 NaN）或终点超出数据末尾为 NaN。另返回全部 H 期标签完全可知的时刻 [B]（NaT 表示不可知）"""
    cf = np.vstack([np.zeros((1, m.N)), np.nancumsum(m.funding, axis=0)])
    out = np.full((len(bars), m.N, H), np.nan)
    for h in range(1, H + 1):
        s, e = bars + (h - 1) * D, bars + h * D
        ok = e < m.T
        s_, e_ = np.where(ok, s, 0), np.where(ok, e, 0)
        with np.errstate(invalid='ignore', divide='ignore'):
            r = m.settle_close[e_] / m.close[s_] - 1 - (cf[e_ + 1] - cf[s_ + 1])
        r[~ok] = np.nan
        out[:, :, h - 1] = r
    end = bars + H * D
    known = pd.DatetimeIndex(np.where(end < m.T, m.index[np.minimum(end, m.T - 1)] + BAR, pd.NaT))
    return out, known
