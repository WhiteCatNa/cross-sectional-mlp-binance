"""动态币池市场数据（允许币种上市晚、中途下架）

与 data_loader.align_dataframes / rl_environment.MarketArrays 的区别：后两者取所有币的时间交集，
任何一个币晚上市或下架都会截短整个样本。这里改为统一的 4h 时间网格，缺失处为 NaN：

- close[T,N]       收盘价；上市前/下架后为 NaN，存续期内的短缺口（<= MAX_GAP 根）前向填充
- funding[T,N]     资金费结算，按 4h 时段求和（2h/4h 结算周期的结算点不会被丢弃）
- quote_vol[T,N]   成交额（USDT）
- alive[T,N]       该根 K 线是否有真实成交（成交额为 0 的 K 线视为无数据，下架后的"僵尸"K 线因此被识别为下架）

时点纪律：eligible(t)、slippage(t) 只用 <= t 的数据；不知道未来何时下架。
持有期内下架的币按最后一个可得收盘价结算（settle_close），下一决策点自然被清仓。
"""
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from accounting import BARS_PER_DAY as D, funding_buckets

DATA_DIR = Path(__file__).parent / "data"
BAR = pd.Timedelta("4h")
MAX_GAP = D  # 存续期内最多前向填充 1 天（6 根）缺口

# 分档滑点（单边，按过去 30 天日成交额中位数，单位 USDT/天）；低于最低档视为不可交易
# 每日文件类数据（溢价指数、持仓量、多空比、主动买卖比）的发布滞后，见 DynamicMarket(extras_lag_days=)。
# 0 = 旧口径（假设收盘即可得，已存研究结果都是这个口径）；前向跟踪与新研究用 2
EXTRAS_LAG_DAYS = 0
SLIPPAGE_TIERS = [(200e6, 0.0005), (50e6, 0.0008), (10e6, 0.0015), (2e6, 0.0030)]


class DynamicMarket:
    def __init__(self, symbols: List[str], data_dir: Path = DATA_DIR, start: Optional[str] = None,
                 end: Optional[str] = None, extras: bool = False, extras_lag_days: Optional[int] = None):
        """extras=True 时额外载入溢价指数（premium / premium_hi / premium_lo）与持仓量等衍生指标
        （oi / oi_value / top_ls_account / top_ls_position / global_ls / taker_ls_vol），见 download_extra.py
        extras_lag_days：这些数据来自每日文件，次日才发布，实盘决策时拿不到最近 1~2 天。>0 时把它们整体后移这么多天，
        让第 t 根 K 线只看到 t − 天数×6 根及更早的值，回测与实盘同口径；None 取模块默认 EXTRAS_LAG_DAYS（研究旧结果为 0）"""
        closes, vols, funds = {}, {}, {}
        for s in symbols:
            kf = data_dir / f"{s}_klines.csv.gz"
            if not kf.exists():
                continue
            k = pd.read_csv(kf, usecols=["open_time", "close", "quote_volume"])
            k.index = pd.to_datetime(k["open_time"], unit="ms")
            k = k[~k.index.duplicated(keep="last")].sort_index()
            # 成交额为 0 的 K 线视为无数据：下架后数据源仍会发布价格不变、成交为 0 的"僵尸"K 线
            k = k[k["quote_volume"] > 0]
            if k.empty:
                continue
            closes[s] = k["close"].astype(float)
            vols[s] = k["quote_volume"].astype(float)
            ff = data_dir / f"{s}_funding.csv.gz"
            if ff.exists():
                f = pd.read_csv(ff)
                if len(f):
                    funds[s] = funding_buckets(f["calc_time"].values, f["last_funding_rate"].values)
        if not closes:
            raise ValueError("没有可用的 K 线数据")

        self.symbols = list(closes)
        lo = min(c.index.min() for c in closes.values())
        hi = max(c.index.max() for c in closes.values())
        if start is not None:
            lo = max(lo, pd.Timestamp(start))
        if end is not None:
            hi = min(hi, pd.Timestamp(end))
        self.index = pd.date_range(lo, hi, freq=BAR)

        raw = pd.DataFrame({s: closes[s] for s in self.symbols}).reindex(self.index)
        self.alive = raw.notna().values
        # 只在首尾真实数据之间前向填充短缺口
        first = raw.apply(pd.Series.first_valid_index)
        last = raw.apply(pd.Series.last_valid_index)
        filled = raw.ffill(limit=MAX_GAP)
        for s in self.symbols:
            filled.loc[filled.index < first[s], s] = np.nan
            filled.loc[filled.index > last[s], s] = np.nan
        self.close = filled.values
        self.settle_close = raw.ffill().values  # 下架后保持最后价格，用于持有期结算
        self.quote_vol = pd.DataFrame({s: vols[s] for s in self.symbols}).reindex(self.index).fillna(0.0).values
        self.funding = pd.DataFrame({s: funds.get(s, pd.Series(dtype=float)) for s in self.symbols}) \
            .reindex(self.index).fillna(0.0).values
        self.first_idx = np.array([self.index.searchsorted(first[s]) for s in self.symbols])
        self.last_idx = np.array([self.index.searchsorted(last[s]) for s in self.symbols])
        self.T, self.N = self.close.shape
        self._daily_qv = None
        self.data_dir = data_dir
        if extras:
            extra = self._load_extras('premium', {'premium': 'premium_close', 'premium_hi': 'premium_high',
                                                  'premium_lo': 'premium_low'})
            extra.update(self._load_extras('metrics4h', {c: c for c in (
                'oi', 'oi_value', 'top_ls_account', 'top_ls_position', 'global_ls', 'taker_ls_vol')}))
            lag = (EXTRAS_LAG_DAYS if extras_lag_days is None else extras_lag_days) * D
            self.extras_lag_days = lag // D
            for name, arr in extra.items():
                if lag > 0:
                    shifted = np.full_like(arr, np.nan)
                    shifted[lag:] = arr[:-lag]
                    arr = shifted
                setattr(self, name, arr)

    def _load_extras(self, kind: str, cols: dict) -> dict:
        """补充数据按 open_time 对齐到 4h 网格（每个文件只读一次）；无成交（下架/僵尸 K 线）时设为 NaN，与价格一致。
        cols: {属性名: 文件列名}"""
        frames = {a: pd.DataFrame(index=self.index, columns=self.symbols, dtype=float) for a in cols}
        for s in self.symbols:
            f = self.data_dir / f"{s}_{kind}.csv.gz"
            if not f.exists():
                continue
            d = pd.read_csv(f, usecols=["open_time", *cols.values()])
            d.index = pd.to_datetime(d["open_time"], unit="ms")
            d = d[~d.index.duplicated(keep="last")]
            for a, c in cols.items():
                frames[a][s] = d[c].astype(float).reindex(self.index)
        return {a: fr.where(self.alive).values for a, fr in frames.items()}

    # ------------------------------------------------------------------ 时点工具
    def index_of(self, date: Optional[str], default: int) -> int:
        if date is None:
            return default
        return int(self.index.searchsorted(pd.Timestamp(date), side="right"))

    def daily_quote_volume(self, t: int, days: int = 30) -> np.ndarray:
        """过去 days 天的日成交额中位数（每币），只用 <= t 的数据"""
        lo = max(t - D * days + 1, 0)
        qv = self.quote_vol[lo:t + 1]
        n = (len(qv) // D) * D
        if n == 0:
            return np.zeros(self.N)
        daily = qv[-n:].reshape(-1, D, self.N).sum(axis=1)
        return np.median(daily, axis=0)

    def slippage(self, t: int) -> np.ndarray:
        """每币单边滑点；不可交易为 NaN"""
        dqv = self.daily_quote_volume(t)
        out = np.full(self.N, np.nan)
        for threshold, slip in reversed(SLIPPAGE_TIERS):
            out[dqv >= threshold] = slip
        return out

    def eligible(self, t: int, min_history_days: int = 150) -> np.ndarray:
        """t 时刻可交易：当根有真实价格、上市满 min_history_days、流动性达到最低档"""
        hist_ok = (t - self.first_idx) >= D * min_history_days
        return self.alive[t] & hist_ok & np.isfinite(self.slippage(t))
