"""动态币池市场数据（允许币种上市晚、中途下架）

与 data_loader.align_dataframes / rl_environment.MarketArrays 的区别：后两者取所有币的时间交集，
任何一个币晚上市或下架都会截短整个样本。这里改为统一的 4h 时间网格，缺失处为 NaN：

- close[T,N]       收盘价；上市前/下架后为 NaN，存续期内的短缺口（<= MAX_GAP 根）前向填充
- funding[T,N]     资金费结算，按 4h 时段求和（2h/4h 结算周期的结算点不会被丢弃）。
                   桶内没有结算、但落在不超过 8 小时的结算间隔里，是合法的 0；
                   没有数据（无文件、首笔结算之前、超过 8 小时的空洞、最后一笔结算满 8 小时仍无下一笔）保持 NaN。
                   持有期记账把 NaN 桶按 0 加总（不臆造收付，见 Ensemble.run），
                   资金费套利排序则把回看窗口里出现 NaN 的币排除，不会把缺失当成 0 去做多。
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
# 币安 U 本位资金费的最长结算间隔。不超过这个间隔的相邻两笔结算之间，空着的 4h 桶是「没有结算」；
# 更长的缺口是「没有数据」。见 align_funding。
MAX_FUNDING_INTERVAL = pd.Timedelta(hours=8)


def align_funding(buckets: Optional[pd.Series], index: pd.DatetimeIndex) -> np.ndarray:
    """把已按 4h 求和的结算放到网格上，区分「桶内没有结算」和「没有数据」。

    - 该桶有结算：记结算之和
    - 没有结算，但严格夹在两笔相距不超过 8h 的结算之间：合法的 0
    - 最后一笔结算之后、不足 8h 的网格点：这一结算间隔还没被下一笔结算闭合，同样记 0
      （8h 结算的币两笔之间正好空一个 4h 桶；文件在刚结算后结束时，这个桶也是 0 而不是缺失）
    - 其余（没有资金费文件、首笔结算之前、相邻结算相距超过 8h 的空洞、
      距最后一笔结算已满 8h 仍没有下一笔）：NaN
    """
    out = np.full(len(index), np.nan, dtype=float)
    if buckets is None or len(buckets) == 0 or len(index) == 0:
        return out
    b = buckets.sort_index()
    if b.index.has_duplicates:
        b = b.groupby(level=0).sum()
    s = b.index.to_numpy(dtype="datetime64[ns]")
    rates = np.asarray(b.to_numpy(), dtype=float)
    t = index.to_numpy(dtype="datetime64[ns]")
    pos = index.get_indexer(pd.DatetimeIndex(s))
    on = pos >= 0
    out[pos[on]] = rates[on]

    gap = np.timedelta64(MAX_FUNDING_INTERVAL)
    if len(s) >= 2:
        left = np.searchsorted(s, t, side="right") - 1
        right = np.searchsorted(s, t, side="left")
        valid = (left >= 0) & (right < len(s))
        later = np.zeros(len(t), dtype=bool)
        later[valid] = s[right[valid]] > t[valid]
        both = valid & later
        close = np.zeros(len(t), dtype=bool)
        close[both] = (s[right[both]] - s[left[both]]) <= gap
        fill = both & close & np.isnan(out)
        out[fill] = 0.0
    last = s[-1]
    tail = (t > last) & ((t - last) < gap)
    out[tail & np.isnan(out)] = 0.0
    return out


class DynamicMarket:
    def __init__(self, symbols: List[str], data_dir: Path = DATA_DIR, start: Optional[str] = None,
                 end: Optional[str] = None, extras: bool = False, extras_lag_days: Optional[int] = None,
                 members: Optional[pd.DataFrame] = None):
        """extras=True 时额外载入溢价指数（premium / premium_hi / premium_lo）与持仓量等衍生指标
        （oi / oi_value / top_ls_account / top_ls_position / global_ls / taker_ls_vol），见 download_extra.py
        extras_lag_days：这些数据来自每日文件，次日才发布，实盘决策时拿不到最近 1~2 天。>0 时把它们整体后移这么多天，
        让第 t 根 K 线只看到 t − 天数×6 根及更早的值，回测与实盘同口径；None 取模块默认 EXTRAS_LAG_DAYS（研究旧结果为 0）
        members：universe_rule 的每月名单，给定时只有当月在名单里的币可交易（并进 eligible）"""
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
        # 不把缺失填成 0：一个整段没有资金费数据的币会被资金费套利当成「费率为 0」而做多。
        self.funding = np.column_stack([align_funding(funds.get(s), self.index) for s in self.symbols])
        self.first_idx = np.array([self.index.searchsorted(first[s]) for s in self.symbols])
        self.last_idx = np.array([self.index.searchsorted(last[s]) for s in self.symbols])
        self.T, self.N = self.close.shape
        self._daily_qv = None
        self.data_dir = data_dir
        self.member = None
        if members is not None:
            from universe_rule import member_mask
            self.member = member_mask(members, self.index, self.symbols)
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
        cache_key = (int(t), int(days))
        cached = getattr(self, "_dqv_last", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1].copy()
        lo = max(t - D * days + 1, 0)
        qv = self.quote_vol[lo:t + 1]
        n = (len(qv) // D) * D
        if n == 0:
            res = np.zeros(self.N)
        else:
            daily = qv[-n:].reshape(-1, D, self.N).sum(axis=1)
            res = np.median(daily, axis=0)
        self._dqv_last = (cache_key, res)
        return res.copy()

    def slippage(self, t: int, dqv: Optional[np.ndarray] = None) -> np.ndarray:
        """每币单边滑点；不可交易为 NaN"""
        if dqv is None:
            dqv = self.daily_quote_volume(t)
        out = np.full(self.N, np.nan)
        for threshold, slip in reversed(SLIPPAGE_TIERS):
            out[dqv >= threshold] = slip
        return out

    def funding_coverage(self, start: Optional[str] = None, end: Optional[str] = None) -> dict:
        """币日资金费覆盖。start/end 为含端点的 UTC 日历日（'YYYY-MM-DD'），None 表示不截这一侧。

        分母：该币在该日至少有一根真实成交 K 线。
        分子：这些成交 K 线里至少一根 funding 不是有限值（没有结算，也不是合法的空桶）。
        合法的 0 不算缺失。返回的 fraction 是缺失币日 / 全部有成交币日，不是各币比例的平均。
        """
        norm = self.index.normalize()
        keep = np.ones(self.T, dtype=bool)
        if start is not None:
            keep &= norm >= pd.Timestamp(start).normalize()
        if end is not None:
            keep &= norm <= pd.Timestamp(end).normalize()
        rows = []
        coin_days = missing_coin_days = 0
        for j, sym in enumerate(self.symbols):
            alive = self.alive[:, j] & keep
            if not alive.any():
                rows.append({"symbol": sym, "coin_days": 0, "missing_coin_days": 0, "fraction": 0.0})
                continue
            day = pd.DataFrame({"day": norm[alive], "miss": ~np.isfinite(self.funding[alive, j])})
            by_day = day.groupby("day", sort=False)["miss"].any()
            n, m = int(len(by_day)), int(by_day.sum())
            coin_days += n
            missing_coin_days += m
            rows.append({"symbol": sym, "coin_days": n, "missing_coin_days": m,
                         "fraction": (m / n) if n else 0.0})
        table = pd.DataFrame(rows).sort_values(
            ["missing_coin_days", "symbol"], ascending=[False, True]).reset_index(drop=True)
        return {"coin_days": coin_days, "missing_coin_days": missing_coin_days,
                "fraction": (missing_coin_days / coin_days) if coin_days else 0.0, "by_coin": table}

    def eligible(self, t: int, min_history_days: int = 150) -> np.ndarray:
        """t 时刻可交易：当根有真实价格、上市满 min_history_days、流动性达到最低档"""
        hist_ok = (t - self.first_idx) >= D * min_history_days
        ok = self.alive[t] & hist_ok & np.isfinite(self.slippage(t))
        return ok if self.member is None else ok & self.member[t]
