"""按时点的动态币池：每月月初，在当时已上市满 MIN_DAYS 天、仍在交易的 USDT 永续里，按过去 30 天成交额取前 TOP 个

    python universe_rule.py --data data_universe          # 写 results/universe/members.csv（每月名单）

规则事先定死、不看收益；第 M 月的名单只用 M 月 1 日 00:00 之前的数据，没有前视。
已下架的币在下架前照常参与排名（避免幸存者偏差），新上市的币满足条件后自动进入。
DynamicMarket(members=名单) 会把名单并进 eligible()，训练、回测、成品共用同一套。
"""
import argparse
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

TOP = 60
MIN_DAYS = 150
LOOKBACK_DAYS = 30
OUT = Path(__file__).parent / "results" / "universe"
# 只要加密货币：股票 / ETF / 贵金属 / 大宗商品永续不进币池（按资产类别排除，不看收益）。
# 币安上新的 TradFi 合约要手动加到这里（归档文件里没有资产类别字段）。
TRADFI_EXTRA = ["BZUSDT", "CRCLUSDT", "EWYUSDT", "INTCUSDT", "MUUSDT", "SNDKUSDT"]


def tradfi() -> set:
    from download import TRADFI_SYMBOLS
    return set(TRADFI_SYMBOLS) | set(TRADFI_EXTRA)


def daily_quote_volume(data_dir: Path, symbols: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """[日 × 币] 成交额（USDT），没有真实成交的日子为 NaN；TradFi 合约不算"""
    files = [f for f in sorted(data_dir.glob("*_klines.csv.gz")) if f.name.split("_")[0] not in tradfi()]
    if symbols is not None:
        keep = set(symbols)
        files = [f for f in files if f.name.split("_")[0] in keep]
    cols = {}
    for f in files:
        k = pd.read_csv(f, usecols=["open_time", "quote_volume"])
        k = k[k.quote_volume > 0]
        if len(k):
            t = pd.to_datetime(k.open_time, unit="ms").dt.normalize()
            cols[f.name.split("_")[0]] = k.quote_volume.groupby(t.values).sum()
    return pd.DataFrame(cols).sort_index()


def monthly_members(dqv: pd.DataFrame, top: int = TOP, min_days: int = MIN_DAYS,
                    lookback: int = LOOKBACK_DAYS, start: str = "2021-01") -> pd.DataFrame:
    """每月名单：columns = month（YYYY-MM）、symbol、rank、qv30；第 M 月只用 M 月 1 日之前的数据"""
    first = dqv.apply(pd.Series.first_valid_index)
    last = dqv.apply(pd.Series.last_valid_index)
    months = pd.period_range(start, (dqv.index[-1] + pd.Timedelta(days=1)).to_period("M"), freq="M")
    rows = []
    for mth in months:
        t0 = mth.start_time
        ok = (first <= t0 - pd.Timedelta(days=min_days)) & (last >= t0 - pd.Timedelta(days=1))
        win = dqv.loc[(dqv.index >= t0 - pd.Timedelta(days=lookback)) & (dqv.index < t0), ok[ok].index]
        qv = win.sum().sort_values(ascending=False).head(top)
        rows += [{"month": str(mth), "symbol": s, "rank": r + 1, "qv30": v} for r, (s, v) in enumerate(qv.items())]
    return pd.DataFrame(rows)


def member_mask(members: pd.DataFrame, index: pd.DatetimeIndex, symbols) -> np.ndarray:
    """[T, N]：第 t 根 K 线所在月份该币是否在名单里；名单之后的月份沿用最后一个月的名单"""
    months = index.to_period("M").astype(str)
    known = sorted(members["month"].unique())
    months = np.where(months > known[-1], known[-1], months)
    sets = members.groupby("month")["symbol"].apply(set)
    out = np.zeros((len(index), len(symbols)), dtype=bool)
    for mth in np.unique(months):
        rows = months == mth
        if mth in sets.index:
            out[np.ix_(rows, [s in sets[mth] for s in symbols])] = True
    return out


def load_members(path: Path = OUT / "members.csv") -> pd.DataFrame:
    return pd.read_csv(path, dtype={"month": str})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--top", type=int, default=TOP)
    ap.add_argument("--out", default=str(OUT / "members.csv"))
    a = ap.parse_args()
    mem = monthly_members(daily_quote_volume(Path(a.data)), top=a.top)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    mem.to_csv(a.out, index=False)
    n = mem.groupby("month").size()
    print(f"{n.index[0]} ~ {n.index[-1]}：每月 {n.min()}~{n.max()} 个，曾进入过名单的共 {mem.symbol.nunique()} 个")


if __name__ == "__main__":
    main()
