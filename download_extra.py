"""下载资金费相关的补充数据（data.binance.vision 公开数据）

1. 溢价指数 4h K 线（月度文件）-> data/{sym}_premium.csv.gz
   列：open_time, premium_open, premium_high, premium_low, premium_close
   资金费 = 结算周期内溢价指数的均值 + clamp(利率 - 溢价, ±0.05%)，因此溢价指数可以提前估计下一次资金费
2. 持仓量等衍生指标（每日文件，5 分钟一条）-> 汇总成 4h 后存 data/{sym}_metrics4h.csv.gz
   列：open_time, oi, oi_value, top_ls_account, top_ls_position, global_ls, taker_ls_vol, n_obs

时点：5 分钟记录按 floor(create_time, 4h) 归入 4h 桶——恰好在收盘时刻生成的记录归入下一根 K 线，
决策时（第 t 根收盘）只用到严格早于收盘时刻的记录。oi 等取桶内最后一条，taker_ls_vol 取桶内均值。
"""
import argparse
import io
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from download import SYMBOLS, START, END, _read_csv

OUT = Path(__file__).parent / "data"
MONTHLY = "https://data.binance.vision/data/futures/um/monthly/premiumIndexKlines"
DAILY = "https://data.binance.vision/data/futures/um/daily/metrics"
PCOLS = ["open_time", "premium_open", "premium_high", "premium_low", "premium_close",
         "_v", "close_time", "_qv", "_n", "_tb", "_tq", "_ig"]
_local = threading.local()


def _session() -> requests.Session:
    """每个线程各用一个会话（requests.Session 不保证线程安全）"""
    if not hasattr(_local, 's'):
        _local.s = requests.Session()
    return _local.s


def fetch(url, retries=5):
    for i in range(retries):
        try:
            r = _session().get(url, timeout=30)
        except requests.RequestException:
            time.sleep(1.0 * (i + 1))
            continue
        if r.status_code == 404:
            return None
        if r.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                return z.read(z.namelist()[0])
        time.sleep(1.0 * (i + 1))
    print(f"  FAILED: {url}", flush=True)
    return None


def premium(sym):
    f = OUT / f"{sym}_premium.csv.gz"
    if f.exists():
        return sym, -1
    parts = []
    for m in pd.period_range(START, END, freq="M").strftime("%Y-%m"):
        raw = fetch(f"{MONTHLY}/{sym}/4h/{sym}-4h-{m}.zip")
        if raw:
            parts.append(_read_csv(raw, PCOLS))
    if not parts:
        return sym, 0
    df = pd.concat(parts).drop_duplicates("open_time").sort_values("open_time")
    df = df[["open_time", "premium_open", "premium_high", "premium_low", "premium_close"]]
    df.to_csv(f, index=False)
    return sym, len(df)


def _agg_metrics(raw: bytes) -> pd.DataFrame:
    d = pd.read_csv(io.BytesIO(raw))
    if d.empty:
        return d
    d["create_time"] = pd.to_datetime(d["create_time"])
    d = d.drop_duplicates("create_time").sort_values("create_time")
    d["bucket"] = d["create_time"].dt.floor("4h")
    g = d.groupby("bucket")
    out = pd.DataFrame({
        "oi": g["sum_open_interest"].last(),
        "oi_value": g["sum_open_interest_value"].last(),
        "top_ls_account": g["count_toptrader_long_short_ratio"].last(),
        "top_ls_position": g["sum_toptrader_long_short_ratio"].last(),
        "global_ls": g["count_long_short_ratio"].last(),
        "taker_ls_vol": g["sum_taker_long_short_vol_ratio"].mean(),
        "n_obs": g.size(),
    })
    out.index.name = "bucket"
    return out.reset_index()


def metrics(sym, start="2020-12-15", end=None):
    f = OUT / f"{sym}_metrics4h.csv.gz"
    if f.exists():
        return sym, -1
    end = end or pd.Period(END, freq="M").end_time.strftime("%Y-%m-%d")
    days = pd.date_range(start, end, freq="D")
    parts = []
    for d in days:
        raw = fetch(f"{DAILY}/{sym}/{sym}-metrics-{d:%Y-%m-%d}.zip")
        if raw is None:
            continue
        a = _agg_metrics(raw)
        if len(a):
            parts.append(a)
    if not parts:
        return sym, 0
    df = pd.concat(parts).drop_duplicates("bucket", keep="last").sort_values("bucket")
    # 与 K 线文件保持一致：open_time 为毫秒时间戳
    df.insert(0, "open_time", ((df.pop("bucket") - pd.Timestamp(0)) // pd.Timedelta("1ms")).astype("int64"))
    df.to_csv(f, index=False)
    return sym, len(df)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["premium", "metrics", "all"], default="all")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    jobs = ([premium] if args.what in ("premium", "all") else []) + ([metrics] if args.what in ("metrics", "all") else [])
    for fn in jobs:
        with ThreadPoolExecutor(args.workers) as ex:
            for sym, n in ex.map(fn, SYMBOLS):
                print(f"{fn.__name__} {sym}: {n}", flush=True)
