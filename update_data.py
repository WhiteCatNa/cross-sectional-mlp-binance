"""增量更新行情到 data_live/（不改动 data/，保证历史研究结果可复现）

- 首次运行把 data/ 下的历史文件复制到 data_live/
- 4h K 线：先用 data.binance.vision 的每日文件补齐（每日文件次日才发布，最新通常落后 1~2 天），
  再用币安公开接口 /fapi/v1/klines 补上最近几根已收盘的 K 线（无需 API Key），模拟盘才能按时决策
- 资金费：data.binance.vision 只有月度文件，当月的用币安公开接口 /fapi/v1/fundingRate 补齐（无需 API Key）
- 已下架（历史数据在 STALE_DAYS 天前就截止）的合约跳过
"""
import argparse
import io
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from download import SYMBOLS, TRADFI_SYMBOLS, KCOLS, INTERVAL, _read_csv

SRC = Path(__file__).parent / "data"
DST = Path(__file__).parent / "data_live"
DAILY = "https://data.binance.vision/data/futures/um/daily/klines"
FAPI = "https://fapi.binance.com/fapi/v1/fundingRate"
FAPI_KLINES = "https://fapi.binance.com/fapi/v1/klines"
BAR_MS = 4 * 3600 * 1000
STALE_DAYS = 10


def _get(url, params=None, retries=4):
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code in (200, 404):
                return r
        except requests.RequestException:
            pass
        time.sleep(1.5 * (i + 1))
    return None


def update_klines(sym: str, today: pd.Timestamp, ref: pd.Timestamp) -> int:
    f = DST / f"{sym}_klines.csv.gz"
    if not f.exists():
        return 0
    k = pd.read_csv(f)
    last = pd.to_datetime(k["open_time"].max(), unit="ms")
    if ref - last > pd.Timedelta(days=STALE_DAYS):
        return 0  # 比全体数据的最后时间早 STALE_DAYS 天以上截止：已下架
    new = []
    for d in pd.date_range(last.normalize(), today - pd.Timedelta(days=1), freq="D"):
        r = _get(f"{DAILY}/{sym}/{INTERVAL}/{sym}-{INTERVAL}-{d:%Y-%m-%d}.zip")
        if r is None or r.status_code != 200:
            continue
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            new.append(_read_csv(z.read(z.namelist()[0]), KCOLS))
    new += _recent_klines(sym, max([int(k["open_time"].max())] + [int(x["open_time"].max()) for x in new]))
    if not new:
        return 0
    merged = pd.concat([k] + new).drop_duplicates("open_time", keep="last").sort_values("open_time")
    added = len(merged) - len(k)
    merged.to_csv(f, index=False)
    return added


def _recent_klines(sym: str, last_open_ms: int) -> list:
    """每日文件之后的最近 K 线，来自公开 REST 接口；只保留已收盘的（close_time 早于当前时刻）"""
    now_ms = int(pd.Timestamp.now('UTC').timestamp() * 1000)
    start, out = last_open_ms + BAR_MS, []
    while start + BAR_MS <= now_ms:
        r = _get(FAPI_KLINES, {"symbol": sym, "interval": INTERVAL, "startTime": start, "limit": 1500})
        if r is None or r.status_code != 200:
            break
        data = r.json()
        rows = [row for row in data if int(row[6]) < now_ms]
        if rows:
            df = pd.DataFrame(rows, columns=KCOLS)
            num = [c for c in KCOLS if c not in ("open_time", "close_time", "trades", "ignore")]
            df[num] = df[num].astype(float)
            df[["open_time", "close_time", "trades"]] = df[["open_time", "close_time", "trades"]].astype("int64")
            df["ignore"] = 0
            out.append(df)
        if len(data) < 1500:
            break
        start = int(data[-1][0]) + BAR_MS
    return out


def update_funding(sym: str, today: pd.Timestamp, ref: pd.Timestamp) -> int:
    f = DST / f"{sym}_funding.csv.gz"
    if not f.exists():
        return 0
    fr = pd.read_csv(f)
    last_ms = int(fr["calc_time"].max())
    if ref - pd.to_datetime(last_ms, unit="ms") > pd.Timedelta(days=STALE_DAYS):
        return 0
    rows, start = [], last_ms + 1
    while True:
        r = _get(FAPI, {"symbol": sym, "startTime": start, "limit": 1000})
        if r is None or r.status_code != 200:
            break
        data = r.json()
        if not data:
            break
        rows += data
        start = int(data[-1]["fundingTime"]) + 1
        if len(data) < 1000:
            break
    if not rows:
        return 0
    new = pd.DataFrame({"calc_time": [int(x["fundingTime"]) for x in rows],
                        "funding_interval_hours": pd.NA,
                        "last_funding_rate": [float(x["fundingRate"]) for x in rows]})
    merged = pd.concat([fr, new]).drop_duplicates("calc_time", keep="last").sort_values("calc_time")
    merged.to_csv(f, index=False)
    return len(merged) - len(fr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-tradfi", action="store_true")
    args = ap.parse_args()
    DST.mkdir(exist_ok=True)
    syms = SYMBOLS + ([] if args.no_tradfi else TRADFI_SYMBOLS)
    for s in syms:
        for kind in ("klines", "funding"):
            src, dst = SRC / f"{s}_{kind}.csv.gz", DST / f"{s}_{kind}.csv.gz"
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)
    today = pd.Timestamp.now('UTC').tz_localize(None).normalize()
    # 参考时间：全体合约中最晚的一根 K 线 / 资金费（用于判断下架，而不是和今天比较）
    kl_last = {s: pd.to_datetime(pd.read_csv(DST / f"{s}_klines.csv.gz", usecols=["open_time"])["open_time"].max(), unit="ms")
               for s in syms if (DST / f"{s}_klines.csv.gz").exists()}
    ref_k = max(kl_last.values())
    ref_f = ref_k

    def job(s):
        return s, update_klines(s, today, ref_k), update_funding(s, today, ref_f)

    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(job, syms))
    for s, nk, nf in results:
        if nk or nf:
            print(f"{s}: +{nk} 根 K 线, +{nf} 条资金费")
    skipped = [s for s, nk, nf in results if not nk and not nf]
    print(f"更新 {len(syms) - len(skipped)} 个合约；无新数据/已下架 {len(skipped)} 个: {skipped}")


if __name__ == "__main__":
    main()
