"""复现 60 币币池的选取（按时点选取，避免幸存者偏差）

规则：在 2020-12 就已在币安 U 本位上市的全部 USDT 永续合约中，按 2020-12 的 4h K 线成交额（quote_volume）
从高到低取前 60。包含之后已下架的合约（SRM、BZRX、WAVES 等），不按"现在仍是主流"挑币。

数据来自 data.binance.vision 的公开文件（无需 API Key）。结果写入 results/universe_rank_2020_12.csv，
并与 download.SYMBOLS 比对。
"""
import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from download import SYMBOLS, KCOLS, _fetch_zip, _read_csv

BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
MONTHLY = "https://data.binance.vision/data/futures/um/monthly/klines"
MONTH = "2020-12"
OUT = Path(__file__).parent / "results" / "universe_rank_2020_12.csv"


def list_um_symbols() -> list:
    syms, marker = [], None
    prefix = "data/futures/um/monthly/klines/"
    while True:
        params = {"delimiter": "/", "prefix": prefix, **({"marker": marker} if marker else {})}
        r = requests.get(BUCKET, params=params, timeout=30)
        r.raise_for_status()
        found = re.findall(rf"<Prefix>{prefix}([^/]+)/</Prefix>", r.text)
        syms += found
        if "<IsTruncated>true</IsTruncated>" not in r.text or not found:
            return sorted(set(syms))
        marker = f"{prefix}{found[-1]}/"


def december_volume(sym: str):
    raw = _fetch_zip(f"{MONTHLY}/{sym}/4h/{sym}-4h-{MONTH}.zip")   # 带重试；404（当月未上市）返回 None
    if raw is None:
        return sym, None
    df = _read_csv(raw, KCOLS)
    return sym, float(df["quote_volume"].astype(float).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    usdt = [s for s in list_um_symbols() if s.endswith("USDT")]
    with ThreadPoolExecutor(args.workers) as ex:
        vols = dict(ex.map(december_volume, usdt))
    listed = {s: v for s, v in vols.items() if v is not None}
    rank = pd.Series(listed).sort_values(ascending=False).rename("quote_volume_2020_12")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rank.rename_axis("symbol").reset_index().to_csv(OUT, index=False)

    top = list(rank.index[:args.top])
    print(f"{MONTH} 已上市的 USDT 永续：{len(listed)} 个；取成交额前 {args.top}")
    print(f"与 download.SYMBOLS 一致: {top == SYMBOLS}")
    if top != SYMBOLS:
        print("  只在新结果里:", sorted(set(top) - set(SYMBOLS)), " 只在 download.SYMBOLS 里:", sorted(set(SYMBOLS) - set(top)))


if __name__ == "__main__":
    main()
