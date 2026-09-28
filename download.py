"""下载币安 U 本位永续合约 4h K线 + 资金费率（data.binance.vision 公开数据，无需 API Key）。"""
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

# 固定币池：2021 年前就已上市的主流永续合约。刻意不用"当前成交量排名"选币，以减少幸存者偏差。
UNIVERSE = [
    "BTC", "ETH", "BNB", "SOL", "XRP", "DOGE", "ADA", "AVAX", "LINK", "DOT",
    "LTC", "BCH", "TRX", "ETC", "XLM", "ATOM", "NEAR", "FIL", "UNI", "AAVE",
    "ALGO", "VET", "SAND", "MANA", "AXS", "EOS", "XTZ", "THETA", "EGLD", "HBAR",
    "GRT", "CRV", "SNX", "COMP", "RUNE", "KSM", "ZEC", "DASH", "IOTA", "NEO",
]
SYMBOLS = [s + "USDT" for s in UNIVERSE]
START, END = "2021-01", "2026-08"
INTERVAL = "4h"
BASE = "https://data.binance.vision/data/futures/um/monthly"
OUT = Path(__file__).parent / "data"
KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
         "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]


def _fetch_zip(url, retries=6):
    for i in range(retries):
        try:
            r = requests.get(url, timeout=30)
        except requests.RequestException:
            time.sleep(1.5 * (i + 1))
            continue
        if r.status_code == 404:
            return None
        if r.status_code != 200:
            time.sleep(1.5 * (i + 1))
            continue
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            return z.read(z.namelist()[0])
    print(f"  FAILED after retries: {url}")
    return None


def _read_csv(raw, cols=None):
    # 部分月份的文件带表头，部分不带
    first = raw.split(b"\n", 1)[0]
    has_header = not first[:1].isdigit()
    df = pd.read_csv(io.BytesIO(raw), header=0 if has_header else None)
    if cols is not None:
        df.columns = cols
    return df


def download_symbol(sym):
    if (OUT / f"{sym}_klines.csv.gz").exists():
        return sym, -1  # 已下载，跳过
    months = pd.period_range(START, END, freq="M").strftime("%Y-%m")
    kl, fr = [], []
    for m in months:
        raw = _fetch_zip(f"{BASE}/klines/{sym}/{INTERVAL}/{sym}-{INTERVAL}-{m}.zip")
        if raw:
            kl.append(_read_csv(raw, KCOLS))
        raw = _fetch_zip(f"{BASE}/fundingRate/{sym}/{sym}-fundingRate-{m}.zip")
        if raw:
            fr.append(_read_csv(raw))
    if not kl:
        return sym, 0
    k = pd.concat(kl).drop_duplicates("open_time").sort_values("open_time")
    k.to_csv(OUT / f"{sym}_klines.csv.gz", index=False)
    if fr:
        f = pd.concat(fr)
        f.columns = ["calc_time", "funding_interval_hours", "last_funding_rate"][: f.shape[1]]
        f.to_csv(OUT / f"{sym}_funding.csv.gz", index=False)
    return sym, len(k)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        for sym, n in ex.map(download_symbol, SYMBOLS):
            print(f"{sym}: {n} bars")
