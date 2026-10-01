"""下载币安 U 本位永续合约 4h K线 + 资金费率（data.binance.vision 公开数据，无需 API Key）。"""
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

# 币池（按时点选取，避免幸存者偏差）：2020-12 已在币安 U 本位上市的全部 80 个 USDT 永续合约中，
# 按 2020-12 的 4h K 线成交额（quote_volume）取前 60。包含之后已下架的合约（如 SRM、BZRX、WAVES），
# 下架后数据自然截止；不按"现在仍是主流"挑币。选取过程见 select_universe.py，排名见 results/universe_rank_2020_12.csv。
SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "XRPUSDT", "LTCUSDT", "LINKUSDT", "BCHUSDT", "YFIUSDT", "SUSHIUSDT", "XLMUSDT", "ADAUSDT",
    "GRTUSDT", "EOSUSDT", "BNBUSDT", "DOTUSDT", "UNIUSDT", "ZILUSDT", "AAVEUSDT", "EGLDUSDT", "THETAUSDT", "TRXUSDT",
    "ETCUSDT", "COMPUSDT", "WAVESUSDT", "FILUSDT", "CRVUSDT", "VETUSDT", "YFIIUSDT", "XMRUSDT", "SNXUSDT", "SXPUSDT",
    "1INCHUSDT", "MKRUSDT", "BANDUSDT", "XTZUSDT", "ZECUSDT", "ALGOUSDT", "OMGUSDT", "AVAXUSDT", "DASHUSDT", "KSMUSDT",
    "ATOMUSDT", "CVCUSDT", "AXSUSDT", "SOLUSDT", "NEOUSDT", "DOGEUSDT", "RSRUSDT", "BZRXUSDT", "TRBUSDT", "RUNEUSDT",
    "BELUSDT", "NEARUSDT", "CTKUSDT", "DEFIUSDT", "KAVAUSDT", "RENUSDT", "SRMUSDT", "BALUSDT", "SKLUSDT", "ALPHAUSDT",
]
# 传统金融（TradFi）永续合约：股票 / ETF / 贵金属 / 大宗商品。历史很短（最早 2025-03），只用于描述性研究。
TRADFI_SYMBOLS = [
    "PAXGUSDT", "XAUUSDT", "XAUTUSDT", "XAGUSDT", "XPTUSDT", "XPDUSDT", "COPPERUSDT", "CLUSDT", "NATGASUSDT",
    "SPYUSDT", "QQQUSDT", "AAPLUSDT", "AMZNUSDT", "GOOGLUSDT", "METAUSDT", "MSFTUSDT", "NVDAUSDT", "TSLAUSDT",
    "COINUSDT", "HOODUSDT", "MSTRUSDT",
]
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
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tradfi", action="store_true", help="同时下载传统金融永续合约")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    todo = SYMBOLS + (TRADFI_SYMBOLS if args.tradfi else [])
    with ThreadPoolExecutor(args.workers) as ex:
        for sym, n in ex.map(download_symbol, todo):
            print(f"{sym}: {n} bars", flush=True)
