"""下载币安归档里全部 USDT 本位永续合约（含已下架）的数据，用于按时点的动态币池（见 universe_rule.py）

    python fetch_universe.py --dst data_universe                     # 第一步：全部合约的 4h K 线、溢价指数、资金费
    python fetch_universe.py --dst data_universe --metrics members.csv  # 第二步：只给曾进过币池的币下载持仓量
    （云端加 --mirror s3：从 data.binance.vision 背后的公开 S3 桶下载，同一份归档）

先列出归档里实际有的月度文件（不靠 404 试探），月度文件下完后用每日文件补到昨天（资金费没有每日文件，只到上个完整月）。
文件格式和 data/ 一致（{sym}_klines / _premium / _funding / _metrics4h.csv.gz），已存在的文件跳过，可断点续跑。
进度写在 dst/progress.csv。
"""
import argparse
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

import update_data
from download import INTERVAL, KCOLS, _fetch_zip, _read_csv
from download_extra import PCOLS

VISION = "https://data.binance.vision/"
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/"
UM = "data/futures/um"
FCOLS = ["calc_time", "funding_interval_hours", "last_funding_rate"]


def list_keys(prefix: str, dirs: bool = False) -> list:
    """列出归档里某个前缀下的文件（dirs=True 时列下一级目录）；只有 S3 接口支持列目录"""
    out, marker = [], ""
    while True:
        params = {"prefix": prefix, "marker": marker, **({"delimiter": "/"} if dirs else {})}
        for i in range(8):
            try:
                r = requests.get(S3.rstrip("/"), params=params, timeout=60)
                if r.status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(2 * (i + 1))
        else:
            raise RuntimeError(f"列目录失败: {prefix}")
        keys = re.findall(r"<Key>([^<]*)</Key>", r.text)
        subs = [p for p in re.findall(r"<Prefix>([^<]*)</Prefix>", r.text) if p != prefix]
        out += subs if dirs else keys
        if "<IsTruncated>true</IsTruncated>" not in r.text:
            return out
        marker = (subs + keys)[-1]


def usdt_perps() -> list:
    syms = [d.rstrip("/").split("/")[-1] for d in list_keys(f"{UM}/monthly/klines/", dirs=True)]
    # 只要 USDT 永续：去掉交割合约（带 _）和下架改名的 SETTLED
    return sorted(s for s in syms if s.endswith("USDT") and "_" not in s and "SETTLED" not in s)


def _monthly_then_daily(root, sym, kind, cols, today):
    """先下全部月度文件，再用每日文件从最后一个月度文件的下个月补到昨天"""
    frames, last_month = [], None
    for k in sorted(k for k in list_keys(f"{UM}/monthly/{kind}/{sym}/{INTERVAL}/") if k.endswith(".zip")):
        raw = _fetch_zip(root + k)
        if raw:
            frames.append(_read_csv(raw, cols))
        last_month = k[-11:-4]
    if last_month is None:
        return None
    start = pd.Period(last_month, "M").end_time.normalize() + pd.Timedelta(days=1)
    for d in pd.date_range(start, today - pd.Timedelta(days=1), freq="D"):
        raw = _fetch_zip(f"{root}{UM}/daily/{kind}/{sym}/{INTERVAL}/{sym}-{INTERVAL}-{d:%Y-%m-%d}.zip")
        if raw:
            frames.append(_read_csv(raw, cols))
    frames = [f for f in frames if len(f)]
    if not frames:
        return None
    return pd.concat(frames).apply(pd.to_numeric).drop_duplicates("open_time").sort_values("open_time")


def _rows(f: Path) -> int:
    return len(pd.read_csv(f, usecols=[0])) if f.exists() else 0


def fetch_symbol(root, dst: Path, sym, today) -> dict:
    k_f, p_f, f_f = (dst / f"{sym}_{x}.csv.gz" for x in ("klines", "premium", "funding"))
    if not k_f.exists():
        k = _monthly_then_daily(root, sym, "klines", KCOLS, today)
        if k is not None:
            k.to_csv(k_f, index=False)
    if not p_f.exists():
        p = _monthly_then_daily(root, sym, "premiumIndexKlines", PCOLS, today)
        if p is not None:
            p.to_csv(p_f, index=False)
    if not f_f.exists():
        keys = sorted(k for k in list_keys(f"{UM}/monthly/fundingRate/{sym}/") if k.endswith(".zip"))
        raws = [_fetch_zip(root + k) for k in keys]
        fr = [f for f in (_read_csv(r, FCOLS) for r in raws if r) if len(f)]
        if fr:
            pd.concat(fr).drop_duplicates("calc_time").sort_values("calc_time").to_csv(f_f, index=False)
    return {"symbol": sym, "klines": _rows(k_f), "premium": _rows(p_f), "funding": _rows(f_f)}


def fetch_metrics(root, dst: Path, sym, today, window=None) -> dict:
    """持仓量等只有每日文件：从 K 线首日逐日下到昨天，按 4h 汇总（与 update_data 同一口径）。
    window=(起, 止)：只下这段（币池外的日子用不到，省请求）"""
    m_f, k_f = dst / f"{sym}_metrics4h.csv.gz", dst / f"{sym}_klines.csv.gz"
    if not m_f.exists() and k_f.exists():
        k = pd.read_csv(k_f, usecols=["open_time"])["open_time"]
        lo = max(pd.to_datetime(k.min(), unit="ms").normalize(), pd.Timestamp("2020-12-15"))
        hi = min(pd.to_datetime(k.max(), unit="ms").normalize() + pd.Timedelta(days=1), today - pd.Timedelta(days=1))
        if window is not None:
            lo, hi = max(lo, pd.Timestamp(window[0])), min(hi, pd.Timestamp(window[1]))
        got = []
        for d in pd.date_range(lo, hi, freq="D"):
            raw = _fetch_zip(f"{root}{UM}/daily/metrics/{sym}/{sym}-metrics-{d:%Y-%m-%d}.zip")
            if raw:
                got.append(update_data._parse_metrics(raw))
        got = [g for g in got if len(g)]
        if got:
            pd.concat(got).drop_duplicates("open_time", keep="last").sort_values("open_time").to_csv(m_f, index=False)
    return {"symbol": sym, "metrics4h": _rows(m_f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default="data_universe")
    ap.add_argument("--mirror", choices=["vision", "s3"], default="vision")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--today", default=None, help="补到这一天的前一天（默认今天 UTC）")
    ap.add_argument("--metrics", default=None, help="只给这个 CSV 里 symbol 列的币下载持仓量（有 start / end 列时只下这段）")
    ap.add_argument("--shard", default="0/1", help="k/n：只做第 k 份（多进程并行用）")
    a = ap.parse_args()
    root = S3 if a.mirror == "s3" else VISION
    dst = Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp(a.today) if a.today else pd.Timestamp.now("UTC").tz_localize(None).normalize()
    if a.metrics:
        tab = pd.read_csv(a.metrics).drop_duplicates("symbol").set_index("symbol")
        win = {s: (r.start, r.end) for s, r in tab.iterrows()} if "start" in tab else {}
        syms, prog = sorted(tab.index), "progress_metrics.csv"
        job = lambda root, dst, s, today: fetch_metrics(root, dst, s, today, win.get(s))
    else:
        syms, job, prog = usdt_perps(), fetch_symbol, "progress.csv"
    k, n = map(int, a.shard.split("/"))
    syms = syms[k::n]
    prog = prog if n == 1 else prog.replace(".csv", f"_{k}.csv")
    print(f"{len(syms)} 个合约", flush=True)
    rows = []
    with ThreadPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(lambda s: job(root, dst, s, today), syms), 1):
            rows.append(r)
            if i % 10 == 0 or i == len(syms):
                pd.DataFrame(rows).to_csv(dst / prog, index=False)
                print(f"{i}/{len(syms)} 完成", flush=True)


if __name__ == "__main__":
    main()
