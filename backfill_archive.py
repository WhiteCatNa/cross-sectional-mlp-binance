"""只用 data.binance.vision 公开归档补数据（云端拿不到币安 REST 接口时用）

    python backfill_archive.py --src data --dst data_fixed

把 src 复制到 dst，然后：
1. 补缺口：每个币在"首尾真实数据之间"、不超过 MAX_FILL 天的 4h K 线 / 溢价指数 / 持仓量缺口，逐日下载每日文件补齐
   （只补成交额 > 0 的 K 线，与 universe.py / backfill_gaps.py 口径一致）
2. 补到最新：K 线、溢价指数、持仓量用每日文件补到昨天；资金费用月度文件补到上个完整月
   （归档每日文件次日才发布，资金费没有每日文件，所以最新的几天到本月的资金费要等月度文件或在 Mac 上用 REST 补）
已下架（数据早于 STALE_DAYS 天截止）的币不往后补。src 不做任何修改；补了什么写在 dst/backfill_log.csv。
"""
import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import update_data
from backfill_gaps import BAR_MS, MAX_FILL, gaps
from download import INTERVAL, KCOLS, SYMBOLS, _read_csv
from download_extra import PCOLS

ARCHIVE = "https://data.binance.vision/data/futures/um"
# data.binance.vision 背后就是这个公开 S3 桶，内容相同；云端环境只放行 amazonaws.com 时用 --mirror s3
S3_MIRROR = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/"
FCOLS = ["calc_time", "funding_interval_hours", "last_funding_rate"]


def kline_url(sym, d):
    return f"{ARCHIVE}/daily/klines/{sym}/{INTERVAL}/{sym}-{INTERVAL}-{d:%Y-%m-%d}.zip"


def premium_url(sym, d):
    return f"{ARCHIVE}/daily/premiumIndexKlines/{sym}/{INTERVAL}/{sym}-{INTERVAL}-{d:%Y-%m-%d}.zip"


def funding_url(sym, m):
    return f"{ARCHIVE}/monthly/fundingRate/{sym}/{sym}-fundingRate-{m.strftime("%Y-%m")}.zip"


def metrics_url(sym, d):
    return f"{ARCHIVE}/daily/metrics/{sym}/{sym}-metrics-{d:%Y-%m-%d}.zip"


def fill_gaps(f: Path, sym: str, url_of, cols, valid_col, log, fetch, parse=None):
    df = pd.read_csv(f)
    ok = df[valid_col] > 0 if valid_col else pd.Series(True, index=df.index)
    added = []
    for lo, hi in gaps(df.loc[ok, "open_time"].values.astype("int64")):
        if pd.Timedelta(milliseconds=hi - lo) > MAX_FILL:
            continue
        got = []
        for d in pd.date_range(pd.to_datetime(lo, unit="ms").normalize(), pd.to_datetime(hi, unit="ms"), freq="D"):
            raw = fetch(url_of(sym, d))
            if raw is not None:
                got.append(parse(raw) if parse else _read_csv(raw, cols))
        got = [g for g in got if len(g)]
        new = pd.concat(got).apply(pd.to_numeric) if got else pd.DataFrame(columns=cols)
        new = new[(new.open_time >= lo) & (new.open_time <= hi)]
        if valid_col:
            new = new[new[valid_col] > 0]
        added.append(new)
        log.append({"symbol": sym, "kind": f.name.split("_", 1)[1].split(".")[0],
                    "from": pd.to_datetime(lo, unit="ms"), "to": pd.to_datetime(hi, unit="ms"),
                    "missing": (hi - lo) // BAR_MS + 1, "filled": len(new)})
    if any(len(a) for a in added):
        out = pd.concat([df] + [a.reindex(columns=df.columns) for a in added if len(a)])
        out = out.drop_duplicates("open_time", keep="first").sort_values("open_time")
        out.to_csv(f, index=False)


def extend_klines(f: Path, sym: str, today, ref, fetch) -> int:
    """K 线只用每日文件补到昨天（不调 REST），口径同 update_data.update_klines"""
    k = pd.read_csv(f)
    last = pd.to_datetime(k["open_time"].max(), unit="ms")
    if ref - last > pd.Timedelta(days=update_data.STALE_DAYS):
        return 0
    new = []
    for d in pd.date_range(last.normalize(), today - pd.Timedelta(days=1), freq="D"):
        raw = fetch(kline_url(sym, d))
        if raw is not None:
            new.append(_read_csv(raw, KCOLS))
    if not new:
        return 0
    merged = pd.concat([k] + new).drop_duplicates("open_time", keep="last").sort_values("open_time")
    merged.to_csv(f, index=False)
    return len(merged) - len(k)


def extend_funding(f: Path, sym: str, today, ref, fetch) -> int:
    """资金费用月度文件补到上个完整月（本月的月度文件下月初才发布）"""
    fr = pd.read_csv(f)
    last = pd.to_datetime(int(fr["calc_time"].max()), unit="ms")
    if ref - last > pd.Timedelta(days=update_data.STALE_DAYS):
        return 0
    new = []
    for m in pd.period_range(last.to_period("M"), today.to_period("M") - 1, freq="M"):
        raw = fetch(funding_url(sym, m))
        if raw is not None:
            x = _read_csv(raw)
            x.columns = FCOLS[: x.shape[1]]
            new.append(x)
    if not new:
        return 0
    merged = pd.concat([fr] + new).drop_duplicates("calc_time", keep="last").sort_values("calc_time")
    merged.to_csv(f, index=False)
    return len(merged) - len(fr)


def coverage(d: Path) -> pd.DataFrame:
    """每个文件的起止时间和 30 天内缺口的根数（K 线只数成交额 > 0 的）"""
    rows = []
    for f in sorted(d.glob("*.csv.gz")):
        sym, kind = f.name.split(".")[0].split("_", 1)
        df = pd.read_csv(f)
        key = "calc_time" if kind == "funding" else "open_time"
        t = df.loc[df["quote_volume"] > 0, key] if kind == "klines" else df[key]
        t = np.sort(t.values.astype("int64"))
        miss = sum((b - a) // BAR_MS + 1 for a, b in gaps(t) if b - a <= MAX_FILL // pd.Timedelta("1ms")) \
            if kind != "funding" else 0
        rows.append({"symbol": sym, "kind": kind, "first": pd.to_datetime(t[0], unit="ms"),
                     "last": pd.to_datetime(t[-1], unit="ms"), "rows": len(t), "missing_4h_bars": miss})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data")
    ap.add_argument("--dst", default="data_fixed")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mirror", choices=["vision", "s3"], default="vision",
                    help="s3：改从 data.binance.vision 的源 S3 桶下载（同一份归档）")
    ap.add_argument("--today", default=None, help="补到这一天的前一天（默认今天 UTC）")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    if dst.exists():
        raise SystemExit(f"{dst} 已存在，先删除或换个目录")
    shutil.copytree(src, dst, symlinks=False)
    fetch = update_data._daily_zip
    if a.mirror == "s3":
        fetch = lambda url, _f=fetch: _f(url.replace("https://data.binance.vision/", S3_MIRROR))
    today = pd.Timestamp(a.today) if a.today else pd.Timestamp.now("UTC").tz_localize(None).normalize()
    ref = max(pd.to_datetime(pd.read_csv(dst / f"{s}_klines.csv.gz", usecols=["open_time"])["open_time"].max(), unit="ms")
              for s in SYMBOLS if (dst / f"{s}_klines.csv.gz").exists())

    def job(s):
        log, ext = [], {"symbol": s}
        k, p, m, fr = (dst / f"{s}_{x}.csv.gz" for x in ("klines", "premium", "metrics4h", "funding"))
        if k.exists():
            fill_gaps(k, s, kline_url, KCOLS, "quote_volume", log, fetch)
            ext["klines"] = extend_klines(k, s, today, ref, fetch)
        if p.exists():
            fill_gaps(p, s, premium_url, PCOLS, None, log, fetch)
        if m.exists():
            fill_gaps(m, s, metrics_url, pd.read_csv(m, nrows=0).columns.tolist(), None, log, fetch,
                      update_data._parse_metrics)
        if fr.exists():
            ext["funding"] = extend_funding(fr, s, today, ref, fetch)
        # 溢价指数 / 持仓量补到最新直接复用 update_data（同一个下载函数，口径一致）
        update_data.DST = dst
        if p.exists():
            ext["premium"] = update_data.update_premium(s, today, ref, fetch)
        if m.exists():
            ext["metrics4h"] = update_data.update_metrics(s, today, ref, fetch)
        return log, ext

    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, [s for s in SYMBOLS]))
    lg = pd.DataFrame([r for log, _ in res for r in log])
    lg.to_csv(dst / "backfill_log.csv", index=False)
    print(pd.DataFrame([e for _, e in res]).fillna(0).set_index("symbol").sum().rename("新增行数").to_string())
    if len(lg):
        print(lg.groupby("kind")[["missing", "filled"]].sum())
        print("仍未补上的缺口：")
        print(lg[lg.filled < lg.missing].to_string(index=False))


if __name__ == "__main__":
    main()
