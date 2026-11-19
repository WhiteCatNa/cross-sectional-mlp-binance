"""增量更新行情到 data_live/（不改动 data/，保证历史研究结果可复现）

- 首次运行把 data/ 下的历史文件复制到 data_live/
- 4h K 线：先用 data.binance.vision 的每日文件补齐（每日文件次日才发布，最新通常落后 1~2 天），
  再用币安公开接口 /fapi/v1/klines 补上最近几根已收盘的 K 线（无需 API Key），模拟盘才能按时决策
- 资金费：data.binance.vision 只有月度文件，当月的用币安公开接口 /fapi/v1/fundingRate 补齐（无需 API Key）
- 溢价指数 4h K 线与持仓量等衍生指标（--no-extras 可跳过）：用 data.binance.vision 的每日文件补齐，
  汇总口径与 download_extra.py 相同（持仓量按 floor(4h) 分桶）。每日文件次日才发布，因此最新 1~2 天缺失——
  够做事后的前向评估，但实盘当天决策时这些特征是旧的
- 已下架（历史数据在 STALE_DAYS 天前就截止）的合约跳过
"""
import argparse
import io
import json
import shutil
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from download import SYMBOLS, TRADFI_SYMBOLS, KCOLS, INTERVAL, _read_csv
from download_extra import PCOLS, _agg_metrics

SRC = Path(__file__).parent / "data"
DST = Path(__file__).parent / "data_live"
DAILY = "https://data.binance.vision/data/futures/um/daily/klines"
FAPI = "https://fapi.binance.com/fapi/v1/fundingRate"
FAPI_KLINES = "https://fapi.binance.com/fapi/v1/klines"
PREMIUM_DAILY = "https://data.binance.vision/data/futures/um/daily/premiumIndexKlines"
METRICS_DAILY = "https://data.binance.vision/data/futures/um/daily/metrics"
BAR_MS = 4 * 3600 * 1000
STALE_DAYS = 10


_local = threading.local()

# P3 (2026-11-15): every calendar day whose daily zip could not be fetched is recorded instead
# of being silently skipped, so a one-off 5xx/network failure cannot be frozen into data_live.
_MISSING: list[dict] = []
_MISSING_LOCK = threading.Lock()


def _record_missing(kind: str, sym: str, day, reason: str) -> None:
    with _MISSING_LOCK:
        _MISSING.append({'kind': kind, 'symbol': sym, 'day': str(pd.Timestamp(day).date()), 'reason': reason})


def _fetch_daily(url: str, attempts: int = 3):
    """Fetch one daily zip with retries. Returns (bytes|None, status).

    404 means the file is legitimately absent (before listing / not yet published), which is not
    an error. Anything else that survives the retries is reported as failed and recorded.
    """
    last = 'unknown'
    for i in range(attempts):
        r = _get(url, retries=2)
        if r is None:
            last = 'request_failed'
        elif r.status_code == 404:
            return None, 'absent'
        elif r.status_code == 200:
            try:
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    return z.read(z.namelist()[0]), 'ok'
            except zipfile.BadZipFile as exc:
                last = f'bad_zip:{exc}'
        else:
            last = f'http_{r.status_code}'
        if i + 1 < attempts:
            time.sleep(1.0 * (i + 1))
    return None, f'failed:{last}'


def _get(url, params=None, retries=4):
    """每个线程复用一个连接会话（逐日补充数据要发几千个小请求，每次新建连接很慢）"""
    if not hasattr(_local, 's'):
        _local.s = requests.Session()
    for i in range(retries):
        try:
            r = _local.s.get(url, params=params, timeout=30)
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
        raw, status = _fetch_daily(f"{DAILY}/{sym}/{INTERVAL}/{sym}-{INTERVAL}-{d:%Y-%m-%d}.zip")
        if status == 'ok':
            new.append(_read_csv(raw, KCOLS))
        elif status != 'absent':
            _record_missing('klines', sym, d, status)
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


def _daily_zip(url: str):
    """下载一个每日 zip 并返回其中唯一文件的内容；不存在（尚未发布）或失败时返回 None"""
    data, status = _fetch_daily(url)
    _local.last_status = status
    return data


def _append_daily(f: Path, today: pd.Timestamp, ref: pd.Timestamp, url_of, parse, fetch=_daily_zip) -> int:
    """按天补齐一个以 open_time 为键的文件：从最后一根所在的那天（重新汇总，覆盖可能不完整的旧值）补到昨天。
    是否已下架按同一合约的 K 线文件判断（补充数据本身可能落后很久，不能拿它和 ref 比）"""
    kf = f.with_name(f.name.split("_")[0] + "_klines.csv.gz")
    if not f.exists() or not kf.exists():
        return 0
    if ref - pd.to_datetime(pd.read_csv(kf, usecols=["open_time"])["open_time"].max(), unit="ms") > pd.Timedelta(days=STALE_DAYS):
        return 0
    old = pd.read_csv(f)
    last = pd.to_datetime(old["open_time"].max(), unit="ms")
    new = []
    for d in pd.date_range(last.normalize(), today - pd.Timedelta(days=1), freq="D"):
        raw = fetch(url_of(d))
        if raw is None:
            _record_missing(f.name.split('_')[1].split('.')[0], f.name.split('_')[0], d,
                            getattr(_local, 'last_status', 'absent_or_failed'))
        else:
            df = parse(raw)
            if len(df):
                new.append(df[old.columns])
    if not new:
        return 0
    merged = pd.concat([old] + new).drop_duplicates("open_time", keep="last").sort_values("open_time")
    merged.to_csv(f, index=False)
    return len(merged) - len(old)


def _parse_premium(raw: bytes) -> pd.DataFrame:
    return _read_csv(raw, PCOLS)


def _parse_metrics(raw: bytes) -> pd.DataFrame:
    a = _agg_metrics(raw)
    if a.empty:
        return a
    a.insert(0, "open_time", ((a.pop("bucket") - pd.Timestamp(0)) // pd.Timedelta("1ms")).astype("int64"))
    return a


def update_premium(sym: str, today: pd.Timestamp, ref: pd.Timestamp, fetch=_daily_zip) -> int:
    return _append_daily(DST / f"{sym}_premium.csv.gz", today, ref,
                         lambda d: f"{PREMIUM_DAILY}/{sym}/{INTERVAL}/{sym}-{INTERVAL}-{d:%Y-%m-%d}.zip",
                         _parse_premium, fetch)


def update_metrics(sym: str, today: pd.Timestamp, ref: pd.Timestamp, fetch=_daily_zip) -> int:
    return _append_daily(DST / f"{sym}_metrics4h.csv.gz", today, ref,
                         lambda d: f"{METRICS_DAILY}/{sym}/{sym}-metrics-{d:%Y-%m-%d}.zip",
                         _parse_metrics, fetch)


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
    ap.add_argument("--no-extras", action="store_true", help="不更新溢价指数与持仓量（只有加密货币合约有）")
    args = ap.parse_args()
    DST.mkdir(exist_ok=True)
    syms = SYMBOLS + ([] if args.no_tradfi else TRADFI_SYMBOLS)
    for s in syms:
        for kind in ("klines", "funding", "premium", "metrics4h"):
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
        extra = (0, 0) if args.no_extras else (update_premium(s, today, ref_k), update_metrics(s, today, ref_k))
        return s, update_klines(s, today, ref_k), update_funding(s, today, ref_f), *extra

    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(job, syms))
    for s, nk, nf, npr, nm in results:
        if nk or nf or npr or nm:
            print(f"{s}: +{nk} 根 K 线, +{nf} 条资金费, +{npr} 根溢价指数, +{nm} 个持仓量 4h 桶")
    skipped = [s for s, nk, nf, *_ in results if not nk and not nf]
    print(f"更新 {len(syms) - len(skipped)} 个合约；无新数据/已下架 {len(skipped)} 个: {skipped}")
    report = {'generated_at': pd.Timestamp.now('UTC').isoformat(), 'missing_count': len(_MISSING),
              'kinds': {k: sum(1 for m in _MISSING if m['kind'] == k) for k in ('klines', 'premium', 'metrics4h')},
              'missing': _MISSING}
    (DST / '_missing_days.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    if _MISSING:
        print(f"警告：有 {len(_MISSING)} 个每日文件未能获取，已记录到 {DST / '_missing_days.json'}；"
              f"下次运行会重试这些日子（不会永久跳过）")


if __name__ == "__main__":
    main()
