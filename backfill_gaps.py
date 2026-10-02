"""补齐月度文件里缺失的 4h K 线与溢价指数（审查发现：2022-02-26~28、2022-04-01~02 约 25 个币缺数据）

    python backfill_gaps.py --src data --dst data_fixed

把 src 复制到 dst，再对每个币在"首尾真实数据之间"、长度不超过 MAX_FILL 天的缺口，从公开 REST 接口补齐：
- K 线：/fapi/v1/klines
- 溢价指数：/fapi/v1/premiumIndexKlines
超过 MAX_FILL 的缺口（下架后重新上市）不补。只补成交额 > 0 的 K 线，与 universe.py 的口径一致。
src 不做任何修改；补了哪些缺口写在 dst/backfill_log.csv。
"""
import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from download import KCOLS, SYMBOLS

BAR_MS = 4 * 3600 * 1000
MAX_FILL = pd.Timedelta(days=30)
API = "https://fapi.binance.com/fapi/v1"


def _get(path, params, retries=5):
    for i in range(retries):
        try:
            r = requests.get(f"{API}/{path}", params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (418, 429):
                time.sleep(int(r.headers.get('Retry-After', 5 * (i + 1))))
                continue
        except requests.RequestException:
            pass
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"{path} {params} 请求失败")


def gaps(open_ms: np.ndarray):
    """有效 open_time 序列里的缺口 [(第一根缺失, 最后一根缺失)]，单位 ms"""
    t = np.sort(open_ms)
    d = np.diff(t)
    return [(int(a + BAR_MS), int(b - BAR_MS)) for a, b, dd in zip(t[:-1], t[1:], d) if dd > BAR_MS]


def fetch(path, sym, lo, hi):
    rows = _get(path, {'symbol': sym, 'interval': '4h', 'startTime': lo, 'endTime': hi, 'limit': 1500})
    return [r for r in rows if lo <= int(r[0]) <= hi]


def fill(f: Path, path: str, sym: str, cols, valid_col=None, log=None):
    df = pd.read_csv(f)
    ok = df[valid_col] > 0 if valid_col else pd.Series(True, index=df.index)
    added = []
    for lo, hi in gaps(df.loc[ok, 'open_time'].values.astype('int64')):
        if pd.Timedelta(milliseconds=hi - lo) > MAX_FILL:
            continue
        rows = fetch(path, sym, lo, hi)
        new = pd.DataFrame([r[:len(cols)] for r in rows], columns=cols)
        new = new.apply(pd.to_numeric)
        if valid_col:
            new = new[new[valid_col] > 0]
        added.append(new)
        log.append({'symbol': sym, 'kind': path, 'from': pd.to_datetime(lo, unit='ms'),
                    'to': pd.to_datetime(hi, unit='ms'), 'missing': (hi - lo) // BAR_MS + 1, 'filled': len(new)})
    if added:
        out = pd.concat([df] + [a.reindex(columns=df.columns) for a in added])
        out = out.drop_duplicates('open_time', keep='first').sort_values('open_time')
        out.to_csv(f, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='data')
    ap.add_argument('--dst', default='data_fixed')
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    if dst.exists():
        raise SystemExit(f"{dst} 已存在，先删除或换个目录")
    shutil.copytree(src, dst, symlinks=False)
    log = []
    pcols = ["open_time", "premium_open", "premium_high", "premium_low", "premium_close"]
    for s in SYMBOLS:
        k = dst / f"{s}_klines.csv.gz"
        if k.exists():
            fill(k, 'klines', s, KCOLS, 'quote_volume', log)
        p = dst / f"{s}_premium.csv.gz"
        if p.exists():
            fill(p, 'premiumIndexKlines', s, pcols, None, log)
    lg = pd.DataFrame(log)
    lg.to_csv(dst / "backfill_log.csv", index=False)
    if len(lg):
        print(lg.groupby('kind')[['missing', 'filled']].sum())
        print(lg[lg.filled < lg.missing].to_string(index=False))


if __name__ == "__main__":
    main()
