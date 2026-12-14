"""Download and build two strictly isolated, unfakeable 4h blind OOS stress-test bundles:

1. Dataset A (`u16_4h_blind_forward_202612.npz`):
   - All 16 canonical `u16` Binance USDT perpetuals from `2021-01-01` through the latest complete
     UTC day in December 2026 (`2026-12-11` / `2026-12-10`), with `2026-09-01..2026-12-11` 100%
     out-of-time and never seen during V7-V16 research.
   - Stitches ONLY rows `>= 2026-09-01` onto isolated copies of local `data/{SYM}_*.csv.gz` inside
     `checkpoints/rl_crypto_next/blind_oos_audit/raw_u16_ext/` (NEVER touches `data/`!).
   - Verifies strict causal prefix parity (`max_abs_err < 1e-5`, ideally `0.00e+00`) against frozen
     `checkpoints/rl_crypto_next/bundles/u16_binance_4h_bundle.npz` on EVERY bar `< 2026-09-01`.

2. Dataset B (`unseen16_4h_blind_bundle.npz`):
   - 16 high-liquidity Binance USDT perpetuals with ZERO overlap with `u60` and `u16`
     (`2023-06-01` .. latest complete UTC day in Dec 2026).
   - Uses `BTCUSDT` strictly as a read-only external market benchmark for `btc_beta`, `idio_ret`,
     `btc_trend`, `btc_corr`, and Ex-BTC Alpha evaluation (stored in `btc_ref_ret1`, NEVER in
     the 16-coin tradable universe or cross-sectional ranks!).
   - Exact `core_env.CryptoMarketBundle` schema (`X_odd: [T, 16, 40]`, `X_even: [T, 16, 24]`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import http.client
import io
import json
import math
import os
from pathlib import Path
import shutil
import ssl
from tempfile import NamedTemporaryFile
import threading
import time
from urllib.parse import urlparse
import zipfile

import numpy as np
import pandas as pd

from roles.rsi_20261115 import ROOT
from roles.rsi_20261115.causal_data import atomic_json_write, build_causal_panel
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.blind_oos_audit import (
    BLIND_AUDIT_CKPT_DIR,
    BLIND_DL_CACHE_DIR,
    BLIND_FORWARD_START,
    DEFAULT_PROXY,
    RAW_U16_EXT_DIR,
    RAW_UNSEEN16_DIR,
    U16_FORWARD_BUNDLE_PATH,
    UNSEEN16_BUNDLE_PATH,
    UNSEEN16_CANDIDATE_POOL,
)
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    MARKET_EVEN_DIM,
    MARKET_ODD_DIM,
    CryptoMarketBundle,
    _bundle_sha256,
    _causal_last_nonzero,
    _even_rank_2d,
    _odd_rank_2d,
    _rolling_shrunk_cov,
    build_crypto_bundle,
    load_crypto_bundle,
)

KLINE_COLS = [
    'open_time', 'open', 'high', 'low', 'close', 'volume',
    'close_time', 'quote_volume', 'trades', 'taker_buy_base', 'taker_buy_quote', 'ignore',
]
PREM_COLS = ['open_time', 'premium_open', 'premium_high', 'premium_low', 'premium_close']
FUND_COLS = ['calc_time', 'funding_interval_hours', 'last_funding_rate']
METRICS_COLS = [
    'open_time', 'oi', 'oi_value', 'top_ls_account',
    'top_ls_position', 'global_ls', 'taker_ls_vol', 'n_obs',
]

VISION_HOST = 'data.binance.vision'
FAPI_HOST = 'fapi.binance.com'
SEP1_2026_MS = int(pd.Timestamp(BLIND_FORWARD_START).timestamp() * 1000)

_TLS_CTX = ssl.create_default_context()
_THREAD_LOCAL = threading.local()


# ---------------------------------------------------------------------------
# Persistent Keep-Alive Stdlib HTTPS Fetcher (with HTTP Proxy Tunnel Support)
# ---------------------------------------------------------------------------

def _resolve_proxy(proxy: str | None) -> tuple[str, int] | None:
    raw = proxy if proxy is not None else (os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') or DEFAULT_PROXY)
    if not raw or raw.lower() in ('none', 'direct', 'off'):
        return None
    u = urlparse(raw if '://' in raw else f'http://{raw}')
    if not u.hostname:
        return None
    return (u.hostname, int(u.port or 80))


def _get_conn(host: str, proxy_hp: tuple[str, int] | None, timeout: float = 25.0) -> http.client.HTTPSConnection:
    conns: dict[str, http.client.HTTPSConnection] = getattr(_THREAD_LOCAL, 'conns', None)
    if conns is None:
        conns = {}
        _THREAD_LOCAL.conns = conns
    conn = conns.get(host)
    if conn is None:
        if proxy_hp is not None:
            conn = http.client.HTTPSConnection(proxy_hp[0], proxy_hp[1], timeout=timeout, context=_TLS_CTX)
            conn.set_tunnel(host, 443)
        else:
            conn = http.client.HTTPSConnection(host, 443, timeout=timeout, context=_TLS_CTX)
        conns[host] = conn
    return conn


def _reset_conn(host: str) -> None:
    conns: dict[str, http.client.HTTPSConnection] | None = getattr(_THREAD_LOCAL, 'conns', None)
    if conns and host in conns:
        try:
            conns[host].close()
        except Exception:
            pass
        conns.pop(host, None)


def _http_request(
    host: str,
    path: str,
    *,
    method: str = 'GET',
    proxy_hp: tuple[str, int] | None = None,
    retries: int = 5,
    timeout: float = 25.0,
) -> tuple[int, bytes]:
    last_err = ''
    for attempt in range(retries):
        try:
            conn = _get_conn(host, proxy_hp, timeout=timeout)
            conn.request(method, path, headers={'User-Agent': 'rl-crypto-blind-audit/1.0', 'Connection': 'keep-alive'})
            resp = conn.getresponse()
            body = resp.read()
            status = int(resp.status)
            if status in (200, 404):
                return status, body
            _reset_conn(host)
            last_err = f'HTTP {status}'
        except Exception as exc:  # noqa: BLE001
            _reset_conn(host)
            last_err = f'{type(exc).__name__}: {exc}'
        time.sleep(min(0.4 * (2 ** attempt), 6.0))
    raise RuntimeError(f'Failed {method} https://{host}{path} after {retries} retries ({last_err})')


def _is_valid_zip(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 48:
        return False
    try:
        with zipfile.ZipFile(path, 'r') as zf:
            return len(zf.namelist()) > 0
    except zipfile.BadZipFile:
        return False


def _download_vision_zip(
    url_path: str,
    dest: Path,
    *,
    proxy_hp: tuple[str, int] | None,
    allow_404: bool = False,
) -> tuple[Path, str]:
    if _is_valid_zip(dest):
        return dest, 'cached'
    dest.parent.mkdir(parents=True, exist_ok=True)
    status, body = _http_request(VISION_HOST, url_path, method='GET', proxy_hp=proxy_hp, retries=5, timeout=25.0)
    if status == 404:
        if allow_404:
            return dest, 'missing_404'
        raise FileNotFoundError(f'404 on https://{VISION_HOST}{url_path}')
    # Validate zip archive in memory before writing atomically
    with zipfile.ZipFile(io.BytesIO(body), 'r') as zf:
        if not zf.namelist():
            raise ValueError(f'Empty zip archive at {url_path}')
    with NamedTemporaryFile(dir=dest.parent, prefix=f'.{dest.name}.', suffix='.tmp', delete=False) as tf:
        tf.write(body)
        tmp = tf.name
    os.replace(tmp, dest)
    return dest, 'downloaded'


def _download_jobs_parallel(
    jobs: list[tuple[str, Path, bool]],
    *,
    proxy_hp: tuple[str, int] | None,
    max_workers: int = 32,
    label: str = 'download',
) -> dict:
    t0 = time.perf_counter()
    stats = {'total': len(jobs), 'downloaded': 0, 'cached': 0, 'missing_404': 0}
    if not jobs:
        stats['elapsed_sec'] = 0.0
        return stats
    with ThreadPoolExecutor(max_workers=int(max_workers)) as ex:
        futs = [ex.submit(_download_vision_zip, u, p, proxy_hp=proxy_hp, allow_404=a404) for u, p, a404 in jobs]
        done = 0
        for fut in as_completed(futs):
            _, st = fut.result()
            stats[st] = stats.get(st, 0) + 1
            done += 1
            if done % 1000 == 0 or done == len(jobs):
                dt = max(time.perf_counter() - t0, 1e-3)
                print(
                    f'  [{label}] {done}/{len(jobs)} ({done/dt:.1f}/s) '
                    f'dl={stats["downloaded"]} cached={stats["cached"]} 404={stats["missing_404"]}',
                    flush=True,
                )
    stats['elapsed_sec'] = round(time.perf_counter() - t0, 2)
    return stats


def _fetch_fapi_funding(symbol: str, start_ms: int, end_ms: int, proxy_hp: tuple[str, int] | None) -> pd.DataFrame:
    rows: list[dict] = []
    cur = int(start_ms)
    while cur < int(end_ms):
        path = f'/fapi/v1/fundingRate?symbol={symbol}&startTime={cur}&endTime={int(end_ms)}&limit=1000'
        status, body = _http_request(FAPI_HOST, path, method='GET', proxy_hp=proxy_hp, retries=5, timeout=25.0)
        if status != 200:
            raise RuntimeError(f'FAPI fundingRate HTTP {status} for {symbol}')
        data = json.loads(body.decode('utf-8'))
        if not data:
            break
        rows.extend(data)
        nxt = int(data[-1]['fundingTime']) + 1
        if nxt <= cur or len(data) < 1000:
            break
        cur = nxt
    if not rows:
        return pd.DataFrame(columns=FUND_COLS)
    return pd.DataFrame({
        'calc_time': [int(x['fundingTime']) for x in rows],
        'funding_interval_hours': [np.nan] * len(rows),
        'last_funding_rate': [float(x['fundingRate']) for x in rows],
    })


# ---------------------------------------------------------------------------
# CSV Parsing & Metrics Aggregation Helpers (Exact `download_extra.py` Schema)
# ---------------------------------------------------------------------------

def _read_zip_csv_bytes(zip_path: Path) -> bytes:
    with zipfile.ZipFile(zip_path, 'r') as zf:
        return zf.read(zf.namelist()[0])


def _has_header_numeric_col0(raw: bytes) -> bool:
    nl = raw.find(b'\n')
    first = raw[:nl] if nl >= 0 else raw
    tok = first.split(b',', 1)[0].strip()
    return not tok.isdigit()


def _parse_klines_zip(zip_path: Path) -> pd.DataFrame:
    raw = _read_zip_csv_bytes(zip_path)
    has_hdr = _has_header_numeric_col0(raw)
    df = pd.read_csv(io.BytesIO(raw), header=0 if has_hdr else None)
    df = df.iloc[:, :12].copy()
    df.columns = KLINE_COLS
    for c in ('open_time', 'close_time', 'trades'):
        df[c] = pd.to_numeric(df[c], errors='coerce').astype('int64')
    for c in ('open', 'high', 'low', 'close', 'volume', 'quote_volume', 'taker_buy_base', 'taker_buy_quote'):
        df[c] = pd.to_numeric(df[c], errors='coerce').astype(np.float64)
    df['ignore'] = 0
    return df


def _parse_premium_zip(zip_path: Path) -> pd.DataFrame:
    raw = _read_zip_csv_bytes(zip_path)
    has_hdr = _has_header_numeric_col0(raw)
    df = pd.read_csv(io.BytesIO(raw), header=0 if has_hdr else None, usecols=[0, 1, 2, 3, 4])
    df.columns = PREM_COLS
    df['open_time'] = pd.to_numeric(df['open_time'], errors='coerce').astype('int64')
    for c in PREM_COLS[1:]:
        df[c] = pd.to_numeric(df[c], errors='coerce').astype(np.float64)
    return df


def _parse_funding_zip(zip_path: Path) -> pd.DataFrame:
    raw = _read_zip_csv_bytes(zip_path)
    has_hdr = _has_header_numeric_col0(raw)
    df = pd.read_csv(io.BytesIO(raw), header=0 if has_hdr else None)
    df = df.iloc[:, :3].copy()
    df.columns = FUND_COLS
    df['calc_time'] = pd.to_numeric(df['calc_time'], errors='coerce').astype('int64')
    df['funding_interval_hours'] = pd.to_numeric(df['funding_interval_hours'], errors='coerce')
    df['last_funding_rate'] = pd.to_numeric(df['last_funding_rate'], errors='coerce').astype(np.float64)
    return df


def _parse_metrics_zip_to_4h(zip_path: Path) -> pd.DataFrame:
    """Exact replica of `download_extra._agg_metrics` + `update_data._parse_metrics`."""
    raw = _read_zip_csv_bytes(zip_path)
    d = pd.read_csv(io.BytesIO(raw))
    if d.empty:
        return pd.DataFrame(columns=METRICS_COLS)
    d['create_time'] = pd.to_datetime(d['create_time'])
    d = d.drop_duplicates('create_time').sort_values('create_time')
    d['bucket'] = d['create_time'].dt.floor('4h')
    g = d.groupby('bucket')
    out = pd.DataFrame({
        'oi': g['sum_open_interest'].last(),
        'oi_value': g['sum_open_interest_value'].last(),
        'top_ls_account': g['count_toptrader_long_short_ratio'].last(),
        'top_ls_position': g['sum_toptrader_long_short_ratio'].last(),
        'global_ls': g['count_long_short_ratio'].last(),
        'taker_ls_vol': g['sum_taker_long_short_vol_ratio'].mean(),
        'n_obs': g.size(),
    })
    out.index.name = 'bucket'
    out = out.reset_index()
    out.insert(0, 'open_time', ((out.pop('bucket') - pd.Timestamp(0)) // pd.Timedelta('1ms')).astype('int64'))
    return out[METRICS_COLS]


def _month_range(start_ym: str, end_ym: str) -> list[str]:
    return list(pd.period_range(start_ym, end_ym, freq='M').strftime('%Y-%m'))


def _day_range(start_ymd: str, end_ymd: str) -> list[str]:
    return [d.strftime('%Y-%m-%d') for d in pd.date_range(start_ymd, end_ymd, freq='D')]


def _detect_latest_complete_day(
    symbols: list[str],
    candidate_days_desc: list[str],
    proxy_hp: tuple[str, int] | None,
) -> str:
    """Return latest UTC date where ALL symbols have daily klines + premium + metrics on Binance Vision."""
    for day in candidate_days_desc:
        urls = []
        for sym in symbols:
            urls.append(f'/data/futures/um/daily/klines/{sym}/4h/{sym}-4h-{day}.zip')
            urls.append(f'/data/futures/um/daily/premiumIndexKlines/{sym}/4h/{sym}-4h-{day}.zip')
            urls.append(f'/data/futures/um/daily/metrics/{sym}/{sym}-metrics-{day}.zip')

        def _check(u: str) -> bool:
            st, _ = _http_request(VISION_HOST, u, method='HEAD', proxy_hp=proxy_hp, retries=3, timeout=15.0)
            return st == 200

        with ThreadPoolExecutor(max_workers=24) as ex:
            ok = all(ex.map(_check, urls))
        if ok:
            return day
    raise RuntimeError(f'No complete UTC day found in {candidate_days_desc} across all {len(symbols)} symbols')


def _write_csv_gz_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', suffix='.csv.gz', delete=False) as tf:
        tmp = tf.name
    try:
        df.to_csv(tmp, index=False, compression='gzip')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _write_sha256_sidecar(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    digest = h.hexdigest()
    path.with_name(f'{path.name}.sha256').write_text(f'{digest}  {path.name}\n', encoding='utf-8')
    return digest


# ---------------------------------------------------------------------------
# Dataset A: True Forward Blind u16 (2021-01-01 .. 2026-12-11)
# ---------------------------------------------------------------------------

def build_u16_forward_blind_bundle(
    *,
    proxy_hp: tuple[str, int] | None,
    dl_cache_dir: Path = BLIND_DL_CACHE_DIR,
    raw_ext_dir: Path = RAW_U16_EXT_DIR,
    out_bundle_path: Path = U16_FORWARD_BUNDLE_PATH,
    frozen_u16_path: Path = BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz',
    max_workers: int = 32,
) -> dict:
    """Download 2026-09..2026-12 for canonical u16, stitch onto isolated copies of data/, build & verify."""
    t0 = time.perf_counter()
    frozen_b16 = load_crypto_bundle(cache_path=frozen_u16_path)
    u16_syms = list(frozen_b16.symbols)

    cand_days = ['2026-12-11', '2026-12-10', '2026-12-09', '2026-12-08', '2026-12-07']
    end_day = _detect_latest_complete_day(u16_syms, cand_days, proxy_hp)
    end_exclusive = (pd.Timestamp(end_day) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    dec_days = _day_range('2026-12-01', end_day)
    metrics_days = _day_range('2026-09-01', end_day)
    months_fwd = ['2026-09', '2026-10', '2026-11']
    print(f'[Dataset A: u16 Forward Blind] symbols={len(u16_syms)} | latest complete UTC day={end_day} (end_excl={end_exclusive})', flush=True)

    # Queue all Binance Vision downloads
    jobs: list[tuple[str, Path, bool]] = []
    for sym in u16_syms:
        for ym in months_fwd:
            jobs.append((f'/data/futures/um/monthly/klines/{sym}/4h/{sym}-4h-{ym}.zip',
                         dl_cache_dir / 'monthly/klines' / sym / f'{sym}-4h-{ym}.zip', False))
            jobs.append((f'/data/futures/um/monthly/premiumIndexKlines/{sym}/4h/{sym}-4h-{ym}.zip',
                         dl_cache_dir / 'monthly/premium' / sym / f'{sym}-4h-{ym}.zip', False))
            jobs.append((f'/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip',
                         dl_cache_dir / 'monthly/funding' / sym / f'{sym}-fundingRate-{ym}.zip', False))
        for d in dec_days:
            jobs.append((f'/data/futures/um/daily/klines/{sym}/4h/{sym}-4h-{d}.zip',
                         dl_cache_dir / 'daily/klines' / sym / f'{sym}-4h-{d}.zip', False))
            jobs.append((f'/data/futures/um/daily/premiumIndexKlines/{sym}/4h/{sym}-4h-{d}.zip',
                         dl_cache_dir / 'daily/premium' / sym / f'{sym}-4h-{d}.zip', False))
        for d in metrics_days:
            jobs.append((f'/data/futures/um/daily/metrics/{sym}/{sym}-metrics-{d}.zip',
                         dl_cache_dir / 'daily/metrics' / sym / f'{sym}-metrics-{d}.zip', True))

    dl_stats = _download_jobs_parallel(jobs, proxy_hp=proxy_hp, max_workers=max_workers, label='u16_fwd')

    # Fetch 2026-12 funding from FAPI REST concurrently
    dec_start_ms = int(pd.Timestamp('2026-12-01').timestamp() * 1000)
    dec_end_ms = int(pd.Timestamp(end_exclusive).timestamp() * 1000)
    fapi_funding: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(_fetch_fapi_funding, sym, dec_start_ms, dec_end_ms, proxy_hp): sym for sym in u16_syms}
        for fut in as_completed(futs):
            sym = futs[fut]
            fapi_funding[sym] = fut.result()

    # Stitch onto copies of local data/{SYM}_*.csv.gz inside raw_ext_dir (NEVER touch data/!)
    src_data_dir = ROOT / 'data'
    raw_ext_dir.mkdir(parents=True, exist_ok=True)
    for sym in u16_syms:
        # 1. Klines
        old_k = pd.read_csv(src_data_dir / f'{sym}_klines.csv.gz')
        k_parts = [old_k]
        for ym in months_fwd:
            k_parts.append(_parse_klines_zip(dl_cache_dir / 'monthly/klines' / sym / f'{sym}-4h-{ym}.zip'))
        for d in dec_days:
            k_parts.append(_parse_klines_zip(dl_cache_dir / 'daily/klines' / sym / f'{sym}-4h-{d}.zip'))
        k_new = pd.concat(k_parts[1:], ignore_index=True)
        k_new = k_new[k_new['open_time'] >= SEP1_2026_MS]
        k_all = pd.concat([old_k, k_new], ignore_index=True).drop_duplicates('open_time', keep='first').sort_values('open_time')
        _write_csv_gz_atomic(k_all, raw_ext_dir / f'{sym}_klines.csv.gz')

        # 2. Premium
        old_p = pd.read_csv(src_data_dir / f'{sym}_premium.csv.gz')
        p_parts = []
        for ym in months_fwd:
            p_parts.append(_parse_premium_zip(dl_cache_dir / 'monthly/premium' / sym / f'{sym}-4h-{ym}.zip'))
        for d in dec_days:
            p_parts.append(_parse_premium_zip(dl_cache_dir / 'daily/premium' / sym / f'{sym}-4h-{d}.zip'))
        p_new = pd.concat(p_parts, ignore_index=True)
        p_new = p_new[p_new['open_time'] >= SEP1_2026_MS]
        p_all = pd.concat([old_p, p_new], ignore_index=True).drop_duplicates('open_time', keep='first').sort_values('open_time')
        _write_csv_gz_atomic(p_all, raw_ext_dir / f'{sym}_premium.csv.gz')

        # 3. Funding
        old_f = pd.read_csv(src_data_dir / f'{sym}_funding.csv.gz')
        f_parts = [_parse_funding_zip(dl_cache_dir / 'monthly/funding' / sym / f'{sym}-fundingRate-{ym}.zip') for ym in months_fwd]
        if len(fapi_funding[sym]):
            f_parts.append(fapi_funding[sym])
        f_new = pd.concat(f_parts, ignore_index=True)
        f_new = f_new[f_new['calc_time'] >= SEP1_2026_MS]
        f_all = pd.concat([old_f, f_new], ignore_index=True).drop_duplicates('calc_time', keep='first').sort_values('calc_time')
        _write_csv_gz_atomic(f_all, raw_ext_dir / f'{sym}_funding.csv.gz')

        # 4. Metrics4h
        old_m = pd.read_csv(src_data_dir / f'{sym}_metrics4h.csv.gz')
        m_parts = []
        for d in metrics_days:
            zp = dl_cache_dir / 'daily/metrics' / sym / f'{sym}-metrics-{d}.zip'
            if zp.is_file():
                df_m = _parse_metrics_zip_to_4h(zp)
                if len(df_m):
                    m_parts.append(df_m)
        m_new = pd.concat(m_parts, ignore_index=True) if m_parts else pd.DataFrame(columns=METRICS_COLS)
        if len(m_new):
            m_new = m_new[m_new['open_time'] >= SEP1_2026_MS]
        m_all = pd.concat([old_m, m_new], ignore_index=True).drop_duplicates('open_time', keep='first').sort_values('open_time')
        _write_csv_gz_atomic(m_all, raw_ext_dir / f'{sym}_metrics4h.csv.gz')

    # Build bundle via exact canonical `core_env.build_crypto_bundle`
    ext_bundle = build_crypto_bundle(
        symbols=u16_syms,
        data_dir=raw_ext_dir,
        end_exclusive=end_exclusive,
        cache_path=out_bundle_path,
        force_rebuild=True,
    )

    # CRITICAL CAUSAL VERIFICATION against frozen u16_binance_4h_bundle.npz (< 2026-09-01)
    T_frz = len(frozen_b16.timestamps)
    assert ext_bundle.symbols == frozen_b16.symbols, 'Symbol order mismatch!'
    assert ext_bundle.timestamps[:T_frz].equals(frozen_b16.timestamps), 'Timestamp prefix mismatch!'
    assert np.array_equal(ext_bundle.alive[:T_frz], frozen_b16.alive), 'Alive prefix mismatch!'

    prefix_max_err: dict[str, float] = {}
    for field in ('X_odd', 'X_even', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk'):
        a_ext = np.asarray(getattr(ext_bundle, field)[:T_frz], dtype=np.float64)
        a_frz = np.asarray(getattr(frozen_b16, field), dtype=np.float64)
        err = float(np.max(np.abs(a_ext - a_frz)))
        prefix_max_err[field] = err
        assert err < 1e-5, f'CAUSAL PREFIX VIOLATION in {field}: max_abs_err={err:.3e} >= 1e-5!'

    for field in ('X_odd', 'X_even', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk'):
        arr = np.asarray(getattr(ext_bundle, field))
        assert np.isfinite(arr).all(), f'Non-finite values in u16_forward.{field}!'

    fwd_mask = ext_bundle.timestamps >= pd.Timestamp(BLIND_FORWARD_START)
    n_fwd_bars = int(np.sum(fwd_mask))
    assert n_fwd_bars >= 550, f'Expected >= 550 blind forward bars, got {n_fwd_bars}'

    file_sha = _write_sha256_sidecar(out_bundle_path)
    meta = {
        'dataset': 'u16_4h_blind_forward_202612',
        'symbols': u16_syms,
        'n_coins': len(u16_syms),
        'total_bars_4h': int(len(ext_bundle.timestamps)),
        'frozen_prefix_bars_4h': int(T_frz),
        'blind_forward_bars_4h': n_fwd_bars,
        'start_utc': str(ext_bundle.timestamps[0]),
        'frozen_end_utc': str(frozen_b16.timestamps[-1]),
        'blind_start_utc': str(ext_bundle.timestamps[T_frz]),
        'blind_end_utc': str(ext_bundle.timestamps[-1]),
        'end_exclusive': end_exclusive,
        'latest_complete_utc_day': end_day,
        'x_odd_shape': list(ext_bundle.X_odd.shape),
        'x_even_shape': list(ext_bundle.X_even.shape),
        'prefix_max_abs_err': prefix_max_err,
        'max_prefix_err_overall': max(prefix_max_err.values()),
        'bundle_data_sha256': ext_bundle.data_sha256,
        'file_sha256': file_sha,
        'download_stats': dl_stats,
        'elapsed_sec': round(time.perf_counter() - t0, 2),
    }
    atomic_json_write(out_bundle_path.with_suffix('.meta.json'), meta)
    print(
        f'[Dataset A DONE] bars={len(ext_bundle.timestamps)} (+{n_fwd_bars} blind bars: '
        f'{meta["blind_start_utc"]}..{meta["blind_end_utc"]}) | '
        f'max_prefix_err={meta["max_prefix_err_overall"]:.2e} | sha256={file_sha[:16]}... | {meta["elapsed_sec"]}s',
        flush=True,
    )
    return meta


# ---------------------------------------------------------------------------
# Dataset B: Unseen-16 Brand-New Coins NEVER in u16 nor u60 (2023-06 .. 2026-12)
# ---------------------------------------------------------------------------

def _build_unseen16_bundle_with_external_btc(
    unseen_syms: list[str],
    raw_dir: Path,
    end_exclusive: str,
    start_inclusive: str = '2023-06-01',
) -> tuple[CryptoMarketBundle, np.ndarray, np.ndarray]:
    """Exact `core_env.build_crypto_bundle` causal feature formulas on 16 unseen coins,
    using `BTCUSDT` strictly as a read-only external benchmark (never in tradable universe or XS ranks)."""
    assert 'BTCUSDT' not in unseen_syms
    all_syms = ['BTCUSDT'] + list(unseen_syms)
    market, _ = build_causal_panel(all_syms, raw_dir, end_exclusive=end_exclusive, use_causal_funding=True)
    ts_all = pd.DatetimeIndex(market.index)

    # Restrict strictly to [start_inclusive, end_exclusive)
    keep_t = ts_all >= pd.Timestamp(start_inclusive)
    timestamps = ts_all[keep_t]
    T = len(timestamps)
    N = len(unseen_syms)

    alive_all = np.asarray(market.alive[keep_t], dtype=bool)
    close_all = np.asarray(market.close[keep_t], dtype=np.float64)
    funding_all = np.where(alive_all, np.nan_to_num(np.asarray(market.funding[keep_t], dtype=np.float64), nan=0.0), 0.0)

    # Read-only BTCUSDT benchmark series (column 0)
    btc_alive = alive_all[:, 0]
    btc_close = close_all[:, 0]
    lc_btc = pd.Series(np.where(btc_alive & (btc_close > 0), np.log(np.maximum(btc_close, 1e-12)), np.nan), index=timestamps)
    r1_btc_df = lc_btc.diff().clip(-0.30, 0.30)
    ret1_btc = np.where(btc_alive, r1_btc_df.fillna(0.0).to_numpy(np.float64), 0.0)
    r_btc_clean = pd.Series(np.where(btc_alive, ret1_btc, np.nan), index=timestamps)
    v42_btc = r_btc_clean.rolling(42, min_periods=12).std().clip(0.005, 0.50).fillna(0.015).clip(lower=0.005)
    btc_mom42 = np.where(
        btc_alive,
        np.nan_to_num(np.tanh(((lc_btc - lc_btc.shift(42)) / (v42_btc * math.sqrt(42.0))) / 2.0).to_numpy(np.float64), nan=0.0),
        0.0,
    ).astype(np.float32)

    # Pure 16 unseen coins (columns 1..16)
    alive = alive_all[:, 1:]
    close = close_all[:, 1:]
    funding_raw = funding_all[:, 1:]

    lc = pd.DataFrame(np.where(alive & (close > 0), np.log(np.maximum(close, 1e-12)), np.nan), index=timestamps, columns=unseen_syms)
    r1_df = lc.diff().clip(-0.30, 0.30)
    ret1_raw = r1_df.fillna(0.0).to_numpy(np.float64)
    ret1 = np.where(alive, ret1_raw, 0.0).astype(np.float32)
    r1_clean_df = pd.DataFrame(np.where(alive, ret1_raw, np.nan), index=timestamps, columns=unseen_syms)

    # Strictly causal realized vols (exact core_env.py lines 292-299)
    v6 = r1_clean_df.rolling(6, min_periods=3).std().clip(0.005, 0.60).fillna(0.005)
    v18 = r1_clean_df.rolling(18, min_periods=6).std().clip(0.005, 0.50).fillna(0.015)
    v42 = r1_clean_df.rolling(42, min_periods=12).std().clip(0.005, 0.50).fillna(0.015)
    v126 = r1_clean_df.rolling(126, min_periods=24).std().clip(0.005, 0.50).fillna(0.015)
    v252 = r1_clean_df.rolling(252, min_periods=42).std().clip(0.005, 0.50).fillna(0.015)
    v_ref_df = v42.clip(lower=0.005)
    vol_ref = np.where(alive, v_ref_df.to_numpy(np.float64), 0.015).astype(np.float32)
    v6_arr = np.where(alive, v6.to_numpy(np.float64), 0.015).astype(np.float32)

    # BTC beta & idiosyncratic return against read-only external BTCUSDT
    btc_var = r_btc_clean.rolling(126, min_periods=24).var().clip(lower=1e-6)
    btc_cov = r1_clean_df.rolling(126, min_periods=24).cov(r_btc_clean)
    btc_beta_df = btc_cov.div(btc_var, axis=0).clip(-2.0, 4.0).fillna(1.0)
    btc_beta = np.where(alive, btc_beta_df.to_numpy(np.float64), 1.0).astype(np.float32)
    idio_df = r1_clean_df.sub(btc_beta_df.mul(r_btc_clean.fillna(0.0), axis=0))
    iv126 = idio_df.rolling(126, min_periods=24).std().clip(0.005, 0.50).fillna(0.015)

    def _tn(x) -> np.ndarray:
        arr = x.to_numpy(np.float64) if hasattr(x, 'to_numpy') else np.asarray(x, dtype=np.float64)
        return np.where(alive, np.nan_to_num(arr, nan=0.0), 0.0).astype(np.float32)

    # ---- SIGN-ODD MARKET CHANNELS (40, exact core_env.py lines 316-396) ----
    horizons = (1, 2, 6, 18, 42, 126, 252)
    moms = {h: _tn(np.tanh(((lc - lc.shift(h)) / (v_ref_df * math.sqrt(float(h)))) / 2.0)) for h in horizons}

    def _macd(fast: int, slow: int) -> np.ndarray:
        raw = (
            lc.ewm(span=fast, adjust=False, min_periods=fast).mean()
            - lc.ewm(span=slow, adjust=False, min_periods=slow).mean()
        ) / (v_ref_df * math.sqrt(float(slow)))
        return _tn(np.tanh(raw / 2.0))

    macd_1, macd_2, macd_3 = _macd(6, 18), _macd(18, 54), _macd(42, 126)
    idios = {
        h: _tn(np.tanh((idio_df.rolling(h, min_periods=max(4, h // 3)).sum() / (iv126 * math.sqrt(float(h)))) / 2.0))
        for h in (6, 18, 42, 126)
    }

    rk_m6 = _odd_rank_2d(moms[6], alive)
    rk_m18 = _odd_rank_2d(moms[18], alive)
    rk_m42 = _odd_rank_2d(moms[42], alive)
    rk_m126 = _odd_rank_2d(moms[126], alive)
    rk_id42 = _odd_rank_2d(idios[42], alive)

    f_df = pd.DataFrame(funding_raw, index=timestamps, columns=unseen_syms)
    f_last = _causal_last_nonzero(funding_raw)
    f_sum18 = f_df.rolling(18, min_periods=1).sum()
    f_sum42 = f_df.rolling(42, min_periods=1).sum()
    f_sum168 = f_df.rolling(168, min_periods=1).sum()
    f_accel = f_sum18 / 18.0 - f_sum168 / 168.0
    f_last_odd = _tn(np.tanh(f_last / 0.0005))
    f_18_odd = _tn(np.tanh(f_sum18 / 0.003))
    f_42_odd = _tn(np.tanh(f_sum42 / 0.006))
    f_168_odd = _tn(np.tanh(f_sum168 / 0.020))
    f_acc_odd = _tn(np.tanh(f_accel / 0.0002))
    rk_f42 = _odd_rank_2d(f_42_odd, alive)
    rk_f168 = _odd_rank_2d(f_168_odd, alive)

    prem_raw = np.asarray(getattr(market, 'premium', np.zeros((len(ts_all), N + 1))), dtype=np.float64)[keep_t, 1:]
    prem_df = pd.DataFrame(np.where(alive, prem_raw, np.nan), index=timestamps, columns=unseen_syms).ffill(limit=6)
    prem_cur = _tn(np.tanh(prem_df / 0.002))
    prem_e6 = _tn(np.tanh(prem_df.ewm(span=6, adjust=False, min_periods=1).mean() / 0.002))
    prem_e42 = _tn(np.tanh(prem_df.ewm(span=42, adjust=False, min_periods=1).mean() / 0.002))
    rk_prem6 = _odd_rank_2d(prem_e6, alive)

    def _log_lsr(attr_name: str, scale: float = 1.0) -> np.ndarray:
        raw = getattr(market, attr_name, None)
        if raw is None:
            return np.zeros((T, N), dtype=np.float32)
        arr = np.asarray(raw, dtype=np.float64)[keep_t, 1:]
        valid_pos = alive & np.isfinite(arr) & (arr > 0.0)
        safe = np.where(valid_pos, np.clip(arr, 0.2, 5.0), 1.0)
        val = np.tanh(np.log(safe) * scale)
        return np.where(valid_pos, val, 0.0).astype(np.float32)

    ls_taker = _log_lsr('taker_ls_vol', 2.0)
    ls_global = _log_lsr('global_ls', 1.0)
    ls_top_pos = _log_lsr('top_ls_position', 1.0)
    rk_ls_taker = _odd_rank_2d(ls_taker, alive)
    rk_ls_top = _odd_rank_2d(ls_top_pos, alive)

    acc_1 = _tn(moms[6] - moms[42])
    acc_2 = _tn(moms[42] - moms[126])
    up_v = r1_df.clip(lower=0.0).pow(2).rolling(42, min_periods=12).mean()
    dn_v = (-r1_df).clip(lower=0.0).pow(2).rolling(42, min_periods=12).mean()
    semi_asym = _tn((up_v - dn_v) / (up_v + dn_v + 1e-8))
    alive_cnt = np.maximum(alive.sum(axis=1, keepdims=True), 1)
    breadth = np.repeat(np.sum(np.sign(moms[42]) * alive, axis=1, keepdims=True) / alive_cnt, N, axis=1)
    breadth = np.where(alive, breadth, 0.0).astype(np.float32)
    btc_trend = np.repeat(btc_mom42[:, None], N, axis=1)
    btc_trend = np.where(alive, btc_trend, 0.0).astype(np.float32)

    X_odd = np.stack([
        moms[1], moms[2], moms[6], moms[18], moms[42], moms[126], moms[252],
        macd_1, macd_2, macd_3,
        idios[6], idios[18], idios[42], idios[126],
        rk_m6, rk_m18, rk_m42, rk_m126, rk_id42,
        f_last_odd, f_18_odd, f_42_odd, f_168_odd, f_acc_odd, rk_f42, rk_f168,
        prem_cur, prem_e6, prem_e42, rk_prem6,
        ls_taker, ls_global, ls_top_pos, rk_ls_taker, rk_ls_top,
        acc_1, acc_2, semi_asym, breadth, btc_trend,
    ], axis=-1).astype(np.float32)
    assert X_odd.shape == (T, N, MARKET_ODD_DIM)

    # ---- SIGN-EVEN MARKET CHANNELS (24, exact core_env.py lines 399-457) ----
    vrat_1 = _tn(np.tanh(np.log(v18 / v126)))
    vrat_2 = _tn(np.tanh(np.log(v42 / v252)))
    v_abs = _tn(np.tanh(np.log(v42 * math.sqrt(float(BARS_PER_YEAR)) / 0.80)))
    v_rk = _even_rank_2d(_tn(v42), alive)
    vofv = _tn(np.tanh(v6.rolling(18, min_periods=6).std() / v42 - 0.5))

    qv = np.asarray(getattr(market, 'quote_vol', np.zeros((len(ts_all), N + 1))), dtype=np.float64)[keep_t, 1:]
    qv_df = pd.DataFrame(np.where(alive & (qv > 0), np.log1p(np.maximum(qv, 0.0)), np.nan), index=timestamps, columns=unseen_syms)
    qv_z = qv_df.sub(qv_df.rolling(42, min_periods=12).mean()).div(qv_df.rolling(42, min_periods=12).std().clip(lower=0.1))
    qv_z_arr = _tn(np.tanh(qv_z / 2.0))
    qv_rk = _even_rank_2d(_tn(qv_df.fillna(0.0)), alive)

    def _oi_chg(span_bars: int) -> np.ndarray:
        oi_raw = np.asarray(getattr(market, 'oi_value', getattr(market, 'oi', np.zeros((len(ts_all), N + 1)))), dtype=np.float64)[keep_t, 1:]
        oi_df = pd.DataFrame(np.where(alive & (oi_raw > 0), np.log1p(np.maximum(oi_raw, 0.0)), np.nan), index=timestamps, columns=unseen_syms).ffill(limit=6)
        d_oi = oi_df - oi_df.shift(span_bars)
        return _tn(np.tanh(d_oi / 0.15))

    oi_d6 = _oi_chg(6)
    oi_d42 = _oi_chg(42)
    oi_rk = _even_rank_2d(oi_d42, alive)

    f_abs = _tn(np.tanh(np.abs(f_42_odd)))
    prem_abs = _tn(np.tanh(np.abs(prem_e6)))
    p_hi = np.asarray(getattr(market, 'premium_hi', np.zeros((len(ts_all), N + 1))), dtype=np.float64)[keep_t, 1:]
    p_lo = np.asarray(getattr(market, 'premium_lo', np.zeros((len(ts_all), N + 1))), dtype=np.float64)[keep_t, 1:]
    prem_rng = _tn(np.tanh(pd.DataFrame(np.where(alive, p_hi - p_lo, np.nan)).fillna(0.0) / 0.004))
    lsr_conv = _tn(np.abs(ls_top_pos))

    def _xs_disp(arr: np.ndarray) -> np.ndarray:
        vals = np.where(alive, arr, np.nan)
        sd = np.nanstd(vals, axis=1, keepdims=True)
        sd = np.where(np.isfinite(sd), sd, 0.0)
        return np.where(alive, np.repeat(np.tanh((sd - 0.30) * 2.0), N, axis=1), 0.0).astype(np.float32)

    disp_m42 = _xs_disp(moms[42])
    disp_f42 = _xs_disp(f_42_odd)
    r_btc_s = pd.Series(ret1_btc.astype(np.float32), index=timestamps)
    btc_corr_df = r1_clean_df.rolling(42, min_periods=18).corr(r_btc_s).clip(-1.0, 1.0).fillna(0.5)
    btc_corr = _tn(btc_corr_df)
    btc_beta_even = _tn(np.tanh((btc_beta_df - 1.0) / 1.0))

    tod = ((timestamps.hour // 4).to_numpy(np.float64)) * (2.0 * math.pi / 6.0)
    tod_sin = np.where(alive, np.repeat(np.sin(tod)[:, None], N, axis=1), 0.0).astype(np.float32)
    tod_cos = np.where(alive, np.repeat(np.cos(tod)[:, None], N, axis=1), 0.0).astype(np.float32)

    r_mkt_abs = np.nanmean(np.where(alive, np.abs(ret1), np.nan), axis=1, keepdims=True)
    r_mkt_abs = np.nan_to_num(r_mkt_abs, nan=0.01)
    mkt_turb = np.where(alive, np.repeat(np.tanh((r_mkt_abs / 0.012) - 1.0), N, axis=1), 0.0).astype(np.float32)
    abs_m18 = _tn(np.abs(moms[18]))
    abs_m126 = _tn(np.abs(moms[126]))
    frac_alive = np.where(alive, np.repeat(alive.sum(axis=1, keepdims=True).astype(np.float64) / float(N), N, axis=1), 0.0).astype(np.float32)

    X_even = np.stack([
        vrat_1, vrat_2, v_abs, v_rk, vofv,
        qv_z_arr, qv_rk, oi_d6, oi_d42, oi_rk,
        f_abs, prem_abs, prem_rng, lsr_conv,
        disp_m42, disp_f42, btc_corr, btc_beta_even,
        tod_sin, tod_cos, mkt_turb, abs_m18, abs_m126, frac_alive,
    ], axis=-1).astype(np.float32)
    assert X_even.shape == (T, N, MARKET_EVEN_DIM)

    cov_shrunk = _rolling_shrunk_cov(np.where(alive, ret1_raw, np.nan), window=42, shrink=0.35, var_floor=0.005 ** 2)
    funding_arr = funding_raw.astype(np.float32)
    sha = _bundle_sha256(timestamps, list(unseen_syms), ret1, funding_arr, X_odd, X_even)

    bundle = CryptoMarketBundle(
        timestamps=timestamps,
        symbols=list(unseen_syms),
        btc_idx=0,  # Placeholder for dataclass; true read-only BTC return stored in `btc_ref_ret1`!
        alive=alive,
        ret1=ret1,
        funding=funding_arr,
        vol_ref=vol_ref,
        v6=v6_arr,
        btc_beta=btc_beta,
        cov_shrunk=cov_shrunk,
        X_odd=X_odd,
        X_even=X_even,
        data_sha256=sha,
    )
    return bundle, ret1_btc.astype(np.float32), btc_alive.astype(bool)


def _select_verified_unseen_symbols(
    candidates: list[str],
    n_target: int,
    proxy_hp: tuple[str, int] | None,
    probe_day: str = '2026-12-10',
) -> list[str]:
    """Probe candidates in parallel for continuous 2023-06..2026-12 availability and pick first `n_target` clean coins."""
    def _probe_one(sym: str) -> tuple[str, bool]:
        urls = [
            f'/data/futures/um/monthly/klines/{sym}/4h/{sym}-4h-2023-06.zip',
            f'/data/futures/um/monthly/premiumIndexKlines/{sym}/4h/{sym}-4h-2023-06.zip',
            f'/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-2023-06.zip',
            f'/data/futures/um/monthly/klines/{sym}/4h/{sym}-4h-2026-11.zip',
            f'/data/futures/um/monthly/premiumIndexKlines/{sym}/4h/{sym}-4h-2026-11.zip',
            f'/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-2026-11.zip',
            f'/data/futures/um/daily/klines/{sym}/4h/{sym}-4h-{probe_day}.zip',
            f'/data/futures/um/daily/premiumIndexKlines/{sym}/4h/{sym}-4h-{probe_day}.zip',
        ]
        for u in urls:
            try:
                st, _ = _http_request(VISION_HOST, u, method='HEAD', proxy_hp=proxy_hp, retries=3, timeout=15.0)
                if st != 200:
                    return sym, False
            except Exception:
                return sym, False
        return sym, True

    with ThreadPoolExecutor(max_workers=24) as ex:
        results = list(ex.map(_probe_one, candidates))
    verified = [sym for sym, ok in results if ok]
    if len(verified) < n_target:
        raise RuntimeError(f'Only {len(verified)}/{n_target} unseen candidates passed continuous availability probe: {verified}')
    return verified[:n_target]


def build_unseen16_blind_bundle(
    *,
    proxy_hp: tuple[str, int] | None,
    dl_cache_dir: Path = BLIND_DL_CACHE_DIR,
    raw_u16_ext_dir: Path = RAW_U16_EXT_DIR,
    raw_unseen_dir: Path = RAW_UNSEEN16_DIR,
    out_bundle_path: Path = UNSEEN16_BUNDLE_PATH,
    frozen_u60_path: Path = BUNDLE_CACHE_DIR / 'u60_binance_4h_bundle.npz',
    frozen_u16_path: Path = BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz',
    unseen_metrics_start: str = '2025-07-01',
    max_workers: int = 40,
) -> dict:
    """Download & build 16 completely unseen coins (ZERO overlap with u60 & u16) from 2023-06 through Dec 2026."""
    t0 = time.perf_counter()
    with np.load(frozen_u60_path, allow_pickle=False) as z60:
        u60_set = {str(s) for s in z60['symbols'].tolist()}
    with np.load(frozen_u16_path, allow_pickle=False) as z16:
        u16_set = {str(s) for s in z16['symbols'].tolist()}
    forbidden = u60_set | u16_set

    # Probe & filter disjoint pool dynamically before slicing to 16 (auto-promotes clean backups!)
    candidates = [s for s in UNSEEN16_CANDIDATE_POOL if s not in forbidden]
    unseen_syms = _select_verified_unseen_symbols(candidates, 16, proxy_hp)
    assert len(unseen_syms) == 16, f'Need 16 unseen symbols, got {len(unseen_syms)}'
    assert set(unseen_syms).isdisjoint(forbidden), f'Overlap detected: {set(unseen_syms) & forbidden}'

    cand_days = ['2026-12-11', '2026-12-10', '2026-12-09', '2026-12-08', '2026-12-07']
    end_day = _detect_latest_complete_day(unseen_syms, cand_days, proxy_hp)
    end_exclusive = (pd.Timestamp(end_day) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    months_all = _month_range('2023-06', '2026-11')
    dec_days = _day_range('2026-12-01', end_day)
    metrics_days = _day_range(unseen_metrics_start, end_day)

    print(
        f'[Dataset B: Unseen-16] symbols={unseen_syms} | months=2023-06..2026-11 ({len(months_all)}m) '
        f'+ dec=1..{end_day} | metrics={unseen_metrics_start}..{end_day} ({len(metrics_days)}d)',
        flush=True,
    )

    jobs: list[tuple[str, Path, bool]] = []
    for sym in unseen_syms:
        for ym in months_all:
            jobs.append((f'/data/futures/um/monthly/klines/{sym}/4h/{sym}-4h-{ym}.zip',
                         dl_cache_dir / 'monthly/klines' / sym / f'{sym}-4h-{ym}.zip', False))
            jobs.append((f'/data/futures/um/monthly/premiumIndexKlines/{sym}/4h/{sym}-4h-{ym}.zip',
                         dl_cache_dir / 'monthly/premium' / sym / f'{sym}-4h-{ym}.zip', False))
            jobs.append((f'/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip',
                         dl_cache_dir / 'monthly/funding' / sym / f'{sym}-fundingRate-{ym}.zip', False))
        for d in dec_days:
            jobs.append((f'/data/futures/um/daily/klines/{sym}/4h/{sym}-4h-{d}.zip',
                         dl_cache_dir / 'daily/klines' / sym / f'{sym}-4h-{d}.zip', False))
            jobs.append((f'/data/futures/um/daily/premiumIndexKlines/{sym}/4h/{sym}-4h-{d}.zip',
                         dl_cache_dir / 'daily/premium' / sym / f'{sym}-4h-{d}.zip', False))
        for d in metrics_days:
            jobs.append((f'/data/futures/um/daily/metrics/{sym}/{sym}-metrics-{d}.zip',
                         dl_cache_dir / 'daily/metrics' / sym / f'{sym}-metrics-{d}.zip', True))

    dl_stats = _download_jobs_parallel(jobs, proxy_hp=proxy_hp, max_workers=max_workers, label='unseen16')

    # Fetch 2026-12 funding from FAPI REST
    dec_start_ms = int(pd.Timestamp('2026-12-01').timestamp() * 1000)
    dec_end_ms = int(pd.Timestamp(end_exclusive).timestamp() * 1000)
    fapi_funding: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(_fetch_fapi_funding, sym, dec_start_ms, dec_end_ms, proxy_hp): sym for sym in unseen_syms}
        for fut in as_completed(futs):
            sym = futs[fut]
            fapi_funding[sym] = fut.result()

    # Stage read-only BTCUSDT benchmark CSVs from raw_u16_ext_dir (filtered >= 2023-06-01)
    raw_unseen_dir.mkdir(parents=True, exist_ok=True)
    start_ms = int(pd.Timestamp('2023-06-01').timestamp() * 1000)
    for kind, tcol in (('klines', 'open_time'), ('premium', 'open_time'), ('funding', 'calc_time'), ('metrics4h', 'open_time')):
        src_btc = raw_u16_ext_dir / f'BTCUSDT_{kind}.csv.gz'
        if not src_btc.is_file():
            raise FileNotFoundError(f'Missing BTCUSDT extended benchmark file: {src_btc} (build Dataset A first)')
        df_b = pd.read_csv(src_btc)
        df_b = df_b[df_b[tcol] >= start_ms]
        _write_csv_gz_atomic(df_b, raw_unseen_dir / f'BTCUSDT_{kind}.csv.gz')

    # Assemble CSV.GZ files for all 16 unseen coins
    for sym in unseen_syms:
        k_parts = [_parse_klines_zip(dl_cache_dir / 'monthly/klines' / sym / f'{sym}-4h-{ym}.zip') for ym in months_all]
        k_parts.extend(_parse_klines_zip(dl_cache_dir / 'daily/klines' / sym / f'{sym}-4h-{d}.zip') for d in dec_days)
        k_all = pd.concat(k_parts, ignore_index=True).drop_duplicates('open_time', keep='last').sort_values('open_time')
        _write_csv_gz_atomic(k_all, raw_unseen_dir / f'{sym}_klines.csv.gz')

        p_parts = [_parse_premium_zip(dl_cache_dir / 'monthly/premium' / sym / f'{sym}-4h-{ym}.zip') for ym in months_all]
        p_parts.extend(_parse_premium_zip(dl_cache_dir / 'daily/premium' / sym / f'{sym}-4h-{d}.zip') for d in dec_days)
        p_all = pd.concat(p_parts, ignore_index=True).drop_duplicates('open_time', keep='last').sort_values('open_time')
        _write_csv_gz_atomic(p_all, raw_unseen_dir / f'{sym}_premium.csv.gz')

        f_parts = [_parse_funding_zip(dl_cache_dir / 'monthly/funding' / sym / f'{sym}-fundingRate-{ym}.zip') for ym in months_all]
        if len(fapi_funding[sym]):
            f_parts.append(fapi_funding[sym])
        f_all = pd.concat(f_parts, ignore_index=True).drop_duplicates('calc_time', keep='last').sort_values('calc_time')
        _write_csv_gz_atomic(f_all, raw_unseen_dir / f'{sym}_funding.csv.gz')

        m_parts = []
        for d in metrics_days:
            zp = dl_cache_dir / 'daily/metrics' / sym / f'{sym}-metrics-{d}.zip'
            if zp.is_file():
                df_m = _parse_metrics_zip_to_4h(zp)
                if len(df_m):
                    m_parts.append(df_m)
        if m_parts:
            m_all = pd.concat(m_parts, ignore_index=True).drop_duplicates('open_time', keep='last').sort_values('open_time')
        else:
            m_all = pd.DataFrame(columns=METRICS_COLS)
        _write_csv_gz_atomic(m_all, raw_unseen_dir / f'{sym}_metrics4h.csv.gz')

    bundle, btc_ref_ret1, btc_ref_alive = _build_unseen16_bundle_with_external_btc(
        unseen_syms, raw_unseen_dir, end_exclusive=end_exclusive, start_inclusive='2023-06-01'
    )

    # Sanity & zero-overlap assertions
    assert set(bundle.symbols).isdisjoint(forbidden)
    assert len(bundle.symbols) == 16
    assert bundle.X_odd.shape[1:] == (16, MARKET_ODD_DIM)
    assert bundle.X_even.shape[1:] == (16, MARKET_EVEN_DIM)
    for field in ('X_odd', 'X_even', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk'):
        assert np.isfinite(np.asarray(getattr(bundle, field))).all(), f'Non-finite values in unseen16.{field}!'
    assert np.isfinite(btc_ref_ret1).all()

    # Save atomically with extra `btc_ref_ret1` & `btc_ref_alive` read-only benchmark arrays
    out_bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out_bundle_path.parent, suffix='.npz', delete=False) as tf:
        np.savez(
            tf,
            timestamps_ns=bundle.timestamps.as_unit('ns').asi8,
            symbols=np.array(bundle.symbols),
            btc_idx=np.array([bundle.btc_idx], dtype=np.int64),
            alive=bundle.alive,
            ret1=bundle.ret1,
            funding=bundle.funding,
            vol_ref=bundle.vol_ref,
            v6=bundle.v6,
            btc_beta=bundle.btc_beta,
            cov_shrunk=bundle.cov_shrunk,
            X_odd=bundle.X_odd,
            X_even=bundle.X_even,
            data_sha256=np.array(bundle.data_sha256),
            btc_ref_ret1=btc_ref_ret1,
            btc_ref_alive=btc_ref_alive,
            btc_ref_symbol=np.array('BTCUSDT'),
        )
        tmp = tf.name
    os.replace(tmp, out_bundle_path)
    file_sha = _write_sha256_sidecar(out_bundle_path)

    m_jul23 = bundle.timestamps >= pd.Timestamp('2023-07-01')
    m_fwd = bundle.timestamps >= pd.Timestamp(BLIND_FORWARD_START)
    lsr_nonzero_fwd = float(np.mean(np.abs(bundle.X_odd[m_fwd, :, 32]) > 1e-8))
    oi_nonzero_fwd = float(np.mean(np.abs(bundle.X_even[m_fwd, :, 8]) > 1e-8))

    meta = {
        'dataset': 'unseen16_4h_blind_bundle',
        'symbols': unseen_syms,
        'n_coins': len(unseen_syms),
        'overlap_with_u60': sorted(set(unseen_syms) & u60_set),
        'overlap_with_u16': sorted(set(unseen_syms) & u16_set),
        'btc_benchmark_mode': 'read_only_external_btc_ref_ret1_never_traded_never_ranked',
        'total_bars_4h': int(len(bundle.timestamps)),
        'blind_forward_bars_4h': int(np.sum(m_fwd)),
        'start_utc': str(bundle.timestamps[0]),
        'end_utc': str(bundle.timestamps[-1]),
        'end_exclusive': end_exclusive,
        'latest_complete_utc_day': end_day,
        'metrics_start_utc': unseen_metrics_start,
        'alive_frac_since_2023_07': round(float(np.mean(bundle.alive[m_jul23])), 6),
        'fwd_lsr_avail_frac': round(lsr_nonzero_fwd, 4),
        'fwd_oi_avail_frac': round(oi_nonzero_fwd, 4),
        'x_odd_shape': list(bundle.X_odd.shape),
        'x_even_shape': list(bundle.X_even.shape),
        'bundle_data_sha256': bundle.data_sha256,
        'file_sha256': file_sha,
        'download_stats': dl_stats,
        'elapsed_sec': round(time.perf_counter() - t0, 2),
    }
    atomic_json_write(out_bundle_path.with_suffix('.meta.json'), meta)
    print(
        f'[Dataset B DONE] symbols={len(unseen_syms)} (overlap=0) | bars={len(bundle.timestamps)} '
        f'({meta["start_utc"]}..{meta["end_utc"]}, +{meta["blind_forward_bars_4h"]} fwd) | '
        f'alive={meta["alive_frac_since_2023_07"]:.4f} | fwd_lsr={lsr_nonzero_fwd:.2%} | '
        f'sha256={file_sha[:16]}... | {meta["elapsed_sec"]}s',
        flush=True,
    )
    return meta


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description='Build strictly isolated Blind OOS Forward & Unseen-16 4h bundles')
    parser.add_argument('--proxy', type=str, default=None, help='HTTPS proxy URL (default: env HTTPS_PROXY or http://127.0.0.1:7890)')
    parser.add_argument('--max-workers', type=int, default=36)
    parser.add_argument('--unseen-metrics-start', type=str, default='2025-07-01')
    parser.add_argument('--only', choices=['all', 'u16', 'unseen16'], default='all')
    args = parser.parse_args(argv)

    BLIND_AUDIT_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    proxy_hp = _resolve_proxy(args.proxy)
    print(f'[Blind Bundle Builder] proxy={proxy_hp} | workers={args.max_workers} | only={args.only}', flush=True)

    out: dict = {}
    if args.only in ('all', 'u16'):
        out['u16_forward'] = build_u16_forward_blind_bundle(proxy_hp=proxy_hp, max_workers=args.max_workers)
    if args.only in ('all', 'unseen16'):
        out['unseen16'] = build_unseen16_blind_bundle(
            proxy_hp=proxy_hp,
            unseen_metrics_start=args.unseen_metrics_start,
            max_workers=args.max_workers,
        )
    return out


if __name__ == '__main__':
    main()
