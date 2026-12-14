"""Strictly isolated 1-Hour (1h) Binance Vision Dataset Downloader, Causal Feature Bundle Builder,
Walk-Forward Splitter, and Canonical 1h OOS Evaluator.

Strict isolation: reads existing `data/{SYM}_funding.csv.gz`, `data/{SYM}_metrics4h.csv.gz`, and
`data/{SYM}_klines.csv.gz` strictly read-only; writes only under `checkpoints/rl_crypto_next/hourly_1h/`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from roles.rsi_20261115 import REFITS, ROOT
from roles.rsi_20261115.multi_asset.paper_external_baselines import newey_west_alpha_test
from roles.rsi_20261115.rl_crypto_next import NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import (
    CryptoFoldSplit,
    _causal_last_nonzero,
    _odd_rank_2d,
    _rolling_shrunk_cov,
)

# ---------------------------------------------------------------------------
# Canonical Constants & Feature Schema (36 Sign-ODD + 15 Sign-EVEN)
# ---------------------------------------------------------------------------

BARS_PER_DAY_1H = 24
BARS_PER_YEAR_1H = 8760
PURGE_BARS_1H = 168          # 7 days * 24h strict purge
WARMUP_BARS_1H = 1008        # 42 days * 24h warmup (matches 4h 252 bars)
DEFAULT_VAL_BARS_1H = 4380   # ~6 months (182.5d * 24h)
MAX_GAP_1H = 24              # bounded causal ffill for short exchange outages

DEFAULT_PROXY = 'http://127.0.0.1:7890'
BINANCE_VISION_BASE = 'https://data.binance.vision/data/futures/um/monthly'

DEFAULT_1H_BUNDLE_PATH = NEXT_CKPT_ROOT / 'hourly_1h' / 'u16_binance_1h_bundle.npz'
RAW_CACHE_DIR = NEXT_CKPT_ROOT / 'hourly_1h' / 'raw_cache'

START_UTC_1H = '2021-01-01 00:00:00'
END_UTC_1H_INCLUSIVE = '2026-08-31 23:00:00'
END_UTC_1H_EXCLUSIVE = '2026-09-01 00:00:00'

SYMBOLS_16: tuple[str, ...] = (
    'BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'SOLUSDT',
    'XRPUSDT', 'DOGEUSDT', 'ADAUSDT', 'AVAXUSDT',
    'LINKUSDT', 'DOTUSDT', 'LTCUSDT', 'BCHUSDT',
    'TRXUSDT', 'ETCUSDT', 'XLMUSDT', 'ATOMUSDT',
)

ODD_NAMES_1H: tuple[str, ...] = (
    # Price / Idio / OrderFlow (18)
    'p_ret1h', 'p_mom3h', 'p_mom6h', 'p_mom12h', 'p_mom24h', 'p_mom72h', 'p_mom168h', 'p_mom504h',
    'p_idio24h', 'p_idio168h', 'p_rk_m168h', 'p_rk_id168h',
    'p_taker1h', 'p_taker6h', 'p_taker24h', 'p_rk_taker6h',
    'p_vwap_dev6h', 'p_cs_rev3h',
    # Funding Carry (5)
    'c_fund_last', 'c_fund_24h', 'c_fund_168h', 'c_fund_rk168h', 'c_fund_pre_settle',
    # Basis / Premium (7)
    'c_basis_prem1h', 'c_basis_prem6h', 'c_basis_prem24h', 'c_basis_prem168h',
    'c_basis_rk_prem6h', 'c_basis_vel6h', 'c_basis_z168h',
    # Crowd (6, strictly +4h lagged completed 4h metrics)
    'k_ls_top_pos', 'k_ls_top_acc', 'k_ls_glob', 'k_rk_ls_top', 'k_rk_ls_glob', 'k_oi_d24h_signed',
)

EVEN_NAMES_1H: tuple[str, ...] = (
    'e_vol6h', 'e_vol24h', 'e_vol168h',
    'e_vol_ratio_6_168', 'e_vol_ratio_24_168',
    'e_abs_prem1h', 'e_abs_prem24h', 'e_abs_fund24h',
    'e_oi_d24h', 'e_oi_z168h', 'e_log_qvol24h_z',
    'e_hours_to_funding_norm', 'e_near_funding_1h',
    'e_mkt_disp24h', 'e_mkt_prem168_z',
)

assert len(ODD_NAMES_1H) == 36
assert len(EVEN_NAMES_1H) == 15


@dataclass
class HourlyMarketBundle:
    """Strictly causal 1h Binance Perpetual Futures market bundle."""

    timestamps: pd.DatetimeIndex
    symbols: list[str]
    X_odd: np.ndarray        # [T, N, 36] float32
    X_even: np.ndarray       # [T, N, 15] float32
    odd_names: list[str]
    even_names: list[str]
    ret1: np.ndarray         # [T, N] float32
    funding: np.ndarray      # [T, N] float32
    v6: np.ndarray           # [T, N] float32 (6h std)
    vol_ref: np.ndarray      # [T, N] float32 (168h std clipped >= 0.002)
    cov_shrunk: np.ndarray   # [T, N, N] float32 (strictly causal 168h shrunk cov)
    alive: np.ndarray        # [T, N] bool
    btc_idx: int
    data_sha256: str


# ---------------------------------------------------------------------------
# Concurrent Binance Vision Downloader & Local Raw Cache
# ---------------------------------------------------------------------------

def month_grid(start_ym: str = '2021-01', end_ym: str = '2026-08') -> list[tuple[int, int]]:
    """Return inclusive list of (year, month) tuples from start_ym to end_ym (68 months default)."""
    y0, m0 = map(int, start_ym.split('-'))
    y1, m1 = map(int, end_ym.split('-'))
    out: list[tuple[int, int]] = []
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        out.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def _is_valid_zip(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 64:
        return False
    try:
        with zipfile.ZipFile(path, 'r') as zf:
            names = zf.namelist()
            return len(names) > 0
    except zipfile.BadZipFile:
        return False


def _download_one_zip(
    kind: str,
    symbol: str,
    year: int,
    month: int,
    raw_cache_dir: Path,
    proxy: str | None,
    retries: int = 5,
    timeout: float = 25.0,
) -> tuple[str, str, bool, str]:
    """Download one monthly Binance Vision 1h zip with atomic cache write and retries."""
    ym = f'{year:04d}-{month:02d}'
    fname = f'{symbol}-1h-{ym}.zip'
    dest = raw_cache_dir / kind / symbol / fname
    if _is_valid_zip(dest):
        return (kind, fname, False, 'cached')

    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f'{BINANCE_VISION_BASE}/{kind}/{symbol}/1h/{fname}'
    handlers: list = []
    if proxy:
        handlers.append(urllib.request.ProxyHandler({'https': proxy, 'http': proxy}))
    opener = urllib.request.build_opener(*handlers)

    last_err = ''
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'rl-crypto-1h-builder/1.0'})
            with opener.open(req, timeout=timeout) as resp:
                data = resp.read()
            # Validate zip integrity in memory before touching disk
            with zipfile.ZipFile(io.BytesIO(data), 'r') as zf:
                if not zf.namelist():
                    raise ValueError('Empty zip archive')
            with NamedTemporaryFile(dir=dest.parent, prefix=f'.{fname}.', suffix='.tmp', delete=False) as tf:
                tf.write(data)
                tmp = tf.name
            os.replace(tmp, dest)
            return (kind, fname, True, 'downloaded')
        except urllib.error.HTTPError as e:
            last_err = f'HTTP {e.code}'
            if e.code == 404:
                return (kind, fname, False, 'missing_404')
            time.sleep(min(0.4 * (2 ** attempt), 6.0))
        except Exception as e:  # noqa: BLE001
            last_err = f'{type(e).__name__}: {e}'
            time.sleep(min(0.4 * (2 ** attempt), 6.0))
    return (kind, fname, False, f'error:{last_err}')


def download_all_binance_1h_zips(
    symbols: list[str] | tuple[str, ...] = SYMBOLS_16,
    *,
    raw_cache_dir: Path = RAW_CACHE_DIR,
    start_ym: str = '2021-01',
    end_ym: str = '2026-08',
    max_workers: int = 24,
    proxy: str | None = None,
) -> dict:
    """Concurrently download all 1h klines and premiumIndexKlines monthly zips into raw_cache_dir."""
    use_proxy = proxy if proxy is not None else (os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') or DEFAULT_PROXY)
    months = month_grid(start_ym, end_ym)
    jobs: list[tuple[str, str, int, int]] = []
    for kind in ('klines', 'premiumIndexKlines'):
        for sym in symbols:
            for y, m in months:
                jobs.append((kind, sym, y, m))

    t0 = time.perf_counter()
    stats = {'total_jobs': len(jobs), 'downloaded': 0, 'cached': 0, 'missing_404': 0, 'errors': []}
    with ThreadPoolExecutor(max_workers=int(max_workers)) as ex:
        futs = [
            ex.submit(_download_one_zip, kind, sym, y, m, Path(raw_cache_dir), use_proxy)
            for kind, sym, y, m in jobs
        ]
        for fut in as_completed(futs):
            kind, fname, did_dl, status = fut.result()
            if status == 'downloaded':
                stats['downloaded'] += 1
            elif status == 'cached':
                stats['cached'] += 1
            elif status == 'missing_404':
                stats['missing_404'] += 1
            else:
                stats['errors'].append(f'{kind}/{fname}:{status}')
    stats['elapsed_sec'] = round(time.perf_counter() - t0, 2)
    if stats['errors']:
        raise RuntimeError(f'Failed downloading {len(stats["errors"])} zips: {stats["errors"][:5]}')
    return stats


def _read_binance_1h_zip_table(zip_path: Path, usecols: list[int]) -> np.ndarray:
    """Read numeric columns from a Binance Vision monthly zip, handling optional header row cleanly."""
    with zipfile.ZipFile(zip_path, 'r') as zf:
        inner = zf.namelist()[0]
        raw = zf.read(inner)
    first_nl = raw.find(b'\n')
    first_line = raw[:first_nl] if first_nl >= 0 else raw
    first_tok = first_line.split(b',', 1)[0].strip()
    has_header = not first_tok.isdigit()
    df = pd.read_csv(
        io.BytesIO(raw),
        header=0 if has_header else None,
        usecols=usecols,
        dtype=np.float64,
    )
    return df.to_numpy(dtype=np.float64, copy=False)


def _load_symbol_1h_series(
    symbol: str,
    kind: str,
    months: list[tuple[int, int]],
    raw_cache_dir: Path,
    usecols: list[int],
    col_names: list[str],
    timestamps: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Load and concatenate all monthly zips for a symbol/kind onto canonical 1h timestamps."""
    chunks: list[np.ndarray] = []
    sym_dir = Path(raw_cache_dir) / kind / symbol
    for y, m in months:
        zp = sym_dir / f'{symbol}-1h-{y:04d}-{m:02d}.zip'
        if zp.is_file():
            arr = _read_binance_1h_zip_table(zp, usecols)
            if arr.size > 0:
                chunks.append(arr)
    if not chunks:
        return pd.DataFrame(np.nan, index=timestamps, columns=col_names[1:], dtype=np.float64)
    mat = np.vstack(chunks)
    ts = pd.to_datetime(mat[:, 0].astype(np.int64), unit='ms')
    df = pd.DataFrame(mat[:, 1:], index=ts, columns=col_names[1:], dtype=np.float64)
    df = df[~df.index.duplicated(keep='last')].sort_index()
    return df.reindex(timestamps)


def _load_symbol_1h_funding(
    symbol: str,
    data_dir: Path,
    timestamps: pd.DatetimeIndex,
) -> np.ndarray:
    """Place each funding settlement ONLY on its exact rounded UTC 1h open_time bar (zero double-counting)."""
    path = Path(data_dir) / f'{symbol}_funding.csv.gz'
    if not path.is_file():
        return np.zeros(len(timestamps), dtype=np.float64)
    df = pd.read_csv(path, usecols=['calc_time', 'last_funding_rate'])
    if df.empty:
        return np.zeros(len(timestamps), dtype=np.float64)
    ts_raw = pd.to_datetime(pd.to_numeric(df['calc_time'], errors='raise'), unit='ms')
    ts_hr = ts_raw.dt.round('1h')
    rates = pd.to_numeric(df['last_funding_rate'], errors='raise').to_numpy(dtype=np.float64)
    grouped = pd.Series(rates, index=ts_hr).groupby(level=0).sum()
    aligned = grouped.reindex(timestamps, fill_value=0.0).to_numpy(dtype=np.float64)
    return np.nan_to_num(aligned, nan=0.0)


def _load_symbol_metrics4h_causal_1h(
    symbol: str,
    data_dir: Path,
    timestamps: pd.DatetimeIndex,
    *,
    ffill_limit: int = 24,
) -> pd.DataFrame:
    """Load 4h OI & LS metrics with STRICT +4h completion lag before forward-filling to 1h bars.

    A 4h metrics row labeled `open_time = t0` aggregates `[t0, t0 + 4h)`, so it is ONLY
    observable starting at `t >= t0 + 4h`. Shifting index by `+4h` guarantees zero lookahead.
    """
    cols = ['oi_value', 'top_ls_account', 'top_ls_position', 'global_ls']
    path = Path(data_dir) / f'{symbol}_metrics4h.csv.gz'
    if not path.is_file():
        return pd.DataFrame(np.nan, index=timestamps, columns=cols, dtype=np.float64)
    df = pd.read_csv(path, usecols=['open_time'] + cols)
    if df.empty:
        return pd.DataFrame(np.nan, index=timestamps, columns=cols, dtype=np.float64)
    # STRICT CAUSAL COMPLETION LAG: observable ONLY at t0 + 4h!
    ts_obs = pd.to_datetime(pd.to_numeric(df['open_time'], errors='raise'), unit='ms') + pd.Timedelta(hours=4)
    m_df = df[cols].apply(pd.to_numeric, errors='coerce')
    m_df.index = ts_obs
    m_df = m_df[~m_df.index.duplicated(keep='last')].sort_index()
    # Reindex to union so values arriving just before timestamps[0] (e.g. 2020-12-31 20:00 -> 2021-01-01 00:00)
    # propagate cleanly without ever pulling from the future.
    union_idx = timestamps.union(m_df.index).sort_values()
    filled = m_df.reindex(union_idx).ffill(limit=int(ffill_limit))
    return filled.reindex(timestamps)


# ---------------------------------------------------------------------------
# 1h-vs-4h Reconciliation Verifier
# ---------------------------------------------------------------------------

def reconcile_1h_vs_4h(
    timestamps: pd.DatetimeIndex,
    symbols: list[str],
    close_1h: np.ndarray,
    funding_1h: np.ndarray,
    *,
    funding_1h_raw: np.ndarray | None = None,
    data_dir: Path | None = None,
) -> dict:
    """Verify 1h close prices at 03/07/11/15/19/23 UTC vs local 4h klines and 4h funding sums."""
    d_dir = Path(data_dir) if data_dir is not None else (ROOT / 'data')
    close_df_1h = pd.DataFrame(close_1h, index=timestamps, columns=symbols)
    fund_df_1h = pd.DataFrame(funding_1h, index=timestamps, columns=symbols)
    fund_raw_df_1h = (
        pd.DataFrame(funding_1h_raw, index=timestamps, columns=symbols)
        if funding_1h_raw is not None
        else fund_df_1h
    )
    oos_start = pd.Timestamp('2024-01-01')

    max_rel_err_all = 0.0
    oos_max_rel_err_all = 0.0
    mean_rel_errs: list[float] = []
    total_matched_close = 0
    total_mismatched_gt_1bp = 0
    per_sym_close: dict[str, dict] = {}
    per_sym_fund: dict[str, dict] = {}

    for j, sym in enumerate(symbols):
        # 1. Close reconciliation: 4h bar open_time=t0 closes at t0+4h == close of 1h bar open_time=t0+3h
        k4_path = d_dir / f'{sym}_klines.csv.gz'
        k4 = pd.read_csv(k4_path, usecols=['open_time', 'close'])
        t4 = pd.to_datetime(k4['open_time'], unit='ms')
        mask_4 = (t4 >= timestamps[0]) & (t4 <= timestamps[-1])
        s4 = pd.Series(k4.loc[mask_4, 'close'].to_numpy(np.float64), index=t4[mask_4])
        s4 = s4[~s4.index.duplicated(keep='last')].sort_index()
        t1_close_idx = s4.index + pd.Timedelta(hours=3)
        c1_aligned = close_df_1h[sym].reindex(t1_close_idx).to_numpy(np.float64)
        c4_vals = s4.to_numpy(np.float64)
        valid = np.isfinite(c1_aligned) & np.isfinite(c4_vals) & (c4_vals > 0.0)
        rel_err = np.abs(c1_aligned[valid] - c4_vals[valid]) / c4_vals[valid]
        m_err = float(np.max(rel_err)) if rel_err.size else 0.0
        avg_err = float(np.mean(rel_err)) if rel_err.size else 0.0
        n_gt = int(np.sum(rel_err > 1e-4))
        oos_valid = valid & np.asarray(s4.index >= oos_start, dtype=bool)
        oos_rel = np.abs(c1_aligned[oos_valid] - c4_vals[oos_valid]) / c4_vals[oos_valid]
        oos_m_err = float(np.max(oos_rel)) if oos_rel.size else 0.0
        max_rel_err_all = max(max_rel_err_all, m_err)
        oos_max_rel_err_all = max(oos_max_rel_err_all, oos_m_err)
        mean_rel_errs.append(avg_err)
        total_matched_close += int(np.sum(valid))
        total_mismatched_gt_1bp += n_gt
        per_sym_close[sym] = {
            'matched_4h_bars': int(np.sum(valid)),
            'max_rel_err': m_err,
            'oos_max_rel_err': oos_m_err,
            'mean_rel_err': avg_err,
            'gt_1bp_count': n_gt,
        }

        # 2. Funding reconciliation: sum of 1h funding in each 4h bucket [t0..t0+3h] vs raw 4h bucket sum
        f_path = d_dir / f'{sym}_funding.csv.gz'
        df_f = pd.read_csv(f_path, usecols=['calc_time', 'last_funding_rate'])
        t_f = pd.to_datetime(df_f['calc_time'], unit='ms')
        t_f_hr = t_f.dt.round('1h')
        in_rng = (t_f_hr >= timestamps[0]) & (t_f_hr <= timestamps[-1])
        raw_sum = float(df_f.loc[in_rng, 'last_funding_rate'].sum())
        raw_4h_bkt = pd.Series(
            df_f.loc[in_rng, 'last_funding_rate'].to_numpy(np.float64),
            index=t_f_hr[in_rng].dt.floor('4h'),
        ).groupby(level=0).sum()
        bkt_1h_raw_to_4h = fund_raw_df_1h[sym].resample('4h').sum()
        bkt_1h_alive_to_4h = fund_df_1h[sym].resample('4h').sum()
        common_idx = bkt_1h_raw_to_4h.index.union(raw_4h_bkt.index)
        raw_bkt_diff = float(np.max(np.abs(
            bkt_1h_raw_to_4h.reindex(common_idx, fill_value=0.0).to_numpy(np.float64)
            - raw_4h_bkt.reindex(common_idx, fill_value=0.0).to_numpy(np.float64)
        )))
        alive_bkt_diff = float(np.max(np.abs(
            bkt_1h_alive_to_4h.reindex(common_idx, fill_value=0.0).to_numpy(np.float64)
            - raw_4h_bkt.reindex(common_idx, fill_value=0.0).to_numpy(np.float64)
        )))
        oos_idx = common_idx[common_idx >= oos_start]
        oos_bkt_diff = float(np.max(np.abs(
            bkt_1h_alive_to_4h.reindex(oos_idx, fill_value=0.0).to_numpy(np.float64)
            - raw_4h_bkt.reindex(oos_idx, fill_value=0.0).to_numpy(np.float64)
        ))) if len(oos_idx) > 0 else 0.0
        per_sym_fund[sym] = {
            'raw_sum': raw_sum,
            '1h_raw_sum': float(fund_raw_df_1h[sym].sum()),
            '1h_alive_sum': float(fund_df_1h[sym].sum()),
            'raw_total_abs_diff': abs(raw_sum - float(fund_raw_df_1h[sym].sum())),
            'raw_max_4h_bucket_diff': raw_bkt_diff,
            'alive_max_4h_bucket_diff': alive_bkt_diff,
            'oos_max_4h_bucket_diff': oos_bkt_diff,
            'nonzero_1h_bars': int(np.sum(np.abs(funding_1h[:, j]) > 1e-12)),
        }

    return {
        'total_matched_4h_close_bars': total_matched_close,
        'max_close_rel_err': max_rel_err_all,
        'oos_max_close_rel_err': oos_max_rel_err_all,
        'mean_close_rel_err': float(np.mean(mean_rel_errs)) if mean_rel_errs else 0.0,
        'close_gt_1bp_count': total_mismatched_gt_1bp,
        'raw_max_funding_4h_bucket_diff': max(v['raw_max_4h_bucket_diff'] for v in per_sym_fund.values()),
        'alive_max_funding_4h_bucket_diff': max(v['alive_max_4h_bucket_diff'] for v in per_sym_fund.values()),
        'oos_max_funding_4h_bucket_diff': max(v['oos_max_4h_bucket_diff'] for v in per_sym_fund.values()),
        'max_funding_total_diff': max(v['raw_total_abs_diff'] for v in per_sym_fund.values()),
        'per_symbol_close': per_sym_close,
        'per_symbol_funding': per_sym_fund,
    }


# ---------------------------------------------------------------------------
# Causal 1h Bundle Construction, Persistence & SHA-256 Verification
# ---------------------------------------------------------------------------

def _hourly_bundle_sha256(
    timestamps: pd.DatetimeIndex,
    symbols: list[str],
    odd_names: list[str],
    even_names: list[str],
    ret1: np.ndarray,
    funding: np.ndarray,
    v6: np.ndarray,
    vol_ref: np.ndarray,
    cov_shrunk: np.ndarray,
    alive: np.ndarray,
    X_odd: np.ndarray,
    X_even: np.ndarray,
) -> str:
    h = hashlib.sha256()
    h.update('|'.join(symbols).encode('utf-8'))
    h.update('|'.join(odd_names).encode('utf-8'))
    h.update('|'.join(even_names).encode('utf-8'))
    h.update(timestamps.as_unit('ns').asi8.tobytes())
    h.update(np.ascontiguousarray(alive, dtype=np.bool_).tobytes())
    for arr in (ret1, funding, v6, vol_ref, cov_shrunk, X_odd, X_even):
        h.update(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
    return h.hexdigest()


def _build_features_from_raw_panels(
    timestamps: pd.DatetimeIndex,
    symbols: list[str],
    close_raw: np.ndarray,
    qvol_raw: np.ndarray,
    tb_qvol_raw: np.ndarray,
    prem_raw: np.ndarray,
    funding_raw: np.ndarray,
    oi_val_raw: np.ndarray,
    ls_top_acc_raw: np.ndarray,
    ls_top_pos_raw: np.ndarray,
    ls_glob_raw: np.ndarray,
) -> HourlyMarketBundle:
    """Pure, strictly causal feature construction from aligned [T, N] raw 1h panels.

    Isolated as a pure function so unit tests can directly test prefix causality and
    exact sign-flip equivariance on arbitrary raw market slices!
    """
    T, N = close_raw.shape
    btc_idx = symbols.index('BTCUSDT')

    # Bounded causal forward-fill on close prices (zero lookahead from future last-observation!)
    close_raw_df = pd.DataFrame(
        np.where(np.isfinite(close_raw) & (close_raw > 0.0), close_raw, np.nan),
        index=timestamps,
        columns=symbols,
        dtype=np.float64,
    )
    close_filled_df = close_raw_df.ffill(limit=MAX_GAP_1H)
    close_arr = close_filled_df.to_numpy(np.float64)
    alive = np.isfinite(close_arr) & (close_arr > 0.0)

    # 1h log returns (strictly causal: lc[t] - lc[t-1])
    lc = pd.DataFrame(
        np.where(alive, np.log(np.maximum(close_arr, 1e-12)), np.nan),
        index=timestamps,
        columns=symbols,
        dtype=np.float64,
    )
    r1_df = lc.diff().clip(-0.25, 0.25)
    ret1_raw = r1_df.fillna(0.0).to_numpy(np.float64)
    ret1 = np.where(alive, ret1_raw, 0.0).astype(np.float32)
    r1_clean = pd.DataFrame(np.where(alive, ret1_raw, np.nan), index=timestamps, columns=symbols, dtype=np.float64)

    # Funding (strictly zero where dead)
    funding_clean = np.where(alive, np.nan_to_num(funding_raw, nan=0.0), 0.0)
    funding_arr = funding_clean.astype(np.float32)

    # Realized volatilities (strictly causal, clipped >= 0.002)
    v6_df = r1_clean.rolling(6, min_periods=3).std().clip(0.002, 0.50).fillna(0.006)
    v24_df = r1_clean.rolling(24, min_periods=8).std().clip(0.002, 0.50).fillna(0.008)
    v168_df = r1_clean.rolling(168, min_periods=24).std().clip(0.002, 0.50).fillna(0.008)
    v_ref_df = v168_df.clip(lower=0.002)

    v6_arr = np.where(alive, v6_df.to_numpy(np.float64), 0.006).astype(np.float32)
    vol_ref_arr = np.where(alive, v_ref_df.to_numpy(np.float64), 0.008).astype(np.float32)

    def _tn(x) -> np.ndarray:
        arr = x.to_numpy(np.float64) if hasattr(x, 'to_numpy') else np.asarray(x, dtype=np.float64)
        return np.where(alive, np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0).astype(np.float32)

    # Calendar / funding countdown features (strictly sign-even!)
    # Standard 8h settlements at 00:00, 08:00, 16:00 UTC -> decision bar immediately preceding is hour % 8 == 7
    hrs = timestamps.hour.to_numpy(np.int64)
    hrs_to_fund = (7 - (hrs % 8)).astype(np.float64)
    e_hours_to_funding_norm = np.where(
        alive, np.repeat((hrs_to_fund / 7.0)[:, None], N, axis=1), 0.0
    ).astype(np.float32)
    near_1h_1d = (hrs_to_fund == 0.0).astype(np.float64)
    e_near_funding_1h = np.where(
        alive, np.repeat(near_1h_1d[:, None], N, axis=1), 0.0
    ).astype(np.float32)

    # BTC beta & idiosyncratic return (504h = 21d causal window, strictly sign-even beta => strictly sign-odd idio)
    r_btc = r1_clean.iloc[:, btc_idx]
    btc_var = r_btc.rolling(504, min_periods=48).var().clip(lower=1e-7)
    btc_cov = r1_clean.rolling(504, min_periods=48).cov(r_btc)
    btc_beta_df = btc_cov.div(btc_var, axis=0).clip(-2.0, 4.0).fillna(1.0)
    btc_beta_df.iloc[:, btc_idx] = 1.0
    idio_df = r1_clean.sub(btc_beta_df.mul(r_btc.fillna(0.0), axis=0))
    iv504 = idio_df.rolling(504, min_periods=48).std().clip(0.002, 0.50).fillna(0.008)

    # ---- SIGN-ODD CHANNELS (36) ----
    # 1. Price / Idio / OrderFlow (18)
    p_ret1h = _tn(np.tanh((r1_clean / v_ref_df) / 2.0))
    moms = {
        h: _tn(np.tanh(((lc - lc.shift(h)) / (v_ref_df * math.sqrt(float(h)))) / 2.0))
        for h in (3, 6, 12, 24, 72, 168, 504)
    }
    p_idio24h = _tn(np.tanh((idio_df.rolling(24, min_periods=8).sum() / (iv504 * math.sqrt(24.0))) / 2.0))
    p_idio168h = _tn(np.tanh((idio_df.rolling(168, min_periods=24).sum() / (iv504 * math.sqrt(168.0))) / 2.0))
    p_rk_m168h = _odd_rank_2d(moms[168], alive)
    p_rk_id168h = _odd_rank_2d(p_idio168h, alive)

    # Order flow taker imbalance: signed buy-sell dollar imbalance in [-1, 1], strictly odd under buy<->sell flip
    qv_clean = np.where(alive & np.isfinite(qvol_raw) & (qvol_raw > 0.0), qvol_raw, 0.0)
    tb_clean = np.where(alive & np.isfinite(tb_qvol_raw) & (tb_qvol_raw >= 0.0), np.minimum(tb_qvol_raw, qv_clean), 0.0)
    qv_df = pd.DataFrame(qv_clean, index=timestamps, columns=symbols, dtype=np.float64)
    tb_df = pd.DataFrame(tb_clean, index=timestamps, columns=symbols, dtype=np.float64)

    def _taker_imb(win: int, scale: float) -> np.ndarray:
        q_s = qv_df.rolling(win, min_periods=1).sum() if win > 1 else qv_df
        t_s = tb_df.rolling(win, min_periods=1).sum() if win > 1 else tb_df
        q_arr = q_s.to_numpy(np.float64)
        t_arr = t_s.to_numpy(np.float64)
        valid_q = alive & (q_arr > 1e-6)
        imb = np.where(valid_q, np.clip(2.0 * (t_arr / np.maximum(q_arr, 1e-6)) - 1.0, -1.0, 1.0), 0.0)
        return np.where(valid_q, np.tanh(imb * float(scale)), 0.0).astype(np.float32)

    p_taker1h = _taker_imb(1, 2.0)
    p_taker6h = _taker_imb(6, 2.5)
    p_taker24h = _taker_imb(24, 3.0)
    p_rk_taker6h = _odd_rank_2d(p_taker6h, alive)

    # Geometric 6h VWAP log-deviation: sum_k(qvol_k * (lc_t - lc_k)) / sum_k(qvol_k)
    # Economically matches log(close/vwap6) to O(sigma^2) AND is 0.00e+00 exact sign-ODD under lc -> -lc!
    lc_zero = np.where(alive, lc.to_numpy(np.float64), 0.0)
    q_w = np.where(alive & (qv_clean > 0.0), qv_clean, np.where(alive, 1.0, 0.0))
    qw_df = pd.DataFrame(q_w, index=timestamps, columns=symbols, dtype=np.float64)
    q_lc_df = pd.DataFrame(q_w * lc_zero, index=timestamps, columns=symbols, dtype=np.float64)
    gvwap6 = q_lc_df.rolling(6, min_periods=1).sum() / qw_df.rolling(6, min_periods=1).sum().clip(lower=1e-12)
    p_vwap_dev6h = _tn(np.tanh(((lc - gvwap6) / (v_ref_df * math.sqrt(6.0))) / 1.5))

    # Cross-sectional 3h reversal (strictly sign-odd, cross-sectionally zero-mean)
    m3 = moms[3].astype(np.float64)
    al_f = alive.astype(np.float64)
    n_al = np.maximum(al_f.sum(axis=1, keepdims=True), 1.0)
    m3_cs_mean = (m3 * al_f).sum(axis=1, keepdims=True) / n_al
    p_cs_rev3h = np.where(alive, np.tanh(-(m3 - m3_cs_mean) * 1.5), 0.0).astype(np.float32)

    # 2. Funding Carry (5)
    f_df = pd.DataFrame(funding_clean, index=timestamps, columns=symbols, dtype=np.float64)
    f_last = _causal_last_nonzero(funding_clean)
    f_sum24 = f_df.rolling(24, min_periods=1).sum()
    f_sum168 = f_df.rolling(168, min_periods=1).sum()
    c_fund_last = _tn(np.tanh(f_last / 0.0005))
    c_fund_24h = _tn(np.tanh(f_sum24 / 0.0015))
    c_fund_168h = _tn(np.tanh(f_sum168 / 0.0060))
    c_fund_rk168h = _odd_rank_2d(c_fund_168h, alive)
    c_fund_pre_settle = (c_fund_last * e_near_funding_1h).astype(np.float32)

    # 3. Basis / Premium (7)
    prem_df = pd.DataFrame(
        np.where(alive & np.isfinite(prem_raw), prem_raw, np.nan),
        index=timestamps,
        columns=symbols,
        dtype=np.float64,
    ).ffill(limit=MAX_GAP_1H)
    prem_e6_raw = prem_df.ewm(span=6, adjust=False, min_periods=1).mean()
    prem_e24_raw = prem_df.ewm(span=24, adjust=False, min_periods=1).mean()
    prem_e168_raw = prem_df.ewm(span=168, adjust=False, min_periods=1).mean()

    c_basis_prem1h = _tn(np.tanh(prem_df / 0.002))
    c_basis_prem6h = _tn(np.tanh(prem_e6_raw / 0.002))
    c_basis_prem24h = _tn(np.tanh(prem_e24_raw / 0.002))
    c_basis_prem168h = _tn(np.tanh(prem_e168_raw / 0.002))
    c_basis_rk_prem6h = _odd_rank_2d(c_basis_prem6h, alive)
    c_basis_vel6h = _tn(np.tanh((prem_df - prem_df.shift(6)) / 0.0015))
    prem_mu168 = prem_df.rolling(168, min_periods=24).mean()
    prem_sd168 = prem_df.rolling(168, min_periods=24).std().clip(lower=0.0003)
    c_basis_z168h = _tn(np.tanh(((prem_df - prem_mu168) / prem_sd168) / 2.0))

    # 4. Crowd (6, strictly +4h lagged completed 4h metrics)
    def _log_lsr_arr(raw: np.ndarray, scale: float = 1.0) -> np.ndarray:
        arr = np.asarray(raw, dtype=np.float64)
        valid_pos = alive & np.isfinite(arr) & (arr > 0.0)
        safe = np.where(valid_pos, np.clip(arr, 0.2, 5.0), 1.0)
        val = np.tanh(np.log(safe) * float(scale))
        return np.where(valid_pos, val, 0.0).astype(np.float32)

    k_ls_top_pos = _log_lsr_arr(ls_top_pos_raw, 1.0)
    k_ls_top_acc = _log_lsr_arr(ls_top_acc_raw, 1.0)
    k_ls_glob = _log_lsr_arr(ls_glob_raw, 1.0)
    k_rk_ls_top = _odd_rank_2d(k_ls_top_pos, alive)
    k_rk_ls_glob = _odd_rank_2d(k_ls_glob, alive)

    # OI even channels (computed here so k_oi_d24h_signed reuses exact e_oi_d24h)
    oi_log_df = pd.DataFrame(
        np.where(alive & np.isfinite(oi_val_raw) & (oi_val_raw > 0.0), np.log1p(np.maximum(oi_val_raw, 0.0)), np.nan),
        index=timestamps,
        columns=symbols,
        dtype=np.float64,
    )
    e_oi_d24h = _tn(np.tanh((oi_log_df - oi_log_df.shift(24)) / 0.15))
    oi_mu168 = oi_log_df.rolling(168, min_periods=24).mean()
    oi_sd168 = oi_log_df.rolling(168, min_periods=24).std().clip(lower=0.02)
    e_oi_z168h = _tn(np.tanh(((oi_log_df - oi_mu168) / oi_sd168) / 2.0))

    # Even * Odd = strictly Sign-ODD
    k_oi_d24h_signed = (e_oi_d24h * moms[24]).astype(np.float32)

    X_odd = np.stack([
        p_ret1h, moms[3], moms[6], moms[12], moms[24], moms[72], moms[168], moms[504],
        p_idio24h, p_idio168h, p_rk_m168h, p_rk_id168h,
        p_taker1h, p_taker6h, p_taker24h, p_rk_taker6h,
        p_vwap_dev6h, p_cs_rev3h,
        c_fund_last, c_fund_24h, c_fund_168h, c_fund_rk168h, c_fund_pre_settle,
        c_basis_prem1h, c_basis_prem6h, c_basis_prem24h, c_basis_prem168h,
        c_basis_rk_prem6h, c_basis_vel6h, c_basis_z168h,
        k_ls_top_pos, k_ls_top_acc, k_ls_glob, k_rk_ls_top, k_rk_ls_glob, k_oi_d24h_signed,
    ], axis=-1).astype(np.float32)
    assert X_odd.shape == (T, N, len(ODD_NAMES_1H))

    # ---- SIGN-EVEN CHANNELS (15) ----
    ann_sqrt = math.sqrt(float(BARS_PER_YEAR_1H))
    e_vol6h = _tn(np.tanh(np.log(v6_df * ann_sqrt / 0.80)))
    e_vol24h = _tn(np.tanh(np.log(v24_df * ann_sqrt / 0.80)))
    e_vol168h = _tn(np.tanh(np.log(v168_df * ann_sqrt / 0.80)))
    e_vol_ratio_6_168 = _tn(np.tanh(np.log(v6_df / v168_df)))
    e_vol_ratio_24_168 = _tn(np.tanh(np.log(v24_df / v168_df)))

    e_abs_prem1h = _tn(np.tanh(np.abs(c_basis_prem1h)))
    e_abs_prem24h = _tn(np.tanh(np.abs(c_basis_prem24h)))
    e_abs_fund24h = _tn(np.tanh(np.abs(c_fund_24h)))

    qv24_log = np.log1p(qv_df.rolling(24, min_periods=1).sum().clip(lower=0.0))
    qv24_log = qv24_log.where(alive, np.nan)
    qv24_mu = qv24_log.rolling(168, min_periods=24).mean()
    qv24_sd = qv24_log.rolling(168, min_periods=24).std().clip(lower=0.10)
    e_log_qvol24h_z = _tn(np.tanh(((qv24_log - qv24_mu) / qv24_sd) / 2.0))

    # Cross-sectional 24h momentum dispersion (strictly sign-even!)
    m24_vals = np.where(alive, moms[24].astype(np.float64), np.nan)
    m24_sd = np.nanstd(m24_vals, axis=1, keepdims=True)
    m24_sd = np.where(np.isfinite(m24_sd), m24_sd, 0.0)
    e_mkt_disp24h = np.where(alive, np.repeat(np.tanh((m24_sd - 0.30) * 2.0), N, axis=1), 0.0).astype(np.float32)

    # Market-wide 168h |premium| causal 1-year z-score (strictly sign-even, mirrors W4_05 prem42_z!)
    prem168_abs_mkt = (np.tanh(np.abs(c_basis_prem168h.astype(np.float64))) * al_f).sum(axis=1) / np.maximum(al_f.sum(axis=1), 1.0)
    p_s = pd.Series(prem168_abs_mkt, index=timestamps, dtype=np.float64)
    p_mu = p_s.rolling(BARS_PER_YEAR_1H, min_periods=168).mean()
    p_sd = p_s.rolling(BARS_PER_YEAR_1H, min_periods=168).std().clip(lower=1e-4)
    p_z = np.tanh(((p_s - p_mu) / p_sd).fillna(0.0).to_numpy(np.float64) / 2.0)
    e_mkt_prem168_z = np.where(alive, np.repeat(p_z[:, None], N, axis=1), 0.0).astype(np.float32)

    X_even = np.stack([
        e_vol6h, e_vol24h, e_vol168h,
        e_vol_ratio_6_168, e_vol_ratio_24_168,
        e_abs_prem1h, e_abs_prem24h, e_abs_fund24h,
        e_oi_d24h, e_oi_z168h, e_log_qvol24h_z,
        e_hours_to_funding_norm, e_near_funding_1h,
        e_mkt_disp24h, e_mkt_prem168_z,
    ], axis=-1).astype(np.float32)
    assert X_even.shape == (T, N, len(EVEN_NAMES_1H))

    # Strict finite guard
    X_odd = np.nan_to_num(X_odd, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_even = np.nan_to_num(X_even, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # Strictly causal 168h shrunk covariance (matches 4h 42-bar = 7d covariance scale!)
    cov_shrunk = _rolling_shrunk_cov(
        np.where(alive, ret1_raw, np.nan),
        window=168,
        shrink=0.35,
        var_floor=0.002 ** 2,
    )

    odd_list = list(ODD_NAMES_1H)
    even_list = list(EVEN_NAMES_1H)
    sha = _hourly_bundle_sha256(
        timestamps, symbols, odd_list, even_list,
        ret1, funding_arr, v6_arr, vol_ref_arr, cov_shrunk, alive, X_odd, X_even,
    )
    return HourlyMarketBundle(
        timestamps=timestamps,
        symbols=list(symbols),
        X_odd=X_odd,
        X_even=X_even,
        odd_names=odd_list,
        even_names=even_list,
        ret1=ret1,
        funding=funding_arr,
        v6=v6_arr,
        vol_ref=vol_ref_arr,
        cov_shrunk=cov_shrunk,
        alive=alive,
        btc_idx=btc_idx,
        data_sha256=sha,
    )


def save_hourly_bundle(bundle: HourlyMarketBundle, path: Path = DEFAULT_1H_BUNDLE_PATH) -> None:
    """Atomically save HourlyMarketBundle to `.npz` + companion `.sha256`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', suffix='.npz', delete=False) as tf:
        np.savez(
            tf,
            timestamps_ns=bundle.timestamps.as_unit('ns').asi8,
            symbols=np.array(bundle.symbols),
            odd_names=np.array(bundle.odd_names),
            even_names=np.array(bundle.even_names),
            btc_idx=np.array([bundle.btc_idx], dtype=np.int64),
            alive=bundle.alive,
            ret1=bundle.ret1,
            funding=bundle.funding,
            v6=bundle.v6,
            vol_ref=bundle.vol_ref,
            cov_shrunk=bundle.cov_shrunk,
            X_odd=bundle.X_odd,
            X_even=bundle.X_even,
            data_sha256=np.array(bundle.data_sha256),
        )
        tmp = tf.name
    os.replace(tmp, path)
    file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix('.npz.sha256').write_text(f'{file_sha}  {path.name}\n', encoding='utf-8')


def build_hourly_bundle(
    *,
    symbols: list[str] | tuple[str, ...] = SYMBOLS_16,
    data_dir: Path | None = None,
    raw_cache_dir: Path = RAW_CACHE_DIR,
    cache_path: Path | None = DEFAULT_1H_BUNDLE_PATH,
    download: bool = True,
    max_workers: int = 24,
    proxy: str | None = None,
    return_diagnostics: bool = False,
) -> HourlyMarketBundle | tuple[HourlyMarketBundle, dict]:
    """Download (if needed), reconcile against 4h local files, and build `HourlyMarketBundle`."""
    syms = list(symbols)
    if 'BTCUSDT' not in syms:
        raise ValueError('BTCUSDT must be included in symbols')
    d_dir = Path(data_dir) if data_dir is not None else (ROOT / 'data')
    raw_dir = Path(raw_cache_dir)

    dl_stats = None
    if download:
        dl_stats = download_all_binance_1h_zips(
            syms, raw_cache_dir=raw_dir, start_ym='2021-01', end_ym='2026-08',
            max_workers=max_workers, proxy=proxy,
        )

    months = month_grid('2021-01', '2026-08')
    timestamps = pd.date_range(START_UTC_1H, END_UTC_1H_INCLUSIVE, freq='1h')
    T, N = len(timestamps), len(syms)

    close_raw = np.full((T, N), np.nan, dtype=np.float64)
    qvol_raw = np.full((T, N), np.nan, dtype=np.float64)
    tb_qvol_raw = np.full((T, N), np.nan, dtype=np.float64)
    prem_raw = np.full((T, N), np.nan, dtype=np.float64)
    funding_raw = np.zeros((T, N), dtype=np.float64)
    oi_val_raw = np.full((T, N), np.nan, dtype=np.float64)
    ls_top_acc_raw = np.full((T, N), np.nan, dtype=np.float64)
    ls_top_pos_raw = np.full((T, N), np.nan, dtype=np.float64)
    ls_glob_raw = np.full((T, N), np.nan, dtype=np.float64)

    for j, sym in enumerate(syms):
        k_df = _load_symbol_1h_series(
            sym, 'klines', months, raw_dir,
            usecols=[0, 4, 7, 10],
            col_names=['open_time', 'close', 'quote_volume', 'taker_buy_quote_volume'],
            timestamps=timestamps,
        )
        close_raw[:, j] = k_df['close'].to_numpy(np.float64)
        qvol_raw[:, j] = k_df['quote_volume'].to_numpy(np.float64)
        tb_qvol_raw[:, j] = k_df['taker_buy_quote_volume'].to_numpy(np.float64)

        p_df = _load_symbol_1h_series(
            sym, 'premiumIndexKlines', months, raw_dir,
            usecols=[0, 4],
            col_names=['open_time', 'premium_close'],
            timestamps=timestamps,
        )
        prem_raw[:, j] = p_df['premium_close'].to_numpy(np.float64)
        funding_raw[:, j] = _load_symbol_1h_funding(sym, d_dir, timestamps)

        m_df = _load_symbol_metrics4h_causal_1h(sym, d_dir, timestamps, ffill_limit=24)
        oi_val_raw[:, j] = m_df['oi_value'].to_numpy(np.float64)
        ls_top_acc_raw[:, j] = m_df['top_ls_account'].to_numpy(np.float64)
        ls_top_pos_raw[:, j] = m_df['top_ls_position'].to_numpy(np.float64)
        ls_glob_raw[:, j] = m_df['global_ls'].to_numpy(np.float64)

    bundle = _build_features_from_raw_panels(
        timestamps, syms,
        close_raw, qvol_raw, tb_qvol_raw, prem_raw, funding_raw,
        oi_val_raw, ls_top_acc_raw, ls_top_pos_raw, ls_glob_raw,
    )

    recon = reconcile_1h_vs_4h(
        timestamps, syms, close_raw, bundle.funding.astype(np.float64),
        funding_1h_raw=funding_raw, data_dir=d_dir,
    )
    if cache_path is not None:
        save_hourly_bundle(bundle, Path(cache_path))
        diag_path = Path(cache_path).with_name('u16_binance_1h_reconciliation.json')
        diag_payload = {
            'data_sha256': bundle.data_sha256,
            'shape_T': int(T),
            'shape_N': int(N),
            'F_odd': int(bundle.X_odd.shape[2]),
            'F_even': int(bundle.X_even.shape[2]),
            'start_utc': str(timestamps[0]),
            'end_utc': str(timestamps[-1]),
            'alive_fraction': round(float(np.mean(bundle.alive)), 6),
            'download_stats': dl_stats,
            'reconciliation': recon,
        }
        diag_path.write_text(json.dumps(diag_payload, indent=2) + '\n', encoding='utf-8')

    if return_diagnostics:
        return bundle, {'download_stats': dl_stats, 'reconciliation': recon}
    return bundle


def load_hourly_bundle(
    cache_path: Path | str = DEFAULT_1H_BUNDLE_PATH,
    rebuild: bool = False,
) -> HourlyMarketBundle:
    """Load verified cached `HourlyMarketBundle` (or build atomically if missing / rebuild=True)."""
    path = Path(cache_path)
    if not rebuild and path.is_file():
        with np.load(path, allow_pickle=False) as z:
            ts = pd.DatetimeIndex(pd.to_datetime(z['timestamps_ns']))
            syms = [str(s) for s in z['symbols'].tolist()]
            odd_names = [str(s) for s in z['odd_names'].tolist()]
            even_names = [str(s) for s in z['even_names'].tolist()]
            ret1 = np.asarray(z['ret1'], dtype=np.float32)
            funding = np.asarray(z['funding'], dtype=np.float32)
            v6 = np.asarray(z['v6'], dtype=np.float32)
            vol_ref = np.asarray(z['vol_ref'], dtype=np.float32)
            cov_shrunk = np.asarray(z['cov_shrunk'], dtype=np.float32)
            alive = np.asarray(z['alive'], dtype=bool)
            X_odd = np.asarray(z['X_odd'], dtype=np.float32)
            X_even = np.asarray(z['X_even'], dtype=np.float32)
            stored_sha = str(z['data_sha256'])
            calc_sha = _hourly_bundle_sha256(
                ts, syms, odd_names, even_names,
                ret1, funding, v6, vol_ref, cov_shrunk, alive, X_odd, X_even,
            )
            if calc_sha != stored_sha:
                raise ValueError(f'Hourly bundle SHA-256 mismatch: stored={stored_sha} calc={calc_sha}')
            return HourlyMarketBundle(
                timestamps=ts,
                symbols=syms,
                X_odd=X_odd,
                X_even=X_even,
                odd_names=odd_names,
                even_names=even_names,
                ret1=ret1,
                funding=funding,
                v6=v6,
                vol_ref=vol_ref,
                cov_shrunk=cov_shrunk,
                alive=alive,
                btc_idx=int(z['btc_idx'][0]),
                data_sha256=stored_sha,
            )
    return build_hourly_bundle(cache_path=path, download=True)


# ---------------------------------------------------------------------------
# Strictly Purged 1h Walk-Forward Splits (reuses core_env.CryptoFoldSplit)
# ---------------------------------------------------------------------------

def compute_hourly_fold_splits(
    timestamps: pd.DatetimeIndex,
    refits: tuple[str, ...] = REFITS,
    *,
    purge_bars: int = PURGE_BARS_1H,
    val_bars: int = DEFAULT_VAL_BARS_1H,
    warmup_bars: int = WARMUP_BARS_1H,
    end_exclusive: str = '2026-09-01',
) -> list[CryptoFoldSplit]:
    """Build 6 strictly double-purged 1h walk-forward splits (train | 168h purge | 4380h val | 168h purge | test)."""
    splits: list[CryptoFoldSplit] = []
    for fi, r_str in enumerate(refits):
        cut_ts = pd.Timestamp(r_str)
        stop_str = refits[fi + 1] if fi + 1 < len(refits) else end_exclusive
        stop_ts = pd.Timestamp(stop_str)
        test_start = int(timestamps.searchsorted(cut_ts, side='left'))
        test_end = int(timestamps.searchsorted(stop_ts, side='left'))
        val_end = max(warmup_bars + 2 * purge_bars + 256, test_start - purge_bars)
        val_start = max(warmup_bars + purge_bars + 128, val_end - val_bars)
        train_end = max(warmup_bars + 128, val_start - purge_bars)
        splits.append(CryptoFoldSplit(
            refit=r_str,
            train_start=warmup_bars,
            train_end=train_end,
            val_start=val_start,
            val_end=val_end,
            test_start=test_start,
            test_end=test_end,
            purge_bars=purge_bars,
        ))
    return splits


# ---------------------------------------------------------------------------
# Canonical 1h OOS Evaluator (Apples-to-Apples with 4h Core Accounting)
# ---------------------------------------------------------------------------

def _calc_metrics_for_cost_1h(
    we: np.ndarray,
    r_oos: np.ndarray,
    f_oos: np.ndarray,
    sig_oos: np.ndarray,
    btc_oos: np.ndarray,
    ts_oos: pd.DatetimeIndex,
    cost_mult: float,
    fee_rate: float = 0.0004,
    impact_coef_1h: float = 0.05,
) -> dict:
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw_abs = np.abs(we - wp)
    price_bar = np.sum(we * r_oos, axis=1)
    fund_bar = -np.sum(we * f_oos, axis=1)
    fee_bar = float(cost_mult) * float(fee_rate) * np.sum(dw_abs, axis=1)
    imp_bar = float(cost_mult) * float(impact_coef_1h) * np.sum(sig_oos * (dw_abs ** 1.5), axis=1)
    nr = price_bar + fund_bar - fee_bar - imp_bar

    sd1h = float(np.std(nr, ddof=1)) if len(nr) > 2 else 0.0
    sr1h = float(np.mean(nr) / sd1h * math.sqrt(float(BARS_PER_YEAR_1H))) if sd1h > 1e-12 else 0.0

    # Daily compounded series for Newey-West Ex-BTC Alpha SR
    df_d = pd.DataFrame({'p': nr, 'b': btc_oos}, index=ts_oos)
    d_ret = df_d.resample('1D').apply(lambda x: float(np.prod(1.0 + x) - 1.0)).dropna()
    rp_d = d_ret['p'].to_numpy(np.float64)
    rb_d = d_ret['b'].to_numpy(np.float64)
    sd1d = float(np.std(rp_d, ddof=1)) if len(rp_d) > 2 else 0.0
    sr1d = float(np.mean(rp_d) / sd1d * math.sqrt(365.0)) if sd1d > 1e-12 else 0.0
    nw = (
        newey_west_alpha_test(rp_d, rb_d)
        if len(rp_d) >= 10
        else {'alpha_ann': 0.0, 't_alpha_nw': 0.0, 'p_alpha_nw': 1.0, 'beta': 0.0}
    )
    beta = float(nw.get('beta', 0.0))
    resid_d = rp_d - beta * rb_d
    r_sd = float(np.std(resid_d, ddof=1)) if len(resid_d) > 2 else 0.0
    alpha_sr_d = float(np.mean(resid_d) / r_sd * math.sqrt(365.0)) if r_sd > 1e-12 else 0.0

    eq = np.cumprod(np.maximum(1.0 + nr, 1e-6))
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    mdd_pct = float(np.min(dd) * 100.0)
    tot_ret_pct = float((eq[-1] - 1.0) * 100.0)
    years = float(len(nr)) / float(BARS_PER_YEAR_1H)
    ann_ret_pct = float(((eq[-1] ** (1.0 / max(years, 1e-4))) - 1.0) * 100.0)
    ann_vol_pct = float(sd1h * math.sqrt(float(BARS_PER_YEAR_1H)) * 100.0)
    calmar = float(ann_ret_pct / max(-mdd_pct, 1e-4))
    ann_to = float(np.sum(dw_abs) / max(years, 1e-4))

    return {
        'sharpe_1h': round(sr1h, 4),
        'sharpe_1d': round(sr1d, 4),
        'ex_btc_alpha_sharpe_1d': round(alpha_sr_d, 4),
        'newey_west_ex_btc': {
            k: round(float(v), 5) if isinstance(v, (int, float, np.floating)) else v
            for k, v in nw.items()
        },
        'beta_btc': round(beta, 4),
        'ann_ret_pct': round(ann_ret_pct, 2),
        'tot_ret_pct': round(tot_ret_pct, 2),
        'ann_vol_pct': round(ann_vol_pct, 2),
        'mdd_pct': round(mdd_pct, 2),
        'calmar': round(calmar, 3),
        'ann_turnover_x': round(ann_to, 2),
        'price_pnl_pct': round(float(np.sum(price_bar) * 100.0), 2),
        'funding_pnl_pct': round(float(np.sum(fund_bar) * 100.0), 2),
        'fee_cost_pct': round(float(np.sum(fee_bar) * 100.0), 2),
        'impact_cost_pct': round(float(np.sum(imp_bar) * 100.0), 2),
        'bars_1h': int(len(nr)),
    }


def eval_crypto_1h_weight_matrix(
    bundle: HourlyMarketBundle,
    weights_1h: np.ndarray,
    *,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
    fee_rate: float = 0.0004,
    impact_coef_1h: float = 0.05,
    extra_caps: dict | None = None,
) -> dict:
    """Strict canonical 0x/1x/2x/3x 1h OOS accounting (0.05 * vol_ref_1h == 0.025 * 2*vol_ref_1h)."""
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_idx = np.maximum(oix - 1, 0)
    we = np.asarray(weights_1h[prev_idx], dtype=np.float64)
    if oix[0] == 0:
        we[0] = 0.0

    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_idx], dtype=np.float64)
    btc_oos = r_oos[:, bundle.btc_idx]
    ts_oos = ts[oix]

    c0 = _calc_metrics_for_cost_1h(we, r_oos, f_oos, sig_oos, btc_oos, ts_oos, 0.0, fee_rate, impact_coef_1h)
    c1 = _calc_metrics_for_cost_1h(we, r_oos, f_oos, sig_oos, btc_oos, ts_oos, 1.0, fee_rate, impact_coef_1h)
    c2 = _calc_metrics_for_cost_1h(we, r_oos, f_oos, sig_oos, btc_oos, ts_oos, 2.0, fee_rate, impact_coef_1h)

    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw_abs = np.abs(we - wp)
    gross_bar = np.sum(we * r_oos - we * f_oos, axis=1)
    cost_1x_bar = (
        float(fee_rate) * np.sum(dw_abs, axis=1)
        + float(impact_coef_1h) * np.sum(sig_oos * (dw_abs ** 1.5), axis=1)
    )

    def _sr1h(arr: np.ndarray) -> float:
        sd = float(np.std(arr, ddof=1)) if len(arr) > 2 else 0.0
        return float(np.mean(arr) / sd * math.sqrt(float(BARS_PER_YEAR_1H))) if sd > 1e-12 else 0.0

    sr_0x = _sr1h(gross_bar)
    sr_3x = _sr1h(gross_bar - 3.0 * cost_1x_bar)
    slope = float(sr_0x - c1['sharpe_1h'])
    be_x = float(sr_0x / max(slope, 1e-8)) if sr_0x > 0 else 0.0

    coin_net = np.sum(
        we * r_oos - we * f_oos - (float(fee_rate) * dw_abs + float(impact_coef_1h) * sig_oos * (dw_abs ** 1.5)),
        axis=0,
    )
    coin_gross_exposure = np.sum(np.abs(we), axis=0)
    tot_gross = max(float(np.sum(coin_gross_exposure)), 1e-12)
    coin_attr = {
        s: {
            'net_pnl_pct': round(float(coin_net[j] * 100.0), 2),
            'gross_share_pct': round(float(coin_gross_exposure[j] / tot_gross * 100.0), 2),
        }
        for j, s in enumerate(bundle.symbols)
    }

    def _ex_indices(drop_idx: list[int], mult: float) -> float:
        keep = np.ones(we.shape[1], dtype=bool)
        keep[drop_idx] = False
        we_k = we[:, keep]
        wp_k = wp[:, keep]
        dw_k = np.abs(we_k - wp_k)
        gr_k = np.sum(we_k * r_oos[:, keep] - we_k * f_oos[:, keep], axis=1)
        c_k = float(fee_rate) * np.sum(dw_k, axis=1) + float(impact_coef_1h) * np.sum(sig_oos[:, keep] * (dw_k ** 1.5), axis=1)
        return round(_sr1h(gr_k - float(mult) * c_k), 4)

    ranked_coins = sorted(range(len(bundle.symbols)), key=lambda j: coin_net[j], reverse=True)
    trx_idx = bundle.symbols.index('TRXUSDT') if 'TRXUSDT' in bundle.symbols else ranked_coins[0]
    xrp_idx = bundle.symbols.index('XRPUSDT') if 'XRPUSDT' in bundle.symbols else ranked_coins[-1]

    nr_1x_bar = gross_bar - cost_1x_bar
    nr_2x_bar = gross_bar - 2.0 * cost_1x_bar
    per_fold_sr: dict[str, float] = {}
    for fi, r_str in enumerate(REFITS):
        s_ts = pd.Timestamp(r_str)
        e_ts = pd.Timestamp(REFITS[fi + 1]) if fi + 1 < len(REFITS) else pd.Timestamp(end)
        m = (ts_oos >= s_ts) & (ts_oos < e_ts)
        per_fold_sr[r_str] = round(_sr1h(nr_1x_bar[m]), 4) if np.any(m) else 0.0

    bear_m = (ts_oos >= pd.Timestamp('2025-09-01')) & (ts_oos < pd.Timestamp(end))
    bear_sr = round(_sr1h(nr_1x_bar[bear_m]), 4) if np.any(bear_m) else 0.0

    subperiods_spec = [
        ('24H1', '2024-01-01', '2024-07-01'),
        ('24H2', '2024-07-01', '2025-01-01'),
        ('25H1', '2025-01-01', '2025-07-01'),
        ('25H2', '2025-07-01', '2026-01-01'),
        ('26H1', '2026-01-01', '2026-07-01'),
        ('26JulAug', '2026-07-01', '2026-09-01'),
    ]
    subperiods_6: dict[str, dict] = {}
    for sp_name, s0, s1 in subperiods_spec:
        m = (ts_oos >= pd.Timestamp(s0)) & (ts_oos < pd.Timestamp(s1))
        if np.any(m):
            eq_s = np.cumprod(np.maximum(1.0 + nr_1x_bar[m], 1e-6))
            pk_s = np.maximum.accumulate(eq_s)
            f_sub = np.sum(-np.sum(we[m] * f_oos[m], axis=1)) * 100.0
            subperiods_6[sp_name] = {
                'sharpe_1h_1x': round(_sr1h(nr_1x_bar[m]), 4),
                'sharpe_1h_2x': round(_sr1h(nr_2x_bar[m]), 4),
                'ret_pct_1x': round(float((eq_s[-1] - 1.0) * 100.0), 2),
                'funding_pnl_pct': round(float(f_sub), 2),
                'mdd_pct_1x': round(float(np.min(eq_s / pk_s - 1.0) * 100.0), 2),
                'bars_1h': int(np.sum(m)),
            }

    dead_max = float(np.max(np.abs(we[~bundle.alive[prev_idx]]))) if np.any(~bundle.alive[prev_idx]) else 0.0
    pre_oos_mask = ts < pd.Timestamp(start)
    pre_oos_max = float(np.max(np.abs(weights_1h[pre_oos_mask]))) if np.any(pre_oos_mask) else 0.0

    fold_end_grosses = []
    for i, r in enumerate(REFITS):
        s_t = pd.Timestamp(r)
        e_t = pd.Timestamp(REFITS[i + 1]) if i + 1 < len(REFITS) else pd.Timestamp(end)
        ix_f = np.flatnonzero((ts_oos >= s_t) & (ts_oos < e_t))
        if len(ix_f) > 0:
            fold_end_grosses.append(float(np.sum(np.abs(we[ix_f[-1]]))))

    audit = {
        'dead_coin_max_abs_w': round(dead_max, 8),
        'pre_oos_max_abs_w': round(pre_oos_max, 8),
        'max_coin_abs': round(float(np.max(np.abs(we))), 4),
        'max_gross': round(float(np.max(np.sum(np.abs(we), axis=1))), 4),
        'max_abs_net': round(float(np.max(np.abs(np.sum(we, axis=1)))), 4),
        'mean_gross': round(float(np.mean(np.sum(np.abs(we), axis=1))), 4),
        'pct_long_bars': round(float(np.mean(np.sum(we, axis=1) > 0) * 100.0), 2),
        'min_fold_end_gross': round(min(fold_end_grosses), 4) if fold_end_grosses else 0.0,
    }
    if extra_caps:
        audit.update(extra_caps)

    return {
        'cost0': c0,
        'cost1': c1,
        'cost2': c2,
        'mdd_pct': c1['mdd_pct'],
        'calmar': c1['calmar'],
        'ann_ret_pct': c1['ann_ret_pct'],
        'ann_turnover_x': c1['ann_turnover_x'],
        'ex_btc_alpha_sharpe_1d': c1['ex_btc_alpha_sharpe_1d'],
        'newey_west_ex_btc': c1['newey_west_ex_btc'],
        'bear_sr_1x': bear_sr,
        'subwindows': {'bear_2025_09_to_2026_09': {'sharpe_1h_1x': bear_sr}},
        'risk_and_bias_audit': audit,
        'coin_attr': coin_attr,
        'stress_and_breadth': {
            'sharpe_1h_0x': round(sr_0x, 4),
            'sharpe_1h_3x': round(sr_3x, 4),
            'break_even_x': round(be_x, 3),
            'ex_trx_1x_sr': _ex_indices([trx_idx], 1.0),
            'ex_trx_2x_sr': _ex_indices([trx_idx], 2.0),
            'top1_coin': bundle.symbols[ranked_coins[0]],
            'top1_net_pnl_pct': coin_attr[bundle.symbols[ranked_coins[0]]]['net_pnl_pct'],
            'top1_gross_share_pct': coin_attr[bundle.symbols[ranked_coins[0]]]['gross_share_pct'],
            'ex_top1_1x_sr': _ex_indices(ranked_coins[:1], 1.0),
            'ex_top1_2x_sr': _ex_indices(ranked_coins[:1], 2.0),
            'ex_top2_1x_sr': _ex_indices(ranked_coins[:2], 1.0),
            'ex_top2_2x_sr': _ex_indices(ranked_coins[:2], 2.0),
            'ex_top3_1x_sr': _ex_indices(ranked_coins[:3], 1.0),
            'ex_top3_2x_sr': _ex_indices(ranked_coins[:3], 2.0),
            'xrp_net_pnl_pct': coin_attr[bundle.symbols[xrp_idx]]['net_pnl_pct'],
            'xrp_gross_share_pct': coin_attr[bundle.symbols[xrp_idx]]['gross_share_pct'],
            'trx_net_pnl_pct': coin_attr[bundle.symbols[trx_idx]]['net_pnl_pct'],
            'trx_gross_share_pct': coin_attr[bundle.symbols[trx_idx]]['gross_share_pct'],
            'pos_coins': int(sum(1 for v in coin_attr.values() if v['net_pnl_pct'] > 0.0)),
            'total_coins': int(len(bundle.symbols)),
            'pos_folds': int(sum(1 for v in per_fold_sr.values() if v > 0.0)),
            'total_folds': int(len(REFITS)),
            'per_fold_1x_sr': per_fold_sr,
        },
        'subperiods_6': subperiods_6,
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description='Build and reconcile strictly causal 1h Binance Perpetuals bundle')
    parser.add_argument('--rebuild', action='store_true', help='Force rebuild bundle even if cache exists')
    parser.add_argument('--workers', type=int, default=24, help='Concurrent download threads')
    parser.add_argument('--proxy', type=str, default=None, help='HTTPS proxy URL (default HTTPS_PROXY or 127.0.0.1:7890)')
    parser.add_argument('--cache-path', type=Path, default=DEFAULT_1H_BUNDLE_PATH)
    args = parser.parse_args(argv)

    bundle, diag = build_hourly_bundle(
        cache_path=args.cache_path,
        download=True,
        max_workers=args.workers,
        proxy=args.proxy,
        return_diagnostics=True,
    )
    recon = diag['reconciliation']
    dl = diag['download_stats']
    print(f'=== Built HourlyMarketBundle: {args.cache_path} ===')
    print(f'  Shape: T={len(bundle.timestamps)} N={len(bundle.symbols)} X_odd={bundle.X_odd.shape} X_even={bundle.X_even.shape}')
    print(f'  Range: {bundle.timestamps[0]} .. {bundle.timestamps[-1]} | alive={bundle.alive.mean():.6f} | sha256={bundle.data_sha256[:16]}...')
    print(f'  Download: {dl}')
    print(
        f'  Reconciliation: matched_4h_bars={recon["total_matched_4h_close_bars"]} '
        f'max_close_rel_err={recon["max_close_rel_err"]:.3e} '
        f'oos_max_close_rel_err={recon["oos_max_close_rel_err"]:.3e} '
        f'mean_close_rel_err={recon["mean_close_rel_err"]:.3e} '
        f'gt_1bp={recon["close_gt_1bp_count"]} '
        f'raw_fund_bkt_diff={recon["raw_max_funding_4h_bucket_diff"]:.3e} '
        f'oos_fund_bkt_diff={recon["oos_max_funding_4h_bucket_diff"]:.3e}'
    )
    return diag


if __name__ == '__main__':
    main()
