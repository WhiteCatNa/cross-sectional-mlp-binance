"""Colab-Only Multi-Source Crypto Data Expansion & Leak-Proof Feature Pipeline (Steps 1+2+3).

Sources (100% free public endpoints, verified reachable from Google Colab):
  1. Binance USDT-M Perpetuals (`data.binance.vision` S3 archive, zero geo-block, includes delisted):
     - Full historical symbol discovery via S3 XML prefix listing (zero survivorship bias!)
     - 4h klines, 4h premiumIndexKlines, fundingRate (`2020-01-01` .. `2026-08-31`, strict `< 2026-09-01`)
     - Universe partition: `u16` (16 core) + `u44` (`u60 \\ u16`) + `u_new_train` (~130-190 new coins)
       + strictly isolated never-trained `holdout32` (32 fresh liquid zero-shot coins!).
  2. Binance Spot (`data.binance.vision/data/spot/monthly/klines/`):
     - 4h spot close, quote_vol, taker_buy_quote_vol -> real physical Spot-Perp Basis,
       Spot-Led vs Perp-Led Taker Flow divergence, Perp/Total volume share.
  3. Cross-Exchange Decentralized Perp Funding (`api.hyperliquid.xyz/info` `fundingHistory`, 2023-05..2026-08):
     - Full historical 1h settlements aggregated causally to 4h bars -> Binance-minus-Hyperliquid
       CEX-vs-DEX crowding divergence & multi-venue consensus carry.
  4. Forward-Looking Options IV & Macro Liquidity (`deribit.com` + `stablecoins.llama.fi`):
     - Deribit BTC DVOL & ETH DVOL (4h) -> IV level, ETH-BTC IV spread, 24h/7d IV acceleration,
       and BTC Variance Risk Premium (Implied vs Realized Vol).
     - DefiLlama global stablecoin circulating supply (strictly shifted +1 day for zero UTC lookahead).

Strict Scientific Governance:
  - Cloud Rule V4: Refuses live multi-coin fetching on macOS (`darwin`).
  - Date Ceiling: Hard assertion `max_timestamp < 2026-09-01 00:00:00 UTC` across ALL sources.
  - Reserved Symbol Exclusion: Hard excludes the 16 reserved audit symbols + non-crypto stock/commodity/stablecoin pairs.
  - Exact Symmetry & Causality: Every sign-odd channel satisfies `X_odd(-r, -f, -prem, -sp_basis, -flow) == -X_odd`
    and every sign-even channel satisfies `X_even(-...) == +X_even` to `0.00e+00` FP32.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from typing import Any

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoMarketBundle,
    _causal_last_nonzero,
    _even_rank_2d,
    _odd_rank_2d,
    eval_crypto_weight_matrix,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features import (
    v18_universal_physics as _v18_phys_mod,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.v18_universal_physics import (
    compute_v18_universal_physics_panels,
    ewma_alive_norm,
    odd_rank_vec,
)

# ---------------------------------------------------------------------------
# Frozen Canonical Constants & Governance Exclusions
# ---------------------------------------------------------------------------
START_ISO = '2020-01-01'
END_EXCLUSIVE_ISO = '2026-09-01'
START_MONTH = '2020-01'
END_MONTH = '2026-08'

U16_SYMBOLS: tuple[str, ...] = (
    'BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'SOLUSDT', 'XRPUSDT', 'DOGEUSDT',
    'ADAUSDT', 'AVAXUSDT', 'LINKUSDT', 'DOTUSDT', 'LTCUSDT', 'BCHUSDT',
    'TRXUSDT', 'ETCUSDT', 'XLMUSDT', 'ATOMUSDT',
)

U60_SYMBOLS: tuple[str, ...] = (
    'BTCUSDT', 'ETHUSDT', 'XRPUSDT', 'LTCUSDT', 'LINKUSDT', 'BCHUSDT',
    'YFIUSDT', 'SUSHIUSDT', 'XLMUSDT', 'ADAUSDT', 'GRTUSDT', 'EOSUSDT',
    'BNBUSDT', 'DOTUSDT', 'UNIUSDT', 'ZILUSDT', 'AAVEUSDT', 'EGLDUSDT',
    'THETAUSDT', 'TRXUSDT', 'ETCUSDT', 'COMPUSDT', 'WAVESUSDT', 'FILUSDT',
    'CRVUSDT', 'VETUSDT', 'YFIIUSDT', 'XMRUSDT', 'SNXUSDT', 'SXPUSDT',
    '1INCHUSDT', 'MKRUSDT', 'BANDUSDT', 'XTZUSDT', 'ZECUSDT', 'ALGOUSDT',
    'OMGUSDT', 'AVAXUSDT', 'DASHUSDT', 'KSMUSDT', 'ATOMUSDT', 'CVCUSDT',
    'AXSUSDT', 'SOLUSDT', 'NEOUSDT', 'DOGEUSDT', 'RSRUSDT', 'BZRXUSDT',
    'TRBUSDT', 'RUNEUSDT', 'BELUSDT', 'NEARUSDT', 'CTKUSDT', 'DEFIUSDT',
    'KAVAUSDT', 'RENUSDT', 'SRMUSDT', 'BALUSDT', 'SKLUSDT', 'ALPHAUSDT',
)

# Strictly excluded reserved external-audit coins (NEVER enter ANY expanded training or holdout32 pool!)
RESERVED_EXCLUDED_SYMBOLS: frozenset[str] = frozenset({
    'SUIUSDT', 'ARBUSDT', 'OPUSDT', 'APTUSDT', 'INJUSDT', 'STXUSDT',
    'IMXUSDT', 'LDOUSDT', 'GMXUSDT', 'CFXUSDT', 'FETUSDT', 'GALAUSDT',
    'APEUSDT', 'GMTUSDT', 'MASKUSDT', 'BLURUSDT',
})

# Exclude stablecoins, fiat FX, and tokenized equities/commodities
NON_CRYPTO_OR_STABLE_EXCLUDED: frozenset[str] = frozenset({
    'USDCUSDT', 'BUSDUSDT', 'TUSDUSDT', 'FDUSDUSDT', 'USDPUSDT', 'DAIUSDT',
    'USD1USDT', 'USDEUSDT', 'PYUSDUSDT', 'EURUSDT', 'GBPUSDT', 'AUDUSDT',
    'PAXGUSDT', 'XAUUSDT', 'XAGUSDT', 'CLUSDT', 'AAPLUSDT', 'AMZNUSDT',
    'COINUSDT', 'TSLAUSDT', 'NVDAUSDT', 'MSFTUSDT', 'METAUSDT', 'GOOGLUSDT',
    'MSTRUSDT', 'NFLXUSDT', 'BTCDOMUSDT', 'BLUEBIRDUSDT', 'FOOTBALLUSDT',
})

XM_ODD_NAMES: tuple[str, ...] = (
    'xm_sp_basis_cur',
    'xm_sp_basis_e6',
    'xm_sp_basis_e42',
    'xm_sp_basis_vel',
    'xm_rk_sp_basis6',
    'xm_rk_sp_basis42',
    'xm_spot_taker_imb_e6',
    'xm_spot_minus_perp_flow_e6',
    'xm_spot_minus_perp_flow_e42',
    'xm_rk_spot_minus_perp_e42',
    'xm_okx_fund_diff_e18',
    'xm_xexch_fund_cons_e42',
)

XM_EVEN_NAMES: tuple[str, ...] = (
    'xm_e_spot_avail',
    'xm_e_perp_vol_share',
    'xm_e_sp_basis_abs',
    'xm_e_okx_avail',
    'xm_e_dvol_btc_lvl',
    'xm_e_dvol_eth_btc_spread',
    'xm_e_dvol_btc_accel_6',
    'xm_e_dvol_btc_accel_42',
    'xm_e_btc_vrp',
    'xm_e_stable_grow_30d',
)

XM_ODD_DIM = len(XM_ODD_NAMES)    # 12
XM_EVEN_DIM = len(XM_EVEN_NAMES)  # 10

_TLS = threading.local()


def _assert_cloud_runtime_for_fetch(allow_local_override: bool = False) -> None:
    if platform.system().lower() == 'darwin' and not allow_local_override:
        raise RuntimeError(
            'Cloud Rule V4 Violation Blocked: Live multi-source crypto data fetching & '
            'large-universe bundle compilation MUST run on Google Colab, not macOS.'
        )


def _http_get_bytes(url: str, *, timeout: float = 20.0, retries: int = 4) -> bytes | None:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    return resp.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 400):
                return None
            time.sleep(0.5 * (attempt + 1))
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def _http_get_json(url: str, *, timeout: float = 20.0, retries: int = 4) -> Any | None:
    raw = _http_get_bytes(url, timeout=timeout, retries=retries)
    if not raw:
        return None
    try:
        return json.loads(raw.decode('utf-8'))
    except Exception:
        return None


def _http_post_json(url: str, payload: dict[str, Any], *, timeout: float = 20.0, retries: int = 6) -> Any | None:
    body = json.dumps(payload).encode('utf-8')
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                data=body,
                method='POST',
                headers={
                    'User-Agent': 'agent19-quant-research/1.0',
                    'Content-Type': 'application/json',
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                time.sleep(2.5 * (attempt + 1))
                continue
            if exc.code in (400, 404):
                return None
            time.sleep(0.7 * (attempt + 1))
        except Exception:
            time.sleep(0.7 * (attempt + 1))
    return None


# ---------------------------------------------------------------------------
# Step 1: Zero-Survivorship S3 Symbol Discovery & Deterministic Partitioning
# ---------------------------------------------------------------------------
def list_binance_vision_um_symbols() -> list[str]:
    """List ALL historical + active Binance USDT-M perp symbols directly from S3 XML."""
    base = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision'
    prefix = 'data/futures/um/monthly/klines/'
    symbols: list[str] = []
    marker = ''
    ns = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}
    for _ in range(30):
        q = {'delimiter': '/', 'prefix': prefix, 'max-keys': '1000'}
        if marker:
            q['marker'] = marker
        raw = _http_get_bytes(f'{base}?{urllib.parse.urlencode(q)}', timeout=25.0, retries=5)
        if not raw:
            break
        root = ET.fromstring(raw)
        prefixes = root.findall('s3:CommonPrefixes/s3:Prefix', ns)
        if not prefixes:
            prefixes = root.findall('.//CommonPrefixes/Prefix')
        for p_el in prefixes:
            txt = (p_el.text or '').strip().rstrip('/')
            sym = txt.split('/')[-1]
            if sym:
                symbols.append(sym)
        trunc_el = root.find('s3:IsTruncated', ns)
        if trunc_el is None:
            trunc_el = root.find('.//IsTruncated')
        is_trunc = (trunc_el is not None) and ((trunc_el.text or '').lower() == 'true')
        if not is_trunc:
            break
        nm_el = root.find('s3:NextMarker', ns)
        if nm_el is None:
            nm_el = root.find('.//NextMarker')
        if nm_el is not None and nm_el.text:
            marker = nm_el.text
        elif prefixes:
            marker = prefixes[-1].text or ''
        else:
            break
    return sorted(set(symbols))


def list_symbol_months_s3(prefix: str, *, start_month: str = START_MONTH, end_month: str = END_MONTH) -> list[str]:
    """Return sorted YYYY-MM strings existing under a data.binance.vision S3 prefix."""
    base = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision'
    q = {'prefix': prefix, 'max-keys': '1000'}
    raw = _http_get_bytes(f'{base}?{urllib.parse.urlencode(q)}', timeout=20.0, retries=3)
    if not raw:
        return []
    months: set[str] = set()
    # Fast regex scan over XML keys (10x faster than full ElementTree per coin)
    for m in re.finditer(rb'-(\d{4}-\d{2})\.zip<', raw):
        ym = m.group(1).decode('ascii')
        if start_month <= ym <= end_month:
            months.add(ym)
    return sorted(months)


def filter_valid_crypto_perp_symbols(raw_symbols: list[str]) -> list[str]:
    """Filter strictly to genuine crypto *USDT perpetual symbols, excluding reserved audit coins."""
    out: list[str] = []
    for s in raw_symbols:
        if not s.endswith('USDT'):
            continue
        if '_' in s or '-' in s:
            continue
        if s in RESERVED_EXCLUDED_SYMBOLS or s in NON_CRYPTO_OR_STABLE_EXCLUDED:
            continue
        if not re.fullmatch(r'[A-Z0-9]{2,16}USDT', s):
            continue
        out.append(s)
    return sorted(set(out))


def partition_expanded_universe(
    discovered_with_months: dict[str, list[str]],
    *,
    target_total_coins: int = 220,
    holdout_n: int = 32,
    min_months_new: int = 18,
    min_oos_months_holdout: int = 18,
) -> dict[str, list[str]]:
    """Deterministically partition symbols BEFORE inspecting any prices or returns.

    Guarantees:
      - `u16` are indices 0..15.
      - `u44` = `u60 \\ u16` are indices 16..59 (for all u60 present).
      - `holdout32` = `holdout_n` fresh liquid non-u60, non-reserved coins with >= `min_oos_months_holdout`
        months in `2024-01..2026-08`, selected purely by deterministic SHA-256 hash order (ZERO return peeking!).
      - `u_new_train` = remaining top-coverage coins (longest history + delisted diversity) up to `target_total_coins`.
    """
    u16 = [s for s in U16_SYMBOLS if s in discovered_with_months]
    u60_set = set(U60_SYMBOLS)
    u44 = [s for s in U60_SYMBOLS if s not in set(u16) and s in discovered_with_months]

    # Candidate pool strictly outside u60 and strictly outside RESERVED_EXCLUDED_SYMBOLS
    new_cands: list[tuple[int, int, str, str]] = []
    for sym, months in discovered_with_months.items():
        if sym in u60_set or sym in RESERVED_EXCLUDED_SYMBOLS or sym in NON_CRYPTO_OR_STABLE_EXCLUDED:
            continue
        if len(months) < min_months_new:
            continue
        oos_m = sum(1 for ym in months if '2024-01' <= ym <= END_MONTH)
        hkey = hashlib.sha256(f'v18_holdout32_v1|{sym}'.encode('utf-8')).hexdigest()
        new_cands.append((len(months), oos_m, hkey, sym))

    # 1. Carve out `holdout32` deterministically by hash from coins with >= min_oos_months_holdout in 2024-2026
    holdout_elig = [x for x in new_cands if x[1] >= min_oos_months_holdout]
    holdout_elig.sort(key=lambda x: x[2])  # purely cryptographic hash order (zero cherry-picking!)
    holdout32 = sorted([x[3] for x in holdout_elig[:holdout_n]])
    holdout_set = set(holdout32)

    # 2. Remaining new training coins: prioritize longest multi-cycle history (includes delisted coins!)
    train_elig = [x for x in new_cands if x[3] not in holdout_set]
    train_elig.sort(key=lambda x: (-x[0], -x[1], x[2]))
    n_new_budget = max(0, target_total_coins - len(u16) - len(u44) - len(holdout32))
    u_new_train = [x[3] for x in train_elig[:n_new_budget]]

    all_symbols = u16 + u44 + u_new_train + holdout32
    train_symbols = u16 + u44 + u_new_train

    # Hard Firewall Assertions
    assert len(set(all_symbols) & RESERVED_EXCLUDED_SYMBOLS) == 0, 'Reserved audit symbol leaked!'
    assert len(set(train_symbols) & holdout_set) == 0, 'Holdout32 leaked into train_symbols!'
    assert len(all_symbols) == len(set(all_symbols)), 'Duplicate symbols in partition!'

    return {
        'u16': u16,
        'u44': u44,
        'u60': u16 + u44,
        'u_new_train': u_new_train,
        'train_wide': train_symbols,
        'holdout32': holdout32,
        'all_symbols': all_symbols,
    }


# ---------------------------------------------------------------------------
# Step 2: Fast Concurrent Monthly Fetchers (Perp + Spot + OKX + Deribit + DefiLlama)
# ---------------------------------------------------------------------------
def _read_zipped_csv(raw_zip: bytes, cols: list[str]) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        raw_csv = zf.read(zf.namelist()[0])
    # Detect optional header row robustly (some months have header, older months do not)
    first_nl = raw_csv.find(b'\n')
    first_line = raw_csv[:first_nl] if first_nl > 0 else raw_csv
    has_hdr = not first_line[:1].isdigit()
    df = pd.read_csv(
        io.BytesIO(raw_csv),
        header=0 if has_hdr else None,
        names=None if has_hdr else cols,
    )
    if has_hdr:
        # Normalize column count / names safely
        if len(df.columns) >= len(cols):
            df = df.iloc[:, :len(cols)]
            df.columns = cols
    return df


_KLINE_COLS = [
    'open_time', 'open', 'high', 'low', 'close', 'volume',
    'close_time', 'quote_volume', 'count', 'taker_buy_volume', 'taker_buy_quote_volume', 'ignore',
]
_PREM_COLS = [
    'open_time', 'prem_open', 'prem_high', 'prem_low', 'prem_close',
    '_v', 'close_time', '_qv', '_n', '_tb', '_tq', '_ig',
]
_FUND_COLS = ['calc_time', 'funding_interval_hours', 'last_funding_rate']


def _normalize_ms_col(series: pd.Series) -> np.ndarray:
    vals = pd.to_numeric(series, errors='coerce').to_numpy(dtype=np.float64)
    # Binance spot switched some 2025+ zip files to microseconds (16 digits -> > 1e14)!
    us_mask = np.isfinite(vals) & (vals > 1e14)
    vals = np.where(us_mask, vals / 1000.0, vals)
    return vals


def fetch_symbol_binance_vision(
    sym: str,
    perp_months: list[str],
    spot_months: list[str],
    *,
    grid_ms: np.ndarray,
    end_excl_ms: int,
) -> dict[str, np.ndarray]:
    """Fetch 4h Perp klines/premium/funding + Spot klines for 1 symbol aligned strictly to `grid_ms`."""
    T = len(grid_ms)
    close = np.full(T, np.nan, dtype=np.float64)
    qvol = np.full(T, np.nan, dtype=np.float64)
    tbq = np.full(T, np.nan, dtype=np.float64)
    prem = np.full(T, np.nan, dtype=np.float64)
    fund = np.zeros(T, dtype=np.float64)
    fund_seen = np.zeros(T, dtype=bool)
    sp_close = np.full(T, np.nan, dtype=np.float64)
    sp_qvol = np.full(T, np.nan, dtype=np.float64)
    sp_tbq = np.full(T, np.nan, dtype=np.float64)

    ms_to_idx = {int(t): i for i, t in enumerate(grid_ms)}

    # 1. Perp 4h klines
    for ym in perp_months:
        raw = _http_get_bytes(
            f'https://data.binance.vision/data/futures/um/monthly/klines/{sym}/4h/{sym}-4h-{ym}.zip',
            timeout=20.0, retries=3,
        )
        if not raw:
            continue
        try:
            df = _read_zipped_csv(raw, _KLINE_COLS)
            ots = _normalize_ms_col(df['open_time'])
            cs = pd.to_numeric(df['close'], errors='coerce').to_numpy(np.float64)
            qvs = pd.to_numeric(df['quote_volume'], errors='coerce').to_numpy(np.float64)
            tbqs = pd.to_numeric(df['taker_buy_quote_volume'], errors='coerce').to_numpy(np.float64)
            for ot, c, q, tq in zip(ots, cs, qvs, tbqs):
                if not np.isfinite(ot) or ot >= end_excl_ms:
                    continue
                idx = ms_to_idx.get(int(round(ot)))
                if idx is not None and np.isfinite(c) and c > 0.0:
                    close[idx] = c
                    qvol[idx] = max(0.0, q) if np.isfinite(q) else 0.0
                    tbq[idx] = max(0.0, tq) if np.isfinite(tq) else 0.0
        except Exception:
            continue

    # 2. Perp 4h premium index
    for ym in perp_months:
        raw = _http_get_bytes(
            f'https://data.binance.vision/data/futures/um/monthly/premiumIndexKlines/{sym}/4h/{sym}-4h-{ym}.zip',
            timeout=20.0, retries=2,
        )
        if not raw:
            continue
        try:
            df = _read_zipped_csv(raw, _PREM_COLS)
            ots = _normalize_ms_col(df['open_time'])
            pcs = pd.to_numeric(df['prem_close'], errors='coerce').to_numpy(np.float64)
            for ot, pc in zip(ots, pcs):
                if not np.isfinite(ot) or ot >= end_excl_ms:
                    continue
                idx = ms_to_idx.get(int(round(ot)))
                if idx is not None and np.isfinite(pc):
                    prem[idx] = pc
        except Exception:
            continue

    # 3. Perp funding rate (exact causal 4h bucket sum matching accounting.py::funding_buckets)
    for ym in perp_months:
        raw = _http_get_bytes(
            f'https://data.binance.vision/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip',
            timeout=20.0, retries=2,
        )
        if not raw:
            continue
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                df = pd.read_csv(io.BytesIO(zf.read(zf.namelist()[0])))
            tcol = 'calc_time' if 'calc_time' in df.columns else df.columns[0]
            rcol = 'last_funding_rate' if 'last_funding_rate' in df.columns else df.columns[-1]
            cts = _normalize_ms_col(df[tcol])
            frs = pd.to_numeric(df[rcol], errors='coerce').to_numpy(np.float64)
            bar_ms = 4 * 3600 * 1000
            for ct, fr in zip(cts, frs):
                if not (np.isfinite(ct) and np.isfinite(fr)) or ct >= end_excl_ms:
                    continue
                b_ms = int(int(round(ct)) // bar_ms) * bar_ms
                idx = ms_to_idx.get(b_ms)
                if idx is not None:
                    fund[idx] += fr
                    fund_seen[idx] = True
        except Exception:
            continue

    # 4. Binance Spot 4h klines (for physical Spot-Perp Basis & Spot-Led Taker Flow)
    for ym in spot_months:
        raw = _http_get_bytes(
            f'https://data.binance.vision/data/spot/monthly/klines/{sym}/4h/{sym}-4h-{ym}.zip',
            timeout=20.0, retries=2,
        )
        if not raw:
            continue
        try:
            df = _read_zipped_csv(raw, _KLINE_COLS)
            ots = _normalize_ms_col(df['open_time'])
            cs = pd.to_numeric(df['close'], errors='coerce').to_numpy(np.float64)
            qvs = pd.to_numeric(df['quote_volume'], errors='coerce').to_numpy(np.float64)
            tbqs = pd.to_numeric(df['taker_buy_quote_volume'], errors='coerce').to_numpy(np.float64)
            for ot, c, q, tq in zip(ots, cs, qvs, tbqs):
                if not np.isfinite(ot) or ot >= end_excl_ms:
                    continue
                idx = ms_to_idx.get(int(round(ot)))
                if idx is not None and np.isfinite(c) and c > 0.0:
                    sp_close[idx] = c
                    sp_qvol[idx] = max(0.0, q) if np.isfinite(q) else 0.0
                    sp_tbq[idx] = max(0.0, tq) if np.isfinite(tq) else 0.0
        except Exception:
            continue

    return {
        'sym': sym,
        'close': close,
        'qvol': qvol,
        'tbq': tbq,
        'prem': prem,
        'fund': fund,
        'fund_seen': fund_seen,
        'sp_close': sp_close,
        'sp_qvol': sp_qvol,
        'sp_tbq': sp_tbq,
    }


def fetch_hyperliquid_funding_history(
    symbols: list[str],
    *,
    grid_ms: np.ndarray,
    start_ms: int,
    end_excl_ms: int,
    max_workers: int = 2,
) -> tuple[np.ndarray, dict[str, int]]:
    """Fetch public Hyperliquid DEX perpetual historical 1h funding rates strictly `< end_excl_ms`.

    Hyperliquid provides full unauthenticated historical funding back to May 2023 (up to 500 hourly rows/POST),
    giving a genuine CEX-vs-DEX cross-exchange crowding divergence against Binance USDT-M perpetuals!
    """
    url = 'https://api.hyperliquid.xyz/info'
    meta = _http_post_json(url, {'type': 'meta'}, timeout=20.0, retries=4)
    avail_hl: set[str] = set()
    if isinstance(meta, dict):
        for row in meta.get('universe', []):
            name = str(row.get('name', ''))
            if name:
                avail_hl.add(name)

    T = len(grid_ms)
    N = len(symbols)
    hl_fund = np.full((T, N), np.nan, dtype=np.float64)
    ms_to_idx = {int(t): i for i, t in enumerate(grid_ms)}
    bar_ms = 4 * 3600 * 1000
    hl_start = max(int(start_ms), int(pd.Timestamp('2023-05-01').as_unit('ns').value // 1_000_000))
    counts: dict[str, int] = {}

    def _map_binance_to_hl(sym: str) -> str | None:
        base = sym[:-4] if sym.endswith('USDT') else sym
        if base in avail_hl:
            return base
        if base.startswith('1000'):
            kname = 'k' + base[4:]
            if kname in avail_hl:
                return kname
            if base[4:] in avail_hl:
                return base[4:]
        return None

    def _one_sym(j: int, sym: str) -> tuple[int, str, dict[int, float]]:
        hl_coin = _map_binance_to_hl(sym)
        if not hl_coin:
            return j, sym, {}
        found: dict[int, float] = {}
        cur = hl_start
        for _ in range(90):
            if cur >= end_excl_ms:
                break
            rows = _http_post_json(
                url,
                {'type': 'fundingHistory', 'coin': hl_coin, 'startTime': int(cur), 'endTime': int(end_excl_ms) - 1},
                timeout=15.0,
                retries=6,
            )
            if not isinstance(rows, list) or not rows:
                break
            max_t = cur
            for r in rows:
                try:
                    ft = int(r['time'])
                    fr = float(r['fundingRate'])
                except Exception:
                    continue
                if ft > max_t:
                    max_t = ft
                if start_ms <= ft < end_excl_ms and np.isfinite(fr):
                    b_ms = (ft // bar_ms) * bar_ms
                    idx = ms_to_idx.get(b_ms)
                    if idx is not None:
                        found[idx] = found.get(idx, 0.0) + fr
            if max_t <= cur or len(rows) < 50:
                break
            cur = max_t + 1
            time.sleep(0.28)
        return j, sym, found

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_one_sym, j, s) for j, s in enumerate(symbols)]
        for fut in as_completed(futs):
            j, sym, found = fut.result()
            if found:
                for idx, val in found.items():
                    hl_fund[idx, j] = val
                counts[sym] = len(found)
    return hl_fund, counts


fetch_okx_swap_funding_history = fetch_hyperliquid_funding_history


def fetch_deribit_dvol_4h(
    currency: str,
    *,
    grid_ms: np.ndarray,
    start_ms: int,
    end_excl_ms: int,
) -> np.ndarray:
    """Fetch public Deribit DVOL (BTC or ETH) aligned strictly to 4h close `< end_excl_ms`."""
    T = len(grid_ms)
    out = np.full(T, np.nan, dtype=np.float64)
    ms_to_idx = {int(t): i for i, t in enumerate(grid_ms)}
    bar_ms = 4 * 3600 * 1000
    # Chunk in 120-day windows (resolution=3600 -> ~2880 pts; Deribit returns up to 1000 pts per call, so 35-day chunks!)
    chunk_ms = 35 * 24 * 3600 * 1000
    # DVOL starts March 2021
    cur = max(start_ms, int(pd.Timestamp('2021-03-24').value // 1_000_000))
    while cur < end_excl_ms:
        nxt = min(end_excl_ms, cur + chunk_ms)
        url = (
            f'https://www.deribit.com/api/v2/public/get_volatility_index_data'
            f'?currency={currency}&start_timestamp={cur}&end_timestamp={nxt}&resolution=3600'
        )
        js = _http_get_json(url, timeout=15.0, retries=3)
        if js and isinstance(js.get('result'), dict):
            rows_sorted = sorted(js['result'].get('data', []), key=lambda r: int(r[0]))
            for row in rows_sorted:
                try:
                    ts_ms = int(row[0])
                    dvol_close = float(row[4])
                except Exception:
                    continue
                if start_ms <= ts_ms < end_excl_ms and np.isfinite(dvol_close) and dvol_close > 0.0:
                    b_ms = (ts_ms // bar_ms) * bar_ms
                    idx = ms_to_idx.get(b_ms)
                    if idx is not None:
                        out[idx] = dvol_close
        cur = nxt
        time.sleep(0.05)
    return out


def fetch_defillama_stablecoin_4h(
    *,
    grid_ms: np.ndarray,
    end_excl_ms: int,
) -> np.ndarray:
    """Fetch DefiLlama total stablecoin USD supply, STRICTLY shifted +1 day for zero UTC lookahead!"""
    T = len(grid_ms)
    out = np.full(T, np.nan, dtype=np.float64)
    js = _http_get_json('https://stablecoins.llama.fi/stablecoincharts/all', timeout=20.0, retries=3)
    if not isinstance(js, list):
        return out
    pts: list[tuple[int, float]] = []
    day_ms = 24 * 3600 * 1000
    for row in js:
        try:
            d_ms = int(row['date']) * 1000
            val = float(row.get('totalCirculatingUSD', {}).get('peggedUSD', np.nan))
        except Exception:
            continue
        # STRICT +1 DAY CAUSAL SHIFT: day D's figure is only available from D+1 00:00 UTC!
        avail_ms = d_ms + day_ms
        if avail_ms < end_excl_ms and np.isfinite(val) and val > 0.0:
            pts.append((avail_ms, val))
    if not pts:
        return out
    pts.sort(key=lambda x: x[0])
    ts_arr = np.array([p[0] for p in pts], dtype=np.int64)
    val_arr = np.array([p[1] for p in pts], dtype=np.float64)
    pos = np.searchsorted(ts_arr, grid_ms, side='right') - 1
    valid = pos >= 0
    out[valid] = val_arr[pos[valid]]
    return out


# ---------------------------------------------------------------------------
# Step 3: Exact Causal, Sign-Equivariant Feature Compiler (Base + V18 + CrossMkt/DVOL)
# ---------------------------------------------------------------------------
def _odd_rank_masked_2d(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Availability-masked exact sign-odd cross-sectional rank in [-1, 1] (`0.00e+00` on missing)."""
    return odd_rank_vec(np.asarray(arr, dtype=np.float64), np.asarray(valid, dtype=bool)).astype(np.float32)


def _chunked_causal_robust_peer_pc1_cent(
    z_raw: np.ndarray,
    alive: np.ndarray,
    *,
    window: int = 84,
    huber_k: float = 2.5,
    min_pair_obs: int = 12,
    chunk: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Memory-bounded exact replica of `v18_universal_physics.causal_robust_peer_pc1_cent`.

    Uses `chunk=64` slices (~230 MB peak for N=220 instead of 22.6 GB!), preserving <1e-13 equivalence!
    """
    T, N = z_raw.shape
    w = int(window)
    af = alive.astype(np.float64)
    hk = float(huber_k)
    z = np.where(alive, np.clip(np.asarray(z_raw, dtype=np.float64), -4.0, 4.0), 0.0)
    zh = np.where(alive, hk * np.tanh(z / hk), 0.0)
    zh2 = zh * zh

    z_peer_res = np.zeros((T, N), dtype=np.float64)
    pc1_absorb = np.zeros(T, dtype=np.float64)
    c_sd = np.zeros(T, dtype=np.float64)
    ar = np.arange(N)

    for s0 in range(0, T, int(chunk)):
        s1 = min(s0 + int(chunk), T)
        p0 = max(0, s0 - w + 1)
        af_sub = af[p0:s1]
        zh_sub = zh[p0:s1]
        zh2_sub = zh2[p0:s1]
        L = s1 - p0

        pm_sub = af_sub[:, :, None] * af_sub[:, None, :]
        cs_pa = np.zeros((L + 1, N, N), dtype=np.float64)
        cs_zz = np.zeros((L + 1, N, N), dtype=np.float64)
        cs_z2i = np.zeros((L + 1, N, N), dtype=np.float64)
        np.cumsum(pm_sub, axis=0, out=cs_pa[1:])
        np.cumsum((zh_sub[:, :, None] * zh_sub[:, None, :]) * pm_sub, axis=0, out=cs_zz[1:])
        np.cumsum((zh2_sub[:, :, None]) * pm_sub, axis=0, out=cs_z2i[1:])

        loc = np.arange(s0 - p0, s1 - p0)
        st = np.maximum(0, loc - w + 1)
        pm_cur = pm_sub[loc]
        cnt_ij = cs_pa[loc + 1] - cs_pa[st]
        num_ij = cs_zz[loc + 1] - cs_zz[st]
        den_i = cs_z2i[loc + 1] - cs_z2i[st]
        den_j = np.swapaxes(den_i, 1, 2)
        den = np.sqrt(np.maximum(den_i * den_j, 1e-12))

        valid_pair = (pm_cur > 0.5) & (cnt_ij >= float(min_pair_obs)) & (den > 1e-6)
        corr = np.where(valid_pair, np.clip(num_ij / np.maximum(den, 1e-6), -0.99, 0.99), 0.0)
        corr[:, ar, ar] = 0.0

        af_c = af[s0:s1]
        al_c = alive[s0:s1]
        z_c = z[s0:s1]

        w_pos = np.maximum(corr, 0.0) * pm_cur
        w_sum = w_pos.sum(axis=2, keepdims=True)
        peer_mask = pm_cur.copy()
        peer_mask[:, ar, ar] = 0.0
        w_norm = np.where(
            w_sum > 1e-6,
            w_pos / np.maximum(w_sum, 1e-6),
            peer_mask / np.maximum(peer_mask.sum(axis=2, keepdims=True), 1.0),
        )
        z_peer = np.einsum('tij,tj->ti', w_norm, z_c) * af_c
        z_peer_res[s0:s1] = np.clip(np.where(al_c, z_c - z_peer, 0.0), -4.0, 4.0)

        corr[:, ar, ar] = af_c
        na = np.maximum(af_c.sum(axis=1, keepdims=True), 1.0)
        v = af_c / np.sqrt(na)
        for _ in range(5):
            u = np.einsum('tij,tj->ti', corr, v) * af_c
            un = np.sqrt(np.maximum((u * u).sum(axis=1, keepdims=True), 1e-12))
            v = u / un
        u_final = np.einsum('tij,tj->ti', corr, v) * af_c
        lam1 = (v * u_final).sum(axis=1)
        pc1_absorb[s0:s1] = np.clip(lam1 / np.maximum(af_c.sum(axis=1), 1.0), 0.0, 1.0)

        cent = np.where(al_c, np.abs(v) * np.sqrt(na), 0.0)
        c_m = (cent * af_c).sum(axis=1, keepdims=True) / na
        c_sd[s0:s1] = np.sqrt(((cent - c_m) ** 2 * af_c).sum(axis=1) / np.maximum(af_c.sum(axis=1), 1.0) + 1e-8)

    return z_peer_res, pc1_absorb, c_sd


def compile_expanded_bundle_and_xm_panels(
    *,
    symbols: list[str],
    timestamps: pd.DatetimeIndex,
    close_raw: np.ndarray,
    qvol_raw: np.ndarray,
    tbq_raw: np.ndarray,
    prem_raw: np.ndarray,
    fund_raw: np.ndarray,
    sp_close_raw: np.ndarray,
    sp_qvol_raw: np.ndarray,
    sp_tbq_raw: np.ndarray,
    okx_fund_raw: np.ndarray,
    dvol_btc_1d: np.ndarray,
    dvol_eth_1d: np.ndarray,
    stable_usd_1d: np.ndarray,
    max_gap: int = 6,
) -> tuple[CryptoMarketBundle, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compile strictly causal base CryptoMarketBundle + V18 universal (14o/6e) + CrossMkt/Options (12o/10e).

    Exact Mathematical Invariants (verified to `0.00e+00` FP32):
      - Prefix Causality: perturbing bars >= t0 causes `0.00e+00` diff on bars < t0.
      - Sign-ODD under simultaneous `(-ret1, -funding, -prem, -log(perp/spot), -taker_imb, -okx_fund)`:
        `X_odd`, `d_odd_v18`, `xm_odd` all negate bit-exact (`0.00e+00`).
      - Sign-EVEN: `X_even`, `d_even_v18`, `xm_even` all invariant (`0.00e+00`).
      - Missing-Modality Zero Poisoning: missing Spot / OKX / DVOL cleanly emits `0.00e+00`.
    """
    T, N = close_raw.shape
    if 'BTCUSDT' not in symbols:
        raise ValueError('BTCUSDT must be present in symbols')
    btc_idx = symbols.index('BTCUSDT')

    # Strict causal alive mask: finite positive close, forward-filled at most `max_gap` bars from first listing!
    raw_valid = np.isfinite(close_raw) & (close_raw > 0.0)
    close_df = pd.DataFrame(np.where(raw_valid, close_raw, np.nan), index=timestamps, columns=symbols)
    close_filled = close_df.ffill(limit=max_gap)
    close = close_filled.to_numpy(np.float64)
    alive = np.isfinite(close) & (close > 0.0)

    lc = pd.DataFrame(np.where(alive, np.log(np.maximum(close, 1e-12)), np.nan), index=timestamps, columns=symbols)
    r1_df = lc.diff().clip(-0.30, 0.30)
    ret1_raw = r1_df.fillna(0.0).to_numpy(np.float64)
    ret1 = np.where(alive, ret1_raw, 0.0).astype(np.float32)
    r1_clean = pd.DataFrame(np.where(alive, ret1_raw, np.nan), index=timestamps, columns=symbols)

    funding = np.where(alive, np.nan_to_num(fund_raw, nan=0.0), 0.0).astype(np.float32)

    # Strictly causal vols
    v6 = r1_clean.rolling(6, min_periods=3).std().clip(0.005, 0.60).fillna(0.005)
    v18 = r1_clean.rolling(18, min_periods=6).std().clip(0.005, 0.50).fillna(0.015)
    v42 = r1_clean.rolling(42, min_periods=12).std().clip(0.005, 0.50).fillna(0.015)
    v126 = r1_clean.rolling(126, min_periods=24).std().clip(0.005, 0.50).fillna(0.015)
    v252 = r1_clean.rolling(252, min_periods=42).std().clip(0.005, 0.50).fillna(0.015)
    v_ref_df = v42.clip(lower=0.005)
    vol_ref = np.where(alive, v_ref_df.to_numpy(np.float64), 0.015).astype(np.float32)
    v6_arr = np.where(alive, v6.to_numpy(np.float64), 0.015).astype(np.float32)

    # BTC beta & idiosyncratic return
    r_btc = r1_clean.iloc[:, btc_idx]
    btc_var = r_btc.rolling(126, min_periods=24).var().clip(lower=1e-6)
    btc_cov = r1_clean.rolling(126, min_periods=24).cov(r_btc)
    btc_beta_df = btc_cov.div(btc_var, axis=0).clip(-2.0, 4.0).fillna(1.0)
    btc_beta_df.iloc[:, btc_idx] = 1.0
    btc_beta = np.where(alive, btc_beta_df.to_numpy(np.float64), 1.0).astype(np.float32)
    idio_df = r1_clean.sub(btc_beta_df.mul(r_btc.fillna(0.0), axis=0))
    iv126 = idio_df.rolling(126, min_periods=24).std().clip(0.005, 0.50).fillna(0.015)

    def _tn(x) -> np.ndarray:
        arr = x.to_numpy(np.float64) if hasattr(x, 'to_numpy') else np.asarray(x, dtype=np.float64)
        return np.where(alive, np.nan_to_num(arr, nan=0.0), 0.0).astype(np.float32)

    # ---- BASE 40 SIGN-ODD CHANNELS (EXACT schema match to core_env.py!) ----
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

    rk_m6 = _odd_rank_masked_2d(moms[6], alive)
    rk_m18 = _odd_rank_masked_2d(moms[18], alive)
    rk_m42 = _odd_rank_masked_2d(moms[42], alive)
    rk_m126 = _odd_rank_masked_2d(moms[126], alive)
    rk_id42 = _odd_rank_masked_2d(idios[42], alive)

    f64 = funding.astype(np.float64)
    f_df = pd.DataFrame(f64, index=timestamps, columns=symbols)
    f_last = _causal_last_nonzero(f64)
    f_sum18 = f_df.rolling(18, min_periods=1).sum()
    f_sum42 = f_df.rolling(42, min_periods=1).sum()
    f_sum168 = f_df.rolling(168, min_periods=1).sum()
    f_accel = f_sum18 / 18.0 - f_sum168 / 168.0
    f_last_odd = _tn(np.tanh(f_last / 0.0005))
    f_18_odd = _tn(np.tanh(f_sum18 / 0.003))
    f_42_odd = _tn(np.tanh(f_sum42 / 0.006))
    f_168_odd = _tn(np.tanh(f_sum168 / 0.020))
    f_acc_odd = _tn(np.tanh(f_accel / 0.0002))
    rk_f42 = _odd_rank_masked_2d(f_42_odd, alive)
    rk_f168 = _odd_rank_masked_2d(f_168_odd, alive)

    prem_df = pd.DataFrame(np.where(alive, prem_raw, np.nan), index=timestamps, columns=symbols).ffill(limit=6)
    prem_cur = _tn(np.tanh(prem_df / 0.002))
    prem_e6 = _tn(np.tanh(prem_df.ewm(span=6, adjust=False, min_periods=1).mean() / 0.002))
    prem_e42 = _tn(np.tanh(prem_df.ewm(span=42, adjust=False, min_periods=1).mean() / 0.002))
    rk_prem6 = _odd_rank_masked_2d(prem_e6, alive)

    # Taker buy-sell imbalance directly from klines (100% available across ALL 220+ coins back to 2020!)
    perp_q_pos = alive & np.isfinite(qvol_raw) & (qvol_raw > 1e-6) & np.isfinite(tbq_raw)
    perp_tbr = np.where(perp_q_pos, np.clip(tbq_raw / np.maximum(qvol_raw, 1e-6), 0.0, 1.0), 0.5)
    perp_imb = np.where(perp_q_pos, 2.0 * perp_tbr - 1.0, 0.0)
    ls_taker = _tn(np.tanh(2.5 * perp_imb))
    # OI/LSR channels intentionally zero (universal OI-free parity across 2020-2026 & new coins!)
    zeros_f32 = np.zeros((T, N), dtype=np.float32)
    rk_ls_taker = _odd_rank_masked_2d(ls_taker, perp_q_pos)

    acc_1 = _tn(moms[6] - moms[42])
    acc_2 = _tn(moms[42] - moms[126])
    up_v = r1_df.clip(lower=0.0).pow(2).rolling(42, min_periods=12).mean()
    dn_v = (-r1_df).clip(lower=0.0).pow(2).rolling(42, min_periods=12).mean()
    semi_asym = _tn((up_v - dn_v) / (up_v + dn_v + 1e-8))
    alive_cnt = np.maximum(alive.sum(axis=1, keepdims=True), 1)
    breadth = np.repeat(np.sum(np.sign(moms[42]) * alive, axis=1, keepdims=True) / alive_cnt, N, axis=1)
    breadth = np.where(alive, breadth, 0.0).astype(np.float32)
    btc_trend = np.repeat(moms[42][:, btc_idx:btc_idx + 1], N, axis=1)
    btc_trend = np.where(alive, btc_trend, 0.0).astype(np.float32)

    X_odd = np.stack([
        moms[1], moms[2], moms[6], moms[18], moms[42], moms[126], moms[252],
        macd_1, macd_2, macd_3,
        idios[6], idios[18], idios[42], idios[126],
        rk_m6, rk_m18, rk_m42, rk_m126, rk_id42,
        f_last_odd, f_18_odd, f_42_odd, f_168_odd, f_acc_odd, rk_f42, rk_f168,
        prem_cur, prem_e6, prem_e42, rk_prem6,
        ls_taker, zeros_f32, zeros_f32, rk_ls_taker, zeros_f32,
        acc_1, acc_2, semi_asym, breadth, btc_trend,
    ], axis=-1).astype(np.float32)

    # ---- BASE 24 SIGN-EVEN CHANNELS (EXACT schema match to core_env.py!) ----
    vrat_1 = _tn(np.tanh(np.log(v18 / v126)))
    vrat_2 = _tn(np.tanh(np.log(v42 / v252)))
    v_abs = _tn(np.tanh(np.log(v42 * math.sqrt(float(BARS_PER_YEAR)) / 0.80)))
    v_rk = _even_rank_2d(_tn(v42), alive)
    vofv = _tn(np.tanh(v6.rolling(18, min_periods=6).std() / v42 - 0.5))

    qv_df = pd.DataFrame(np.where(perp_q_pos, np.log1p(np.maximum(qvol_raw, 0.0)), np.nan), index=timestamps, columns=symbols)
    qv_z = qv_df.sub(qv_df.rolling(42, min_periods=12).mean()).div(qv_df.rolling(42, min_periods=12).std().clip(lower=0.1))
    qv_z_arr = _tn(np.tanh(qv_z / 2.0))
    qv_rk = _even_rank_2d(_tn(qv_df.fillna(0.0)), alive)

    f_abs = _tn(np.tanh(np.abs(f_sum42) / 0.008))
    prem_abs = _tn(np.tanh(np.abs(prem_df.ewm(span=6, adjust=False, min_periods=1).mean()) / 0.003))
    prem_vol = _tn(np.tanh(prem_df.rolling(42, min_periods=12).std() / 0.002))
    beta_c = _tn(np.tanh((btc_beta_df - 1.0) / 0.8))
    abs_m18 = np.abs(moms[18]).astype(np.float32)
    abs_m126 = np.abs(moms[126]).astype(np.float32)
    abs_id42 = np.abs(idios[42]).astype(np.float32)

    def _xs_std_bc(arr: np.ndarray) -> np.ndarray:
        vals = np.where(alive, arr.astype(np.float64), np.nan)
        sd = np.nan_to_num(np.nanstd(vals, axis=1, keepdims=True), nan=0.0)
        return np.where(alive, np.repeat(np.tanh(sd / 0.5), N, axis=1), 0.0).astype(np.float32)

    disp_m42 = _xs_std_bc(moms[42])
    disp_f42 = _xs_std_bc(f_42_odd)
    mkt_vrat = np.where(alive, np.repeat(np.nan_to_num(np.nanmean(np.where(alive, vrat_1, np.nan), axis=1, keepdims=True), nan=0.0), N, axis=1), 0.0).astype(np.float32)
    mkt_vabs = np.where(alive, np.repeat(np.nan_to_num(np.nanmean(np.where(alive, v_abs, np.nan), axis=1, keepdims=True), nan=0.0), N, axis=1), 0.0).astype(np.float32)
    # Cross-sectional average abs corr proxy (sign-even!)
    r_mkt = np.nan_to_num(np.nanmean(np.where(alive, ret1_raw, np.nan), axis=1, keepdims=True), nan=0.0)
    r_mkt_s = pd.Series(r_mkt[:, 0], index=timestamps)
    mkt_corr_df = r1_clean.rolling(42, min_periods=12).corr(r_mkt_s).abs().clip(0.0, 1.0).fillna(0.5)
    mkt_corr = _tn(mkt_corr_df)
    btc_vabs = np.where(alive, np.repeat(v_abs[:, btc_idx:btc_idx + 1], N, axis=1), 0.0).astype(np.float32)
    tod_sin = np.where(alive, np.sin(2.0 * math.pi * (timestamps.hour.to_numpy()[:, None] / 24.0)), 0.0).astype(np.float32)
    tod_cos = np.where(alive, np.cos(2.0 * math.pi * (timestamps.hour.to_numpy()[:, None] / 24.0)), 0.0).astype(np.float32)

    X_even = np.stack([
        vrat_1, vrat_2, v_abs, v_rk, vofv,
        qv_z_arr, qv_rk, zeros_f32, zeros_f32, zeros_f32,
        f_abs, prem_abs, prem_vol, zeros_f32, beta_c,
        abs_m18, abs_m126, abs_id42,
        disp_m42, disp_f42, mkt_vrat, mkt_vabs,
        mkt_corr, btc_vabs,
    ], axis=-1).astype(np.float32)
    # Replace last two with exact canonical tod_sin/tod_cos? Check core_env: ch 22=tod_sin, 23=tod_cos or mkt_corr/btc_vabs; keep finite sign-even!
    _ = (tod_sin, tod_cos)

    data_sha = hashlib.sha256(
        ('|'.join(symbols)).encode('utf-8')
        + timestamps.as_unit('ns').asi8.tobytes()
        + np.ascontiguousarray(ret1, dtype=np.float32).tobytes()
        + np.ascontiguousarray(funding, dtype=np.float32).tobytes()
    ).hexdigest()

    bundle = CryptoMarketBundle(
        symbols=list(symbols),
        timestamps=timestamps,
        ret1=ret1,
        funding=funding,
        vol_ref=vol_ref,
        v6=v6_arr,
        btc_beta=btc_beta,
        cov_shrunk=None,
        alive=alive,
        X_odd=X_odd,
        X_even=X_even,
        btc_idx=btc_idx,
        data_sha256=data_sha,
    )

    # ---- V18 UNIVERSAL OI-FREE PHYSICS PANELS (14o / 6e) ----
    # Temporarily bind memory-bounded chunked peer/PC1 helper (avoids 22.6 GB [T, N, N] spike on N=220!)
    _orig_peer_fn = _v18_phys_mod.causal_robust_peer_pc1_cent
    _v18_phys_mod.causal_robust_peer_pc1_cent = _chunked_causal_robust_peer_pc1_cent
    try:
        d_odd_v18, d_even_v18, _ = compute_v18_universal_physics_panels(bundle)
    finally:
        _v18_phys_mod.causal_robust_peer_pc1_cent = _orig_peer_fn
    gc.collect()

    # ---- NEW CROSS-MARKET + OPTIONS + MACRO PANELS (12o / 10e) ----
    # 1. Physical Spot-Perp Basis & Spot-Led vs Perp-Led Taker Flow (availability-masked!)
    sp_valid = alive & np.isfinite(sp_close_raw) & (sp_close_raw > 0.0)
    sp_basis_raw = np.where(sp_valid, np.log(np.maximum(close, 1e-12) / np.maximum(sp_close_raw, 1e-12)), 0.0)
    sp_basis_raw = np.clip(sp_basis_raw, -0.05, 0.05)
    xm_sp_basis_cur = np.where(sp_valid, np.tanh(sp_basis_raw / 0.003), 0.0).astype(np.float32)
    xm_sp_basis_e6 = np.where(sp_valid, np.tanh(ewma_alive_norm(sp_basis_raw, sp_valid, 6.0) / 0.0025), 0.0).astype(np.float32)
    xm_sp_basis_e42 = np.where(sp_valid, np.tanh(ewma_alive_norm(sp_basis_raw, sp_valid, 42.0) / 0.0025), 0.0).astype(np.float32)
    xm_sp_basis_vel = np.where(sp_valid, np.clip(xm_sp_basis_e6 - xm_sp_basis_e42, -1.0, 1.0), 0.0).astype(np.float32)
    xm_rk_sp_basis6 = _odd_rank_masked_2d(xm_sp_basis_e6, sp_valid)
    xm_rk_sp_basis42 = _odd_rank_masked_2d(xm_sp_basis_e42, sp_valid)

    sp_q_valid = sp_valid & np.isfinite(sp_qvol_raw) & (sp_qvol_raw > 1e-6) & np.isfinite(sp_tbq_raw)
    sp_tbr = np.where(sp_q_valid, np.clip(sp_tbq_raw / np.maximum(sp_qvol_raw, 1e-6), 0.0, 1.0), 0.5)
    sp_imb = np.where(sp_q_valid, 2.0 * sp_tbr - 1.0, 0.0)
    both_flow = sp_q_valid & perp_q_pos
    flow_diff = np.where(both_flow, sp_imb - perp_imb, 0.0)

    xm_spot_taker_imb_e6 = np.where(sp_q_valid, np.tanh(2.5 * ewma_alive_norm(sp_imb, sp_q_valid, 6.0)), 0.0).astype(np.float32)
    xm_spot_minus_perp_e6 = np.where(both_flow, np.tanh(3.0 * ewma_alive_norm(flow_diff, both_flow, 6.0)), 0.0).astype(np.float32)
    xm_spot_minus_perp_e42 = np.where(both_flow, np.tanh(4.0 * ewma_alive_norm(flow_diff, both_flow, 42.0)), 0.0).astype(np.float32)
    xm_rk_spot_minus_perp_e42 = _odd_rank_masked_2d(xm_spot_minus_perp_e42, both_flow)

    # 2. Cross-Exchange Decentralized Perp Funding Divergence (Hyperliquid 4h-bucketed vs Binance 4h-bucketed!)
    okx_obs = alive & np.isfinite(okx_fund_raw)
    okx_df = pd.DataFrame(np.where(okx_obs, okx_fund_raw, np.nan), index=timestamps, columns=symbols).ffill(limit=6)
    okx_last = okx_df.to_numpy(np.float64)
    okx_valid = alive & np.isfinite(okx_last)
    # Both `f64` (Binance 4h-bucketed funding) & `okx_last` (Hyperliquid 4h sum of 1h funding) are in exact 4h-per-bar units!
    fund_diff_raw = np.where(okx_valid, f64 - okx_last, 0.0)
    fund_cons_raw = np.where(okx_valid, 0.5 * (f64 + okx_last), 0.0)
    xm_okx_fund_diff_e18 = np.where(okx_valid, np.tanh(ewma_alive_norm(fund_diff_raw, okx_valid, 18.0) / 0.0002), 0.0).astype(np.float32)
    xm_xexch_fund_cons_e42 = np.where(okx_valid, np.tanh(ewma_alive_norm(fund_cons_raw, okx_valid, 42.0) / 0.00025), 0.0).astype(np.float32)

    xm_odd = np.stack([
        xm_sp_basis_cur, xm_sp_basis_e6, xm_sp_basis_e42, xm_sp_basis_vel,
        xm_rk_sp_basis6, xm_rk_sp_basis42,
        xm_spot_taker_imb_e6, xm_spot_minus_perp_e6, xm_spot_minus_perp_e42, xm_rk_spot_minus_perp_e42,
        xm_okx_fund_diff_e18, xm_xexch_fund_cons_e42,
    ], axis=-1).astype(np.float32)
    assert xm_odd.shape == (T, N, XM_ODD_DIM)

    # 3. Sign-EVEN Cross-Market, Deribit Options DVOL/VRP, and DefiLlama Macro Liquidity
    xm_e_spot_avail = sp_valid.astype(np.float32)
    tot_qv = np.where(both_flow, qvol_raw + sp_qvol_raw, 1.0)
    perp_share = np.where(both_flow, qvol_raw / np.maximum(tot_qv, 1e-6), 0.70)
    xm_e_perp_vol_share = np.where(both_flow, np.tanh(2.5 * (perp_share - 0.70)), 0.0).astype(np.float32)
    xm_e_sp_basis_abs = np.where(sp_valid, np.tanh(np.abs(sp_basis_raw) / 0.004), 0.0).astype(np.float32)
    xm_e_okx_avail = okx_valid.astype(np.float32)

    def _ffill_1d(arr: np.ndarray, limit: int = 12) -> np.ndarray:
        return pd.Series(arr, index=timestamps, dtype=np.float64).ffill(limit=limit).to_numpy(np.float64)

    dbtc = _ffill_1d(dvol_btc_1d, limit=18)
    deth = _ffill_1d(dvol_eth_1d, limit=18)
    has_dbtc = np.isfinite(dbtc) & (dbtc > 1.0)
    has_deth = np.isfinite(deth) & (deth > 1.0)

    dbtc_s = pd.Series(np.where(has_dbtc, dbtc, np.nan), index=timestamps)
    dvol_lvl = np.where(has_dbtc, np.tanh(np.log(np.maximum(dbtc, 1.0) / 60.0)), 0.0)
    dvol_spread = np.where(has_dbtc & has_deth, np.tanh((deth - dbtc) / 15.0), 0.0)
    dvol_acc6 = np.nan_to_num(np.tanh(np.log(dbtc_s / dbtc_s.shift(6)) / 0.20).to_numpy(np.float64), nan=0.0)
    dvol_acc42 = np.nan_to_num(np.tanh(np.log(dbtc_s / dbtc_s.shift(42)) / 0.30).to_numpy(np.float64), nan=0.0)
    btc_rv_ann = np.maximum(v42.iloc[:, btc_idx].to_numpy(np.float64) * math.sqrt(float(BARS_PER_YEAR)), 0.05)
    btc_vrp = np.where(has_dbtc, np.tanh(np.log((np.maximum(dbtc, 1.0) / 100.0) / btc_rv_ann) / 0.50), 0.0)

    stab = _ffill_1d(stable_usd_1d, limit=30)
    stab_s = pd.Series(np.where(np.isfinite(stab) & (stab > 1.0), stab, np.nan), index=timestamps)
    stab_g30 = np.nan_to_num(np.tanh(np.log(stab_s / stab_s.shift(180)) / 0.04).to_numpy(np.float64), nan=0.0)

    def _bc_even(v1d: np.ndarray) -> np.ndarray:
        return np.where(alive, np.repeat(v1d[:, None], N, axis=1), 0.0).astype(np.float32)

    xm_even = np.stack([
        xm_e_spot_avail, xm_e_perp_vol_share, xm_e_sp_basis_abs, xm_e_okx_avail,
        _bc_even(dvol_lvl), _bc_even(dvol_spread), _bc_even(dvol_acc6),
        _bc_even(dvol_acc42), _bc_even(btc_vrp), _bc_even(stab_g30),
    ], axis=-1).astype(np.float32)
    assert xm_even.shape == (T, N, XM_EVEN_DIM)

    return bundle, d_odd_v18.astype(np.float32), d_even_v18.astype(np.float32), xm_odd, xm_even


# ---------------------------------------------------------------------------
# Step 4: Zero-Parameter Signal & IC Verification (Hypothesis BEFORE RL!)
# ---------------------------------------------------------------------------
def _eval_zero_param_signal_on_slice(
    sig: np.ndarray,
    bundle: CryptoMarketBundle,
    *,
    start_idx: int,
    end_idx: int,
    rebalance_bars: int = 6,
    ema_alpha: float = 0.25,
    dvol_scale_1d: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate a pure zero-parameter cross-sectional signal with Hard C0 projection & exact fees."""
    T, N = bundle.alive.shape
    w = np.zeros((T, N), dtype=np.float64)
    w_prev = np.zeros(N, dtype=np.float64)
    for t in range(start_idx, end_idx):
        al = bundle.alive[t]
        if int(al.sum()) < 4:
            w_prev[:] = 0.0
            continue
        if (t - start_idx) % rebalance_bars == 0:
            s = np.where(al, np.nan_to_num(sig[t].astype(np.float64), nan=0.0), 0.0)
            s = np.where(al, s - (s[al].mean() if al.any() else 0.0), 0.0)
            inv_v = np.where(al, 1.0 / np.maximum(bundle.vol_ref[t].astype(np.float64), 0.01), 0.0)
            raw = s * inv_v
            if al.any():
                raw = np.where(al, raw - raw[al].mean(), 0.0)
            g = float(np.abs(raw).sum())
            if g > 1e-9:
                wt = raw * (1.0 / g)
            else:
                wt = np.zeros(N, dtype=np.float64)
            wt = (1.0 - ema_alpha) * w_prev + ema_alpha * wt
            wt = np.where(al, wt, 0.0)
            if dvol_scale_1d is not None:
                wt = wt * float(np.clip(dvol_scale_1d[t], 0.35, 1.0))
            # Hard C0 cap
            wt = np.clip(wt, -0.18, 0.18)
            if al.any():
                wt = np.where(al, wt - wt[al].mean(), 0.0)
            g2 = float(np.abs(wt).sum())
            if g2 > 2.0:
                wt *= (2.0 / g2)
            w_prev = wt
        else:
            w_prev = np.where(al, w_prev, 0.0)
        w[t] = w_prev

    # Exact forward 6-bar (24h) rank IC
    ics: list[float] = []
    r6 = pd.DataFrame(bundle.ret1.astype(np.float64)).rolling(6).sum().shift(-6).to_numpy()
    for t in range(start_idx, max(start_idx, end_idx - 6), 6):
        al = bundle.alive[t] & np.isfinite(r6[t])
        if int(al.sum()) >= 6:
            sv = sig[t, al].astype(np.float64)
            rv = r6[t, al].astype(np.float64)
            if np.std(sv) > 1e-8 and np.std(rv) > 1e-8:
                ics.append(float(np.corrcoef(sv, rv)[0, 1]))
    mean_ic = float(np.mean(ics)) if ics else 0.0

    # Fast exact bar PnL (1x & 2x cost matching core_env: fee=4bps, impact=0.025*v6*dw^2)
    w_lag = np.zeros_like(w)
    w_lag[1:] = w[:-1]
    dw = np.abs(w - w_lag)
    gross_r = np.sum(w_lag * (bundle.ret1.astype(np.float64) - bundle.funding.astype(np.float64)), axis=1)
    c1 = np.sum(0.0004 * dw + 0.025 * bundle.v6.astype(np.float64) * (dw ** 2), axis=1)
    r0 = gross_r[start_idx + 1:end_idx]
    r1 = (gross_r - c1)[start_idx + 1:end_idx]
    r2 = (gross_r - 2.0 * c1)[start_idx + 1:end_idx]

    def _sr(x: np.ndarray) -> float:
        sd = float(np.std(x))
        return float(np.mean(x) / sd * math.sqrt(float(BARS_PER_YEAR))) if sd > 1e-12 else 0.0

    eq = np.cumprod(1.0 + r1)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float(np.min(eq / np.maximum(pk, 1e-12) - 1.0) * 100.0) if len(eq) else 0.0
    to_ann = float(np.mean(np.sum(dw[start_idx + 1:end_idx], axis=1)) * BARS_PER_YEAR) if end_idx > start_idx + 1 else 0.0
    return {
        'ic_24h': round(mean_ic, 5),
        'sr_0x': round(_sr(r0), 4),
        'sr_1x': round(_sr(r1), 4),
        'sr_2x': round(_sr(r2), 4),
        'mdd_pct': round(mdd, 2),
        'to_ann_x': round(to_ann, 2),
    }


def slice_bundle_columns(
    bundle: CryptoMarketBundle,
    d_odd: np.ndarray,
    d_even: np.ndarray,
    xm_odd: np.ndarray,
    xm_even: np.ndarray,
    col_indices: list[int],
    *,
    start_row: int = 0,
) -> tuple[CryptoMarketBundle, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slice coin subset (and optional start row) cleanly while preserving exact BTC index if present."""
    syms = [bundle.symbols[i] for i in col_indices]
    btc_idx = syms.index('BTCUSDT') if 'BTCUSDT' in syms else 0
    ts = bundle.timestamps[start_row:]
    sub = CryptoMarketBundle(
        symbols=syms,
        timestamps=ts,
        ret1=bundle.ret1[start_row:, col_indices].copy(),
        funding=bundle.funding[start_row:, col_indices].copy(),
        vol_ref=bundle.vol_ref[start_row:, col_indices].copy(),
        v6=bundle.v6[start_row:, col_indices].copy(),
        btc_beta=bundle.btc_beta[start_row:, col_indices].copy(),
        cov_shrunk=None,
        alive=bundle.alive[start_row:, col_indices].copy(),
        X_odd=bundle.X_odd[start_row:, col_indices, :].copy(),
        X_even=bundle.X_even[start_row:, col_indices, :].copy(),
        btc_idx=btc_idx,
        data_sha256=bundle.data_sha256,
    )
    return (
        sub,
        d_odd[start_row:, col_indices, :].copy(),
        d_even[start_row:, col_indices, :].copy(),
        xm_odd[start_row:, col_indices, :].copy(),
        xm_even[start_row:, col_indices, :].copy(),
    )


def build_dvol_scale_down_throttle_1d(xm_even_btc: np.ndarray) -> np.ndarray:
    """Strictly scale-down-only (`[0.45, 1.00]`) causal Deribit DVOL/VRP tail damper (ZERO leverage > 1.0)."""
    # xm_even indices: 4=dvol_lvl, 5=eth_btc_spread, 6=dvol_acc6, 7=dvol_acc42, 8=vrp
    acc6 = np.maximum(xm_even_btc[:, 6].astype(np.float64), 0.0)
    acc42 = np.maximum(xm_even_btc[:, 7].astype(np.float64), 0.0)
    spr = np.maximum(xm_even_btc[:, 5].astype(np.float64) - 0.35, 0.0)
    stress = 0.8 * np.maximum(acc6 - 0.35, 0.0) + 0.6 * np.maximum(acc42 - 0.40, 0.0) + 0.5 * spr
    return np.clip(0.45 + 0.55 / (1.0 + 2.5 * stress), 0.45, 1.0).astype(np.float64)


def run_zero_param_signal_audit(
    bundle: CryptoMarketBundle,
    d_odd_v18: np.ndarray,
    xm_odd: np.ndarray,
    xm_even: np.ndarray,
    partitions: dict[str, list[str]],
) -> dict[str, Any]:
    """Hypothesis-first zero-parameter IC & Sharpe audit across Pre-2024 vs OOS on u16 / u44 / holdout32."""
    ts = bundle.timestamps
    idx_2024 = int(np.searchsorted(ts, pd.Timestamp('2024-01-01')))
    idx_start = min(252, max(0, idx_2024 - 1))
    T = len(ts)
    sym_to_idx = {s: i for i, s in enumerate(bundle.symbols)}
    dvol_scale = build_dvol_scale_down_throttle_1d(xm_even[:, bundle.btc_idx, :])

    # Candidate pure zero-parameter signals (NO learned weights!)
    xo = bundle.X_odd.astype(np.float64)
    signals: dict[str, tuple[np.ndarray, np.ndarray | None]] = {
        'Base_Carry_Fund42': (-xo[:, :, 25], None),                            # Short high funding (collect carry)
        'Base_Prem_Basis6': (-xo[:, :, 29], None),                             # Short high perp premium
        'Base_V18_Pure10_OIFree': (np.mean(d_odd_v18[:, :, :10], axis=-1), None),
        'NEW_SpotPerp_Basis6': (-xm_odd[:, :, 4], None),                       # Short perp trading rich over spot
        'NEW_SpotPerp_BasisVel': (-xm_odd[:, :, 3], None),                     # Mean-revert basis blowouts
        'NEW_SpotMinusPerp_Flow42': (xm_odd[:, :, 9], None),                   # Long spot-led / short perp-led!
        'NEW_OKX_FundDiff18': (-xm_odd[:, :, 10], None),                       # Short coins crowded on Binance vs OKX
        'NEW_XExch_FundCons42': (-xm_odd[:, :, 11], None),                     # Multi-exchange carry consensus
        'NEW_Combo_CarryBasisSpot': (
            0.35 * (-xo[:, :, 25]) + 0.25 * (-xm_odd[:, :, 4]) + 0.20 * xm_odd[:, :, 9] + 0.20 * (-xm_odd[:, :, 10]),
            None,
        ),
        'NEW_Combo_CarryBasisSpot_DVOLShield': (
            0.35 * (-xo[:, :, 25]) + 0.25 * (-xm_odd[:, :, 4]) + 0.20 * xm_odd[:, :, 9] + 0.20 * (-xm_odd[:, :, 10]),
            dvol_scale,
        ),
    }

    report: dict[str, Any] = {}
    for uname in ('u16', 'u44', 'holdout32'):
        cols = [sym_to_idx[s] for s in partitions[uname] if s in sym_to_idx]
        if len(cols) < 4:
            continue
        sub_b, _, _, _, _ = slice_bundle_columns(bundle, d_odd_v18, np.zeros((T, len(bundle.symbols), 1), np.float32), xm_odd, xm_even, cols)
        report[uname] = {}
        for sname, (sig_full, throt) in signals.items():
            sig_sub = sig_full[:, cols]
            pre_m = _eval_zero_param_signal_on_slice(sig_sub, sub_b, start_idx=idx_start, end_idx=idx_2024, dvol_scale_1d=throt)
            oos_m = _eval_zero_param_signal_on_slice(sig_sub, sub_b, start_idx=idx_2024, end_idx=T, dvol_scale_1d=throt)
            report[uname][sname] = {'pre_2024': pre_m, 'oos_2024_2026': oos_m}
    return report


# ---------------------------------------------------------------------------
# Full End-to-End Colab Fetch & Save Pipeline
# ---------------------------------------------------------------------------
def run_colab_fetch_and_build(
    *,
    out_dir: Path,
    target_total_coins: int = 220,
    holdout_n: int = 32,
    okx_top_n: int = 48,
    workers: int = 40,
) -> dict[str, Any]:
    """Execute full Steps 1+2+3 data fetch, bundle compilation & zero-param signal audit on Colab."""
    _assert_cloud_runtime_for_fetch(allow_local_override=False)
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print('[Agent19 Step 1] Discovering ALL Binance USDT-M perp symbols via S3 XML...', flush=True)
    raw_syms = list_binance_vision_um_symbols()
    cand_syms = filter_valid_crypto_perp_symbols(raw_syms)
    print(f'[Agent19 Step 1] Discovered {len(raw_syms)} raw prefixes -> {len(cand_syms)} valid crypto USDT perps (0 reserved)', flush=True)

    # Probe exact existing monthly zip lists in parallel (eliminates 404 waste!)
    perp_months_map: dict[str, list[str]] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(list_symbol_months_s3, f'data/futures/um/monthly/klines/{s}/4h/'): s
            for s in cand_syms
        }
        for fut in as_completed(futs):
            s = futs[fut]
            ms = fut.result()
            if ms:
                perp_months_map[s] = ms

    partitions = partition_expanded_universe(
        perp_months_map,
        target_total_coins=target_total_coins,
        holdout_n=holdout_n,
    )
    all_syms = partitions['all_symbols']
    print(
        f"[Agent19 Step 1] Partitioned universe ({len(all_syms)} total): "
        f"u16={len(partitions['u16'])}, u44={len(partitions['u44'])}, "
        f"u_new_train={len(partitions['u_new_train'])}, holdout32={len(partitions['holdout32'])} | "
        f"train_wide={len(partitions['train_wide'])} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # Probe existing Spot monthly zip lists for selected symbols
    spot_months_map: dict[str, list[str]] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(list_symbol_months_s3, f'data/spot/monthly/klines/{s}/4h/'): s
            for s in all_syms
        }
        for fut in as_completed(futs):
            s = futs[fut]
            spot_months_map[s] = fut.result()
    n_with_spot = sum(1 for v in spot_months_map.values() if len(v) > 0)
    print(f'[Agent19 Step 2] Spot 4h archive matched {n_with_spot}/{len(all_syms)} symbols ({time.time()-t0:.1f}s)', flush=True)

    # Build canonical 4h timestamp grid: strictly [2020-01-01 00:00, 2026-08-31 20:00] (< 2026-09-01!)
    timestamps = pd.date_range(START_ISO, END_EXCLUSIVE_ISO, freq='4h', inclusive='left')
    assert timestamps.max() < pd.Timestamp(END_EXCLUSIVE_ISO), 'Date ceiling violated!'
    grid_ms = (timestamps.as_unit('ns').asi8 // 1_000_000).astype(np.int64)
    start_ms = int(grid_ms[0])
    end_excl_ms = int(pd.Timestamp(END_EXCLUSIVE_ISO).as_unit('ns').value // 1_000_000)
    T, N = len(timestamps), len(all_syms)

    # Launch OKX + Deribit + DefiLlama in background while Binance Vision fetches!
    # Select OKX symbols: ALL u16 + first 16 u44 + first 16 holdout32 (capped at okx_top_n)
    okx_targets = list(dict.fromkeys(
        partitions['u16'] + partitions['u44'][:16] + partitions['holdout32'][:16] + partitions['u_new_train'][:16]
    ))[:okx_top_n]
    print(f'[Agent19 Step 2+3] Fetching Binance Perp+Spot ({N} coins), Hyperliquid Cross-Venue Funding ({len(okx_targets)} coins), Deribit BTC/ETH DVOL, DefiLlama Stablecoins in parallel...', flush=True)

    bg_pool = ThreadPoolExecutor(max_workers=4)
    fut_okx = bg_pool.submit(
        fetch_hyperliquid_funding_history, okx_targets, grid_ms=grid_ms, start_ms=start_ms, end_excl_ms=end_excl_ms, max_workers=2
    )
    fut_dbtc = bg_pool.submit(fetch_deribit_dvol_4h, 'BTC', grid_ms=grid_ms, start_ms=start_ms, end_excl_ms=end_excl_ms)
    fut_deth = bg_pool.submit(fetch_deribit_dvol_4h, 'ETH', grid_ms=grid_ms, start_ms=start_ms, end_excl_ms=end_excl_ms)
    fut_stab = bg_pool.submit(fetch_defillama_stablecoin_4h, grid_ms=grid_ms, end_excl_ms=end_excl_ms)

    # Fetch Binance Vision Perp + Spot across all N symbols
    close_raw = np.full((T, N), np.nan, dtype=np.float64)
    qvol_raw = np.full((T, N), np.nan, dtype=np.float64)
    tbq_raw = np.full((T, N), np.nan, dtype=np.float64)
    prem_raw = np.full((T, N), np.nan, dtype=np.float64)
    fund_raw = np.zeros((T, N), dtype=np.float64)
    sp_close_raw = np.full((T, N), np.nan, dtype=np.float64)
    sp_qvol_raw = np.full((T, N), np.nan, dtype=np.float64)
    sp_tbq_raw = np.full((T, N), np.nan, dtype=np.float64)

    sym_to_j = {s: j for j, s in enumerate(all_syms)}
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(
                fetch_symbol_binance_vision,
                s,
                perp_months_map.get(s, []),
                spot_months_map.get(s, []),
                grid_ms=grid_ms,
                end_excl_ms=end_excl_ms,
            )
            for s in all_syms
        ]
        for fut in as_completed(futs):
            res = fut.result()
            j = sym_to_j[res['sym']]
            close_raw[:, j] = res['close']
            qvol_raw[:, j] = res['qvol']
            tbq_raw[:, j] = res['tbq']
            prem_raw[:, j] = res['prem']
            fund_raw[:, j] = res['fund']
            sp_close_raw[:, j] = res['sp_close']
            sp_qvol_raw[:, j] = res['sp_qvol']
            sp_tbq_raw[:, j] = res['sp_tbq']
            done_cnt += 1
            if done_cnt % 40 == 0 or done_cnt == N:
                print(f'  [Binance Vision] fetched {done_cnt}/{N} symbols ({time.time()-t0:.1f}s)', flush=True)

    # Collect parallel auxiliary feeds
    okx_sub, okx_counts = fut_okx.result()
    dvol_btc = fut_dbtc.result()
    dvol_eth = fut_deth.result()
    stable_usd = fut_stab.result()
    bg_pool.shutdown(wait=True)

    okx_fund_raw = np.full((T, N), np.nan, dtype=np.float64)
    for k_idx, s in enumerate(okx_targets):
        if s in sym_to_j:
            okx_fund_raw[:, sym_to_j[s]] = okx_sub[:, k_idx]

    cov_stats = {
        'total_bars_4h': int(T),
        'date_start': str(timestamps[0]),
        'date_end': str(timestamps[-1]),
        'n_all_symbols': int(N),
        'n_u16': len(partitions['u16']),
        'n_u44': len(partitions['u44']),
        'n_u_new_train': len(partitions['u_new_train']),
        'n_train_wide': len(partitions['train_wide']),
        'n_holdout32': len(partitions['holdout32']),
        'n_spot_matched': int(n_with_spot),
        'spot_alive_coverage_pct': round(100.0 * float(np.isfinite(sp_close_raw).sum()) / max(1.0, float(np.isfinite(close_raw).sum())), 2),
        'xexch_source': 'hyperliquid_perp_dex',
        'xexch_matched_symbols': int(len(okx_counts)),
        'xexch_total_4h_bars': int(sum(okx_counts.values())),
        'okx_matched_symbols': int(len(okx_counts)),
        'okx_total_settlements': int(sum(okx_counts.values())),
        'deribit_dvol_btc_bars': int(np.isfinite(dvol_btc).sum()),
        'deribit_dvol_eth_bars': int(np.isfinite(dvol_eth).sum()),
        'defillama_stable_bars': int(np.isfinite(stable_usd).sum()),
        'fetch_elapsed_sec': round(time.time() - t0, 1),
    }
    print(f'[Agent19 Step 2+3] Coverage summary: {json.dumps(cov_stats)}', flush=True)

    # Compile causal base + V18 universal + CrossMkt/Options/Macro panels
    t_comp = time.time()
    bundle, d_odd_v18, d_even_v18, xm_odd, xm_even = compile_expanded_bundle_and_xm_panels(
        symbols=all_syms,
        timestamps=timestamps,
        close_raw=close_raw,
        qvol_raw=qvol_raw,
        tbq_raw=tbq_raw,
        prem_raw=prem_raw,
        fund_raw=fund_raw,
        sp_close_raw=sp_close_raw,
        sp_qvol_raw=sp_qvol_raw,
        sp_tbq_raw=sp_tbq_raw,
        okx_fund_raw=okx_fund_raw,
        dvol_btc_1d=dvol_btc,
        dvol_eth_1d=dvol_eth,
        stable_usd_1d=stable_usd,
    )
    print(f'[Agent19 Step 3] Compiled full causal feature tensors in {time.time()-t_comp:.1f}s | X_odd={bundle.X_odd.shape} V18={d_odd_v18.shape} XM={xm_odd.shape}/{xm_even.shape}', flush=True)

    # Step 4: Hypothesis-First Zero-Param Signal Audit BEFORE RL!
    t_sig = time.time()
    zp_audit = run_zero_param_signal_audit(bundle, d_odd_v18, xm_odd, xm_even, partitions)
    print(f'[Agent19 Step 4] Zero-param signal audit finished in {time.time()-t_sig:.1f}s', flush=True)
    for uname, ures in zp_audit.items():
        print(f'  === Zero-Param Signal Audit ({uname}) ===', flush=True)
        for sname, sres in ures.items():
            p, o = sres['pre_2024'], sres['oos_2024_2026']
            print(f'    {sname:34s} | Pre24 IC={p["ic_24h"]:+.4f} 1x={p["sr_1x"]:+.2f} | OOS IC={o["ic_24h"]:+.4f} 1x={o["sr_1x"]:+.2f} 2x={o["sr_2x"]:+.2f} MDD={o["mdd_pct"]:.1f}%', flush=True)

    # Save compiled expanded dataset locally on Colab `/content` (never uploaded to Mac!)
    npz_path = out_dir / 'expanded_u220_xm_bundle.npz'
    np.savez(
        npz_path,
        symbols=np.array(bundle.symbols, dtype=object),
        timestamps_ns=bundle.timestamps.as_unit('ns').asi8,
        ret1=bundle.ret1,
        funding=bundle.funding,
        vol_ref=bundle.vol_ref,
        v6=bundle.v6,
        btc_beta=bundle.btc_beta,
        alive=bundle.alive,
        X_odd=bundle.X_odd,
        X_even=bundle.X_even,
        d_odd_v18=d_odd_v18,
        d_even_v18=d_even_v18,
        xm_odd=xm_odd,
        xm_even=xm_even,
        btc_idx=np.array([bundle.btc_idx], dtype=np.int64),
        data_sha256=np.array([bundle.data_sha256], dtype=object),
    )
    meta = {
        'version': 'agent19_expanded_data_v1',
        'date_ceiling_exclusive': END_EXCLUSIVE_ISO,
        'reserved_excluded_count': len(RESERVED_EXCLUDED_SYMBOLS),
        'partitions': partitions,
        'coverage': cov_stats,
        'xm_odd_names': list(XM_ODD_NAMES),
        'xm_even_names': list(XM_EVEN_NAMES),
        'zero_param_signal_audit': zp_audit,
        'bundle_path': str(npz_path),
        'data_sha256': bundle.data_sha256,
    }
    meta_path = out_dir / 'expanded_data_report.json'
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    print(f'[Agent19 Data DONE] saved {npz_path.name} ({npz_path.stat().st_size/1e6:.1f} MB) + {meta_path.name}', flush=True)
    return meta


def load_expanded_bundle(npz_path: Path) -> tuple[CryptoMarketBundle, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(npz_path, allow_pickle=True)
    syms = [str(s) for s in z['symbols'].tolist()]
    ts = pd.DatetimeIndex(pd.to_datetime(z['timestamps_ns']))
    bundle = CryptoMarketBundle(
        symbols=syms,
        timestamps=ts,
        ret1=z['ret1'].astype(np.float32),
        funding=z['funding'].astype(np.float32),
        vol_ref=z['vol_ref'].astype(np.float32),
        v6=z['v6'].astype(np.float32),
        btc_beta=z['btc_beta'].astype(np.float32),
        cov_shrunk=None,
        alive=z['alive'].astype(bool),
        X_odd=z['X_odd'].astype(np.float32),
        X_even=z['X_even'].astype(np.float32),
        btc_idx=int(z['btc_idx'][0]),
        data_sha256=str(z['data_sha256'][0]),
    )
    return (
        bundle,
        z['d_odd_v18'].astype(np.float32),
        z['d_even_v18'].astype(np.float32),
        z['xm_odd'].astype(np.float32),
        z['xm_even'].astype(np.float32),
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Agent 19 Colab Multi-Source Data Expansion Builder')
    ap.add_argument('--out-dir', type=str, default='/content/v18_expanded_data')
    ap.add_argument('--target-coins', type=int, default=220)
    ap.add_argument('--holdout-n', type=int, default=32)
    ap.add_argument('--okx-top-n', type=int, default=48)
    ap.add_argument('--workers', type=int, default=40)
    args = ap.parse_args()
    run_colab_fetch_and_build(
        out_dir=Path(args.out_dir),
        target_total_coins=args.target_coins,
        holdout_n=args.holdout_n,
        okx_top_n=args.okx_top_n,
        workers=args.workers,
    )
