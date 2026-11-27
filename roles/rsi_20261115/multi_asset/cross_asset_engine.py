"""GPU-Accelerated Multi-Asset Cross-Sectional Strategy Engine (Futures, US Equities, Sector ETFs).

Transfers the strictly-causal RSI institutional architecture (Gen 6-19) across three traditional
asset classes using real historical daily market data (Yahoo Finance public chart API):
  1. Global Continuous Futures (22 CME/ICE contracts: Equity Index, Metals, Energy, Ags, Rates, FX)
  2. US Large-Cap Equities (36 liquid S&P 500 leaders spanning all 10 GICS sectors)
  3. Global Macro & Sector ETFs (20 liquid cross-asset & US sector ETFs)

Design invariants (zero lookahead):
  - All 18 cross-sectional features at bar t depend strictly on prices <= t.
  - Annual expanding walk-forward refits (2019..2026 OOS) enforce a 20-trading-day purge gap
    between training/validation labels and the test fold start.
  - Portfolio returns use strict 1-bar implementation lag: portfolio weights decided after bar t-1
    close earn the close-to-close return of bar t, minus realistic one-way transaction cost * |dw|.
  - Combines GPU-trained CausalCrossTimeMixer + CausalRidge + Structured Momentum/Reversion Factor
    via No-Reinflate portfolio-space blending, Causal DD/Corr risk throttling, and either True
    Dollar-Neutral or Continuous Trend Neutralization.
"""
from __future__ import annotations

import copy
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from roles.rsi_20261115 import ROOT, RSI_DIR
from roles.rsi_20261115.causal_data import atomic_json_write
from roles.rsi_20261115.models_rsi import (
    CausalCrossTimeMixer,
    _select_device,
    causal_ewma_3d,
    listnet_loss,
    portfolio_weights,
    xs_bins,
)

UNIVERSES: dict[str, dict] = {
    'global_futures': {
        'label': '全球主流期货横截面 (22 品种: 股指/金属/能源/农产品/国债/外汇)',
        'benchmark': 'ES=F',
        'cost_bps_1x': 3.0,
        'target_vol': 0.08,
        'max_gross': 2.5,
        'q': 0.30,
        'symbols': [
            # Equity indices
            'ES=F', 'NQ=F', 'YM=F', 'RTY=F',
            # Metals
            'GC=F', 'SI=F', 'HG=F', 'PL=F',
            # Energy
            'CL=F', 'NG=F', 'RB=F', 'HO=F',
            # Agriculture
            'ZC=F', 'ZS=F', 'ZW=F', 'KC=F', 'SB=F',
            # Rates & FX
            'ZN=F', 'ZB=F', '6E=F', '6J=F', '6B=F',
        ],
        'sectors': {
            'ES=F': 'Equity', 'NQ=F': 'Equity', 'YM=F': 'Equity', 'RTY=F': 'Equity',
            'GC=F': 'Metals', 'SI=F': 'Metals', 'HG=F': 'Metals', 'PL=F': 'Metals',
            'CL=F': 'Energy', 'NG=F': 'Energy', 'RB=F': 'Energy', 'HO=F': 'Energy',
            'ZC=F': 'Agri', 'ZS=F': 'Agri', 'ZW=F': 'Agri', 'KC=F': 'Agri', 'SB=F': 'Agri',
            'ZN=F': 'Rates', 'ZB=F': 'Rates', '6E=F': 'FX', '6J=F': 'FX', '6B=F': 'FX',
        },
    },
    'us_equities': {
        'label': '美股大盘龙头横截面 (36 只 S&P 500 跨 10 行业龙头)',
        'benchmark': 'SPY',
        'cost_bps_1x': 5.0,
        'target_vol': 0.08,
        'max_gross': 2.5,
        'q': 0.25,
        'symbols': [
            # Tech & Semis
            'AAPL', 'MSFT', 'NVDA', 'GOOGL', 'AMZN', 'META', 'AVGO', 'AMD', 'ORCL', 'CRM',
            # Financials
            'JPM', 'BAC', 'GS', 'MS', 'BLK', 'V',
            # Healthcare
            'LLY', 'UNH', 'JNJ', 'ABBV', 'MRK', 'TMO',
            # Energy & Industrials & Materials
            'XOM', 'CVX', 'CAT', 'GE', 'HON', 'UNP', 'LIN',
            # Consumer & Utilities
            'WMT', 'COST', 'HD', 'MCD', 'PG', 'KO', 'NEE',
        ],
    },
    'global_etfs': {
        'label': '全球多资产与美股行业 ETF 横截面 (20 只高流动性 ETF)',
        'benchmark': 'SPY',
        'cost_bps_1x': 4.0,
        'target_vol': 0.08,
        'max_gross': 2.5,
        'q': 0.30,
        'symbols': [
            'SPY', 'QQQ', 'IWM', 'EFA', 'EEM',
            'TLT', 'IEF', 'HYG', 'GLD', 'SLV', 'USO',
            'XLK', 'XLF', 'XLE', 'XLV', 'XLI', 'XLP', 'XLU', 'XLY', 'XLB',
        ],
    },
}

HORIZON_MA = 5
SEQ_LEN_MA = 45
SEEDS_MA = (101, 202, 303)
PURGE_DAYS = 20


def _download_yahoo_ohlc(sym: str, range_str: str = '12y') -> pd.DataFrame | None:
    """Fetch daily adjusted close/high/low/volume from Yahoo Finance public chart API."""
    url = f'https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range={range_str}&interval=1d'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (compatible; QuantResearch/1.0)'})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = json.loads(resp.read().decode('utf-8'))
            res = payload['chart']['result'][0]
            ts = pd.to_datetime(res['timestamp'], unit='s', utc=True).tz_convert(None).normalize()
            q = res['indicators']['quote'][0]
            adj = res['indicators'].get('adjclose', [{}])[0].get('adjclose')
            raw_close = np.asarray(q['close'], dtype=float)
            close = np.asarray(adj, dtype=float) if adj is not None else raw_close
            # Scale high/low consistently with adjusted close ratio
            ratio = np.where((raw_close > 0) & np.isfinite(raw_close) & np.isfinite(close), close / raw_close, 1.0)
            high = np.asarray(q['high'], dtype=float) * ratio
            low = np.asarray(q['low'], dtype=float) * ratio
            df = pd.DataFrame({'close': close, 'high': high, 'low': low}, index=ts)
            df = df[~df.index.duplicated(keep='last')].sort_index()
            df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=['close'])
            df = df[df['close'] > 0]
            return df
        except Exception:
            time.sleep(0.4 * (attempt + 1))
    return None


def fetch_or_load_universe(name: str, cache_dir: Path, range_str: str = '12y') -> dict[str, pd.DataFrame]:
    """Download or load cached close/high/low panels for a cross-sectional universe."""
    cfg = UNIVERSES[name]
    cache_dir.mkdir(parents=True, exist_ok=True)
    close_p = cache_dir / f'{name}_close.csv'
    high_p = cache_dir / f'{name}_high.csv'
    low_p = cache_dir / f'{name}_low.csv'
    if close_p.is_file() and high_p.is_file() and low_p.is_file():
        return {
            'close': pd.read_csv(close_p, index_col=0, parse_dates=True),
            'high': pd.read_csv(high_p, index_col=0, parse_dates=True),
            'low': pd.read_csv(low_p, index_col=0, parse_dates=True),
        }

    # Reuse repo's local US ETF CSV if Yahoo is unreachable offline
    repo_etf = ROOT / 'results/paper_upgrade/external_data/us_etf_daily_close.csv'
    all_syms = list(dict.fromkeys(list(cfg['symbols']) + [cfg['benchmark']]))
    closes, highs, lows = {}, {}, {}
    for sym in all_syms:
        df = _download_yahoo_ohlc(sym, range_str=range_str)
        if df is not None and len(df) >= 800:
            closes[sym] = df['close']
            highs[sym] = df['high'].fillna(df['close'])
            lows[sym] = df['low'].fillna(df['close'])
        time.sleep(0.08)

    if len(closes) < 8 and name == 'global_etfs' and repo_etf.is_file():
        c_df = pd.read_csv(repo_etf, index_col=0, parse_dates=True)
        h_df = c_df.copy()
        l_df = c_df.copy()
    else:
        c_df = pd.DataFrame(closes).sort_index()
        h_df = pd.DataFrame(highs).reindex(c_df.index)
        l_df = pd.DataFrame(lows).reindex(c_df.index)
        # Forward fill single-holiday exchange misalignments up to 3 days (strictly causal)
        c_df = c_df.ffill(limit=3)
        h_df = h_df.ffill(limit=3).fillna(c_df)
        l_df = l_df.ffill(limit=3).fillna(c_df)
        # Require at least 60% of universe present on a date
        min_assets = max(6, int(0.60 * len(cfg['symbols'])))
        valid_dates = c_df[[s for s in cfg['symbols'] if s in c_df.columns]].notna().sum(axis=1) >= min_assets
        c_df = c_df.loc[valid_dates]
        h_df = h_df.loc[valid_dates]
        l_df = l_df.loc[valid_dates]

    c_df.to_csv(close_p)
    h_df.to_csv(high_p)
    l_df.to_csv(low_p)
    return {'close': c_df, 'high': h_df, 'low': l_df}


def _xs_rank(df: pd.DataFrame) -> np.ndarray:
    """Strictly cross-sectional percentile rank mapped to [-1, 1] per date."""
    r = df.rank(axis=1, pct=True).to_numpy(dtype=np.float32)
    return np.nan_to_num(2.0 * r - 1.0, nan=0.0).astype(np.float32)


def build_causal_features_and_targets(panel: dict[str, pd.DataFrame], symbols: list[str]) -> dict:
    """Build 18 strictly causal cross-sectional features [T, N, 18] + 5-day forward risk-adj targets [T, N, 5]."""
    syms = [s for s in symbols if s in panel['close'].columns]
    close = panel['close'][syms].astype(float)
    high = panel['high'][syms].astype(float)
    low = panel['low'][syms].astype(float)

    ret1 = close.pct_change().clip(-0.30, 0.30)
    log_c = np.log(close.clip(lower=1e-8))
    vol10 = ret1.rolling(10, min_periods=5).std().clip(lower=1e-4)
    vol20 = ret1.rolling(20, min_periods=10).std().clip(lower=1e-4)
    vol60 = ret1.rolling(60, min_periods=20).std().clip(lower=1e-4)
    down_ret = ret1.clip(upper=0.0)
    dvol20 = np.sqrt((down_ret * down_ret).rolling(20, min_periods=10).mean()).clip(lower=1e-4)

    # Multi-horizon risk-adjusted momentum & trend quality (all strictly <= t)
    mom5 = (log_c - log_c.shift(5)) / (vol20 * math.sqrt(5.0))
    mom10 = (log_c - log_c.shift(10)) / (vol20 * math.sqrt(10.0))
    mom21 = (log_c - log_c.shift(21)) / (vol20 * math.sqrt(21.0))
    mom63 = (log_c - log_c.shift(63)) / (vol60 * math.sqrt(63.0))
    mom126 = (log_c - log_c.shift(126)) / (vol60 * math.sqrt(126.0))
    mom252 = (log_c - log_c.shift(252)) / (vol60 * math.sqrt(252.0))
    # Intermediate momentum skipping last 5d (classic 12-1 / 6-1 skip-month)
    mom_skip = (log_c.shift(5) - log_c.shift(126)) / (vol60 * math.sqrt(121.0))

    # Short-term mean reversion
    rev1 = -(ret1 / vol20)
    rev3 = -((log_c - log_c.shift(3)) / (vol20 * math.sqrt(3.0)))
    # Volatility & range structure
    hl_rng = np.log((high / low.clip(lower=1e-8)).clip(lower=1.0)).rolling(10, min_periods=5).mean()
    vol_ratio = np.log(vol10 / vol60)
    low_vol = -vol20
    downside_ratio = -(dvol20 / vol20)
    # Trend / Breakout
    ma20 = close / close.rolling(20, min_periods=10).mean() - 1.0
    ma50 = close / close.rolling(50, min_periods=20).mean() - 1.0
    ma200 = close / close.rolling(200, min_periods=60).mean() - 1.0
    hi252 = close / close.rolling(252, min_periods=60).max() - 1.0
    # Risk-adjusted skewness proxy (Sharpe-like consistency of positive days)
    pos_frac21 = (ret1 > 0).astype(float).rolling(21, min_periods=10).mean()

    raw_feats = [
        mom5, mom10, mom21, mom63, mom126, mom252, mom_skip,
        rev1, rev3, hl_rng, vol_ratio, low_vol, downside_ratio,
        ma20, ma50, ma200, hi252, pos_frac21,
    ]
    X = np.stack([_xs_rank(f) for f in raw_feats], axis=-1)  # [T, N, 18]
    # Causal smoothed copy for linear/ridge stability
    X_sm = causal_ewma_3d(X, halflife=5.0)

    # Zero-ML Structured Factor Score (strictly causal):
    # 45% medium/long trend-mom + 25% skip-5d mom + 15% low-vol/downside quality + 15% short reversion
    struct_score = (
        0.15 * _xs_rank(mom21)
        + 0.20 * _xs_rank(mom63)
        + 0.20 * _xs_rank(mom126)
        + 0.15 * _xs_rank(mom_skip)
        + 0.10 * _xs_rank(hi252)
        + 0.10 * _xs_rank(low_vol)
        + 0.10 * _xs_rank(rev3)
    ).astype(np.float64)

    # Forward targets for training ONLY: Yz[t, i, h] = z-scored forward daily return at t+1+h / vol20[t]
    T, N = close.shape
    ret_np = ret1.to_numpy(dtype=np.float64)
    vol_np = vol20.to_numpy(dtype=np.float64)
    mask = np.isfinite(close.to_numpy(dtype=np.float64)) & np.isfinite(vol_np) & (vol_np > 1e-5)
    # Require >= 63 bars of history before valid
    mask[:65, :] = False

    yz = np.full((T, N, HORIZON_MA), np.nan, dtype=np.float32)
    for h in range(HORIZON_MA):
        # Forward return on bar t + 1 + h (strictly after decision bar t!)
        fwd = np.full((T, N), np.nan, dtype=np.float64)
        fwd[:T - 1 - h] = ret_np[1 + h:]
        scaled = np.clip(fwd / np.maximum(vol_np, 1e-4), -4.0, 4.0)
        # Cross-sectional demean per day for pure alpha training
        for t in range(T):
            ok = mask[t] & np.isfinite(scaled[t])
            if ok.sum() >= 6:
                v = scaled[t, ok]
                sd = float(np.std(v))
                if sd > 1e-6:
                    yz[t, ok, h] = ((v - float(np.mean(v))) / sd).astype(np.float32)

    return {
        'dates': close.index,
        'symbols': syms,
        'close': close.to_numpy(dtype=np.float64),
        'ret1': np.nan_to_num(ret_np, nan=0.0),
        'vol20': vol_np,
        'mask': mask,
        'X': X,
        'X_sm': X_sm,
        'struct': struct_score,
        'Yz': yz,
    }


def _train_walkforward_ridge_ma(data: dict, test_years: list[int], ridge_alpha: float = 200.0) -> np.ndarray:
    """Strictly causal expanding-window Ridge with 20-day purge gap."""
    dates = data['dates']
    X = data['X_sm']
    yz = data['Yz']
    mask = data['mask']
    T, N, F = X.shape
    preds = np.full((T, N), np.nan, dtype=np.float64)

    # Horizon-decayed target sum
    hw = np.power(0.80, np.arange(HORIZON_MA, dtype=np.float64))
    hw = hw / hw.sum()
    y_sum = np.sum(np.nan_to_num(yz, nan=0.0) * hw[None, None, :], axis=-1)
    y_ok = mask & np.isfinite(yz).all(axis=-1)

    for yr in test_years:
        test_idx = np.flatnonzero(dates.year == yr)
        if len(test_idx) == 0:
            continue
        tr_end = int(test_idx[0]) - PURGE_DAYS
        if tr_end < 260:
            continue
        tr_rows = np.arange(65, tr_end)
        xm = X[tr_rows][y_ok[tr_rows]]
        ym = y_sum[tr_rows][y_ok[tr_rows]]
        if len(ym) < 200:
            continue
        # Add intercept-free standardized L2 ridge
        xtx = xm.T @ xm + float(ridge_alpha) * np.eye(F, dtype=np.float64)
        xty = xm.T @ ym
        w = np.linalg.solve(xtx, xty)
        raw_p = np.einsum('tnf,f->tn', X[test_idx], w)
        preds[test_idx] = raw_p
    return preds


def _make_seq_batch(X: np.ndarray, rows: np.ndarray, seq_len: int) -> np.ndarray:
    """Build [B, N, L, F] causal sequences ending at each row in `rows`."""
    B = len(rows)
    N, F = X.shape[1], X.shape[2]
    out = np.zeros((B, N, seq_len, F), dtype=np.float32)
    for i, r in enumerate(rows):
        lo = max(0, r - seq_len + 1)
        seg = X[lo:r + 1]  # [L_eff, N, F]
        L_eff = seg.shape[0]
        out[i, :, seq_len - L_eff:, :] = np.transpose(seg, (1, 0, 2))
        if L_eff < seq_len:
            out[i, :, :seq_len - L_eff, :] = out[i, :, seq_len - L_eff:seq_len - L_eff + 1, :]
    return out


def _train_walkforward_gpu_ctm(
    data: dict,
    test_years: list[int],
    *,
    cost_rate: float,
    preferred_device: str = 'auto',
    max_epochs: int = 28,
    verbose: bool = True,
) -> tuple[np.ndarray, dict]:
    """Train multi-seed CausalCrossTimeMixer on CUDA/GPU across expanding annual folds."""
    device = _select_device(preferred_device)
    dates = data['dates']
    X = data['X']
    yz = data['Yz']
    mask = data['mask']
    T, N, F = X.shape
    hw = torch.tensor(np.power(0.80, np.arange(HORIZON_MA)), dtype=torch.float32, device=device)
    hw = hw * (HORIZON_MA / hw.sum())

    seed_preds = np.full((len(SEEDS_MA), T, N), np.nan, dtype=np.float64)
    t0 = time.perf_counter()

    def _build_blocks(rows: np.ndarray, blk_size: int = 64) -> list[dict]:
        blks = []
        for s in range(0, len(rows), blk_size):
            tg = rows[s:s + blk_size]
            if len(tg) < 8:
                continue
            x_t = torch.as_tensor(_make_seq_batch(X, tg, SEQ_LEN_MA), dtype=torch.float32, device=device)
            m_t = torch.as_tensor(mask[tg], dtype=torch.bool, device=device)
            y_np = yz[tg]
            y_t = torch.as_tensor(np.nan_to_num(y_np, nan=0.0), dtype=torch.float32, device=device)
            ok_t = torch.as_tensor(np.isfinite(y_np) & mask[tg, :, None], dtype=torch.bool, device=device)
            valid_h = mask[tg] & np.isfinite(y_np).all(axis=2)
            hw_np = hw.detach().cpu().numpy()
            sums = np.where(valid_h, (np.nan_to_num(y_np) * hw_np[None, None, :]).sum(axis=2), 0.0)
            bins = np.nan_to_num(xs_bins(sums, valid_h))
            blks.append({
                'x': x_t, 'm': m_t, 'y': y_t, 'ok': ok_t,
                'bins': torch.as_tensor(bins, dtype=torch.float32, device=device),
                'valid': torch.as_tensor(valid_h, dtype=torch.bool, device=device),
            })
        return blks

    def _loss(model: nn.Module, blk: dict) -> torch.Tensor:
        pred = model(blk['x'], blk['m'])
        diff = torch.where(blk['ok'], pred - blk['y'], torch.zeros_like(pred))
        mse = (diff * diff).sum() / blk['ok'].float().sum().clamp(min=1.0)
        score = (pred * hw).sum(dim=-1)
        w = portfolio_weights(score, blk['m'])
        dw = w[1:] - w[:-1]
        cost = float(cost_rate) * dw.abs().sum(dim=1).mean()
        rank = listnet_loss(score, blk['bins'], blk['valid'])
        smooth = (dw * dw).sum(dim=1).mean()
        return mse + 0.25 * rank + 80.0 * cost + 0.10 * smooth

    for yr in test_years:
        test_idx = np.flatnonzero(dates.year == yr)
        if len(test_idx) == 0:
            continue
        cutoff = int(test_idx[0]) - PURGE_DAYS
        if cutoff < 360:
            continue
        va_len = min(180, max(90, int((cutoff - 65) * 0.18)))
        tr_end = cutoff - va_len - PURGE_DAYS
        if tr_end < 180:
            continue
        tr_rows = np.arange(65, tr_end)
        va_rows = np.arange(tr_end + PURGE_DAYS, cutoff)
        tr_blks = _build_blocks(tr_rows)
        va_blks = _build_blocks(va_rows)
        if not tr_blks or not va_blks:
            continue

        x_te = torch.as_tensor(_make_seq_batch(X, test_idx, SEQ_LEN_MA), dtype=torch.float32, device=device)
        m_te = torch.as_tensor(mask[test_idx], dtype=torch.bool, device=device)

        for si, seed in enumerate(SEEDS_MA):
            torch.manual_seed(seed + yr)
            if device.type == 'cuda':
                torch.cuda.manual_seed_all(seed + yr)
            rng = np.random.default_rng(seed + yr)
            model = CausalCrossTimeMixer(F, seq_len=SEQ_LEN_MA, d_model=32, heads=4, dropout=0.25, horizon=HORIZON_MA).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1.5e-4)
            best_sd, best_va, bad = copy.deepcopy(model.state_dict()), float('inf'), 0
            for _ in range(max_epochs):
                model.train()
                for b_idx in rng.permutation(len(tr_blks)):
                    opt.zero_grad()
                    loss = _loss(model, tr_blks[b_idx])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                model.eval()
                with torch.no_grad():
                    v_loss = sum(float(_loss(model, b).item()) for b in va_blks) / len(va_blks)
                if v_loss < best_va - 1e-5:
                    best_va, best_sd, bad = v_loss, copy.deepcopy(model.state_dict()), 0
                else:
                    bad += 1
                    if bad >= 6:
                        break
            model.load_state_dict(best_sd)
            model.eval()
            with torch.no_grad():
                p = model(x_te, m_te)
                sc = (p * hw).sum(dim=-1).detach().cpu().numpy()
            seed_preds[si, test_idx] = sc
        if verbose:
            print(f'  [GPU-CTM] fold {yr} trained on {device} ({len(tr_rows)} tr / {len(va_rows)} va / {len(test_idx)} te)', flush=True)

    # Cross-sectionally z-score each seed before ensembling
    ens = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        ok = mask[t] & np.isfinite(seed_preds[:, t, :]).all(axis=0)
        if ok.sum() < 6:
            continue
        acc = np.zeros(ok.sum(), dtype=np.float64)
        for si in range(len(SEEDS_MA)):
            v = seed_preds[si, t, ok]
            sd = float(np.std(v))
            if sd > 1e-8:
                acc += (v - float(np.mean(v))) / sd
        ens[t, ok] = acc / len(SEEDS_MA)
    return ens, {'device': str(device), 'elapsed_sec': round(time.perf_counter() - t0, 2)}


def _ema_2d_causal(arr: np.ndarray, alpha: float) -> np.ndarray:
    """Strictly causal temporal EMA on [T, N] score matrix."""
    out = np.full_like(arr, np.nan, dtype=np.float64)
    prev = np.zeros(arr.shape[1], dtype=np.float64)
    init = np.zeros(arr.shape[1], dtype=bool)
    for t in range(arr.shape[0]):
        row = arr[t]
        ok = np.isfinite(row)
        cur = np.where(init, alpha * row + (1.0 - alpha) * prev, row)
        prev = np.where(ok, cur, prev)
        init = init | ok
        out[t] = np.where(ok, prev, np.nan)
    return out


def _score_to_sleeve_w(score_row: np.ndarray, vol_row: np.ndarray, q: float, dollar_neutral: bool) -> np.ndarray:
    """1/vol long-short cross-sectional sleeve weights (sum |w| = 1)."""
    n = len(score_row)
    w = np.zeros(n, dtype=np.float64)
    ok = np.isfinite(score_row) & np.isfinite(vol_row) & (vol_row > 1e-6)
    idx = np.flatnonzero(ok)
    if len(idx) < 6:
        return w
    k = max(2, int(round(len(idx) * q)))
    order = idx[np.argsort(score_row[idx])]
    sh, lg = order[:k], order[-k:]
    inv_v = 1.0 / vol_row
    w[lg] = inv_v[lg]
    w[sh] = -inv_v[sh]
    if dollar_neutral:
        # Equalize long and short dollar legs explicitly (true dollar-neutral!)
        lg_s = float(w[lg].sum())
        sh_s = float(-w[sh].sum())
        if lg_s > 1e-12:
            w[lg] /= (2.0 * lg_s)
        if sh_s > 1e-12:
            w[sh] /= (2.0 * sh_s)
    else:
        g = float(np.abs(w).sum())
        if g > 1e-12:
            w /= g
    return w


def simulate_multi_asset_portfolio(
    data: dict,
    bench_close: pd.Series,
    sleeves: dict[str, tuple[np.ndarray, float, float]],  # name -> (score_2d, weight_frac, ema_alpha)
    *,
    start_year: int = 2019,
    target_vol: float = 0.08,
    max_gross: float = 2.5,
    q: float = 0.30,
    band: float = 0.006,
    cost_bps_1x: float = 4.0,
    neutral_mode: str = 'dollar_neutral',  # 'dollar_neutral' or 'cont_trend_neutral'
    no_reinflate: bool = True,
    use_risk_throttle: bool = True,
) -> dict:
    """Strictly causal portfolio simulator transferring RSI Gen 8-18 risk controls."""
    dates = data['dates']
    ret1 = data['ret1']
    vol20 = data['vol20']
    T, N = ret1.shape
    smoothed = {k: (_ema_2d_causal(sc, a), wf) for k, (sc, wf, a) in sleeves.items()}

    # Benchmark continuous trend neutralization signal (strictly causal <= t)
    b_aligned = bench_close.reindex(dates).ffill().to_numpy(dtype=np.float64)
    b_ma50 = pd.Series(b_aligned).rolling(50, min_periods=20).mean().to_numpy(dtype=np.float64)
    b_ma20 = pd.Series(b_aligned).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float64)

    oos_mask = dates.year >= start_year
    oos_idx = np.flatnonzero(oos_mask)
    if len(oos_idx) < 60:
        raise ValueError(f'Not enough OOS bars from {start_year}')

    # Precompute daily target weights using strictly bar t info (executed on bar t+1!)
    w_hist = np.zeros((T, N), dtype=np.float64)
    eq_sim = 1.0
    peak_sim = 1.0
    prev_w = np.zeros(N, dtype=np.float64)
    net_list = []

    for t in range(max(65, int(oos_idx[0]) - 1), T):
        # 1. Update simulated causal equity up to bar t using prev_w decided at t-1
        bar_r = float(np.dot(prev_w, ret1[t]))
        eq_sim *= (1.0 + bar_r)
        peak_sim = max(peak_sim, eq_sim)
        dd_cur = eq_sim / max(peak_sim, 1e-8) - 1.0

        # 2. Compute continuous trend neutrality alpha_neut in [0, 1]
        if neutral_mode == 'dollar_neutral':
            alpha_neut = 1.0
        else:
            # Smooth continuous trend neutralization (Gen 10 cont_trend_neutral)
            if np.isfinite(b_ma50[t]) and np.isfinite(b_ma20[t]) and b_ma50[t] > 0:
                gap50 = b_aligned[t] / b_ma50[t] - 1.0
                gap20 = b_aligned[t] / b_ma20[t] - 1.0
                trend = 0.6 * gap50 + 0.4 * gap20
                # Bear (trend <= -0.02) -> 100% dollar-neutral; Strong bull (trend >= +0.05) -> 30% neutral
                alpha_neut = float(np.clip(1.0 - (trend + 0.02) / 0.10, 0.30, 1.0))
            else:
                alpha_neut = 1.0

        # 3. Combine sleeves in portfolio-weight space (with No-Reinflate conviction budgeting!)
        w_un = np.zeros(N, dtype=np.float64)
        w_dn = np.zeros(N, dtype=np.float64)
        tot_wf = 0.0
        for _, (sc_mat, wf) in smoothed.items():
            if not np.isfinite(sc_mat[t]).any():
                continue
            w_u = _score_to_sleeve_w(sc_mat[t], vol20[t], q=q, dollar_neutral=False)
            w_d = _score_to_sleeve_w(sc_mat[t], vol20[t], q=q, dollar_neutral=True)
            w_un += wf * w_u
            w_dn += wf * w_d
            tot_wf += wf
        if tot_wf > 1e-12:
            w_un /= tot_wf
            w_dn /= tot_wf
        w_raw = alpha_neut * w_dn + (1.0 - alpha_neut) * w_un
        if not no_reinflate:
            g_raw = float(np.abs(w_raw).sum())
            if g_raw > 1e-12:
                w_raw /= g_raw

        # 4. Causal covariance volatility targeting (60-day shrunk covariance)
        cov_win = ret1[max(0, t - 59):t + 1]
        if cov_win.shape[0] >= 25:
            cov = np.cov(cov_win, rowvar=False)
            diag = np.diag(np.diag(cov))
            cov_sh = 0.75 * cov + 0.25 * diag
            ex_ante_vol = math.sqrt(max(float(w_raw @ cov_sh @ w_raw), 1e-10) * 252.0)
        else:
            ex_ante_vol = 0.15

        eff_tvol = float(target_vol)
        if use_risk_throttle:
            # Causal DD throttle
            if dd_cur < -0.025:
                dd_scale = max(0.55, 1.0 + 4.0 * (dd_cur + 0.025))
                eff_tvol = min(eff_tvol, target_vol * dd_scale)
            # Causal cross-asset correlation spike throttle
            if cov_win.shape[0] >= 30:
                sd = np.std(cov_win, axis=0)
                ok_c = sd > 1e-6
                if ok_c.sum() >= 6:
                    cmat = np.corrcoef(cov_win[:, ok_c], rowvar=False)
                    iu = np.triu_indices(cmat.shape[0], k=1)
                    mean_corr = float(np.nanmean(cmat[iu]))
                    if mean_corr > 0.55:
                        eff_tvol = min(eff_tvol, target_vol * max(0.60, 1.0 - 0.8 * (mean_corr - 0.55)))

        scale = min(max_gross / max(float(np.abs(w_raw).sum()), 1e-6), eff_tvol / max(ex_ante_vol, 1e-4))
        w_tgt = w_raw * scale
        # Deadband turnover control
        dw = w_tgt - prev_w
        w_new = np.where(np.abs(dw) >= band, w_tgt, prev_w)
        # Re-enforce gross cap cleanly
        g_new = float(np.abs(w_new).sum())
        if g_new > max_gross:
            w_new *= (max_gross / g_new)
        w_hist[t] = w_new
        prev_w = w_new
        if t >= int(oos_idx[0]):
            net_list.append(float(np.sum(w_new)))

    # Strict 1-bar lag PnL calculation on OOS window
    oos_dates = dates[oos_idx]
    w_exec = w_hist[oos_idx - 1]
    w_prev = np.vstack([np.zeros((1, N)), w_exec[:-1]])
    gross_r = np.sum(w_exec * ret1[oos_idx], axis=1)
    to_daily = np.sum(np.abs(w_exec - w_prev), axis=1)

    def _stats(mult: float) -> dict:
        c_rate = (cost_bps_1x * 1e-4) * mult
        net_r = gross_r - c_rate * to_daily
        eq = np.cumprod(1.0 + net_r)
        n_days = len(net_r)
        tot_ret = float(eq[-1] - 1.0)
        ann_ret = float(eq[-1] ** (252.0 / max(n_days, 1)) - 1.0)
        ann_vol = float(np.std(net_r, ddof=1) * math.sqrt(252.0))
        sharpe = float((np.mean(net_r) / max(np.std(net_r, ddof=1), 1e-12)) * math.sqrt(252.0))
        dd = eq / np.maximum.accumulate(eq) - 1.0
        mdd = float(np.min(dd))
        calmar = float(ann_ret / abs(mdd)) if mdd < -1e-6 else 0.0
        ann_to = float(np.mean(to_daily) * 252.0)

        # Subwindows including 2022 bear market!
        sub_defs = [
            ('2019_2021', (oos_dates.year >= 2019) & (oos_dates.year <= 2021)),
            ('2022_Bear', oos_dates.year == 2022),
            ('2023_2024', (oos_dates.year >= 2023) & (oos_dates.year <= 2024)),
            ('2025_2026', oos_dates.year >= 2025),
        ]
        subs = {}
        for sname, smask in sub_defs:
            sr = net_r[smask]
            if len(sr) >= 20:
                subs[sname] = {
                    'sharpe': round(float((np.mean(sr) / max(np.std(sr, ddof=1), 1e-12)) * math.sqrt(252.0)), 3),
                    'ret_pct': round(float(np.prod(1.0 + sr) - 1.0) * 100.0, 2),
                }
        # Monthly win rate
        s_ret = pd.Series(net_r, index=oos_dates)
        mo = (1.0 + s_ret).resample('ME').prod() - 1.0
        win_mo = float((mo > 0).mean() * 100.0) if len(mo) else 0.0
        return {
            'sharpe': round(sharpe, 4),
            'annual_return_pct': round(ann_ret * 100.0, 2),
            'total_return_pct': round(tot_ret * 100.0, 2),
            'annual_vol_pct': round(ann_vol * 100.0, 2),
            'max_drawdown_pct': round(mdd * 100.0, 2),
            'calmar': round(calmar, 3),
            'annual_turnover_x': round(ann_to, 2),
            'mean_gross': round(float(np.mean(np.sum(np.abs(w_exec), axis=1))), 3),
            'mean_net': round(float(np.mean(net_list)), 4),
            'monthly_win_rate_pct': round(win_mo, 1),
            'subwindows': subs,
            'daily_returns': s_ret,
        }

    s1 = _stats(1.0)
    s2 = _stats(2.0)
    latest_w = {
        data['symbols'][i]: round(float(w_hist[-1, i]), 5)
        for i in range(N) if abs(float(w_hist[-1, i])) > 1e-4
    }
    return {
        'cost1': {k: v for k, v in s1.items() if k != 'daily_returns'},
        'cost2': {k: v for k, v in s2.items() if k != 'daily_returns'},
        'daily_returns_1x': s1['daily_returns'],
        'latest_weights': latest_w,
        'latest_date': str(dates[-1].date()),
    }


def run_all_multi_asset(
    *,
    preferred_device: str = 'auto',
    out_dir: Path | None = None,
    cache_dir: Path | None = None,
    start_year: int = 2019,
    max_epochs: int = 28,
) -> dict:
    """Run full GPU walk-forward training & OOS evaluation across Futures, US Equities, and ETFs."""
    out_dir = out_dir or (RSI_DIR / 'runs')
    cache_dir = cache_dir or (RSI_DIR / 'multi_asset/data_cache')
    out_dir.mkdir(parents=True, exist_ok=True)
    test_years = list(range(start_year, 2027))

    all_results: dict[str, dict] = {}
    meta_series: dict[str, pd.Series] = {}

    for uname, cfg in UNIVERSES.items():
        print(f'\n================ [{uname}] {cfg["label"]} ================', flush=True)
        panel = fetch_or_load_universe(uname, cache_dir=cache_dir)
        data = build_causal_features_and_targets(panel, cfg['symbols'])
        bench = panel['close'][cfg['benchmark']] if cfg['benchmark'] in panel['close'].columns else panel['close'].mean(axis=1)
        print(f'Loaded {len(data["symbols"])} assets x {len(data["dates"])} days ({data["dates"][0].date()} .. {data["dates"][-1].date()})', flush=True)

        ridge_sc = _train_walkforward_ridge_ma(data, test_years=test_years, ridge_alpha=200.0)
        ctm_sc, gpu_meta = _train_walkforward_gpu_ctm(
            data, test_years=test_years, cost_rate=cfg['cost_bps_1x'] * 1e-4,
            preferred_device=preferred_device, max_epochs=max_epochs, verbose=True,
        )
        struct_sc = data['struct']

        common = dict(
            start_year=start_year, target_vol=cfg['target_vol'], max_gross=cfg['max_gross'],
            q=cfg['q'], band=0.006, cost_bps_1x=cfg['cost_bps_1x'],
        )
        models_eval = {
            'StructFactor_DN': simulate_multi_asset_portfolio(
                data, bench, {'struct': (struct_sc, 1.0, 0.35)}, neutral_mode='dollar_neutral', **common,
            ),
            'CausalRidge_DN': simulate_multi_asset_portfolio(
                data, bench, {'ridge': (ridge_sc, 1.0, 0.30)}, neutral_mode='dollar_neutral', **common,
            ),
            'GPU_CrossTimeMixer_DN': simulate_multi_asset_portfolio(
                data, bench, {'ctm': (ctm_sc, 1.0, 0.35)}, neutral_mode='dollar_neutral', **common,
            ),
            'RSI_Ensemble_DN': simulate_multi_asset_portfolio(
                data, bench,
                {'ctm': (ctm_sc, 0.40, 0.35), 'ridge': (ridge_sc, 0.25, 0.30), 'struct': (struct_sc, 0.35, 0.35)},
                neutral_mode='dollar_neutral', no_reinflate=True, use_risk_throttle=True, **common,
            ),
            'RSI_Ensemble_ContTrend': simulate_multi_asset_portfolio(
                data, bench,
                {'ctm': (ctm_sc, 0.40, 0.35), 'ridge': (ridge_sc, 0.25, 0.30), 'struct': (struct_sc, 0.35, 0.35)},
                neutral_mode='cont_trend_neutral', no_reinflate=True, use_risk_throttle=True, **common,
            ),
        }

        meta_series[f'{uname}_DN'] = models_eval['RSI_Ensemble_DN']['daily_returns_1x']
        meta_series[f'{uname}_ContTrend'] = models_eval['RSI_Ensemble_ContTrend']['daily_returns_1x']

        all_results[uname] = {
            'label': cfg['label'],
            'n_assets': len(data['symbols']),
            'symbols': data['symbols'],
            'date_range': [str(data['dates'][0].date()), str(data['dates'][-1].date())],
            'oos_range': [str(models_eval['RSI_Ensemble_DN']['daily_returns_1x'].index[0].date()),
                          str(models_eval['RSI_Ensemble_DN']['daily_returns_1x'].index[-1].date())],
            'cost_bps_1x': cfg['cost_bps_1x'],
            'gpu_meta': gpu_meta,
            'models': {
                mname: {k: v for k, v in mres.items() if k != 'daily_returns_1x'}
                for mname, mres in models_eval.items()
            },
        }
        r_dn = models_eval['RSI_Ensemble_DN']['cost1']
        r_ct = models_eval['RSI_Ensemble_ContTrend']['cost1']
        print(
            f'  => [{uname}] RSI_DN: Sharpe={r_dn["sharpe"]:.2f} (2x={models_eval["RSI_Ensemble_DN"]["cost2"]["sharpe"]:.2f}) '
            f'Ann={r_dn["annual_return_pct"]:+.2f}% MDD={r_dn["max_drawdown_pct"]:.2f}% TO={r_dn["annual_turnover_x"]:.1f}x | '
            f'RSI_ContTrend: Sharpe={r_ct["sharpe"]:.2f} Ann={r_ct["annual_return_pct"]:+.2f}% MDD={r_ct["max_drawdown_pct"]:.2f}%',
            flush=True,
        )

    # Combine TradFi Cross-Asset Risk-Parity Meta-Portfolio (Global Futures + US Equities + Global ETFs)
    df_dn = pd.DataFrame({k: meta_series[f'{k}_DN'] for k in UNIVERSES}).dropna(how='all').fillna(0.0)
    df_ct = pd.DataFrame({k: meta_series[f'{k}_ContTrend'] for k in UNIVERSES}).dropna(how='all').fillna(0.0)

    def _combine_meta(df_r: pd.DataFrame) -> tuple[dict, pd.Series]:
        # Equal risk-budget across the 3 asset classes (already vol-targeted at 8%!)
        w_eq = np.ones(df_r.shape[1]) / df_r.shape[1]
        r_raw = df_r.to_numpy(dtype=np.float64) @ w_eq
        # Scale combined portfolio back to 8% target vol using strictly causal 60d rolling vol
        s_raw = pd.Series(r_raw, index=df_r.index)
        rvol = s_raw.rolling(60, min_periods=20).std().shift(1) * math.sqrt(252.0)
        scale = (0.08 / rvol.clip(lower=0.02)).clip(upper=2.0).fillna(1.0)
        r_meta = s_raw * scale
        eq = (1.0 + r_meta).cumprod()
        n = len(r_meta)
        ann_ret = float(eq.iloc[-1] ** (252.0 / max(n, 1)) - 1.0)
        sh = float((r_meta.mean() / max(r_meta.std(ddof=1), 1e-12)) * math.sqrt(252.0))
        mdd = float((eq / eq.cummax() - 1.0).min())
        cal = float(ann_ret / abs(mdd)) if mdd < -1e-6 else 0.0
        bear22 = r_meta[r_meta.index.year == 2022]
        bear22_ret = float((1.0 + bear22).prod() - 1.0) * 100.0 if len(bear22) >= 20 else 0.0
        corr = df_r.corr().round(3).to_dict()
        return {
            'sharpe': round(sh, 4),
            'annual_return_pct': round(ann_ret * 100.0, 2),
            'total_return_pct': round(float(eq.iloc[-1] - 1.0) * 100.0, 2),
            'max_drawdown_pct': round(mdd * 100.0, 2),
            'calmar': round(cal, 3),
            'bear_2022_ret_pct': round(bear22_ret, 2),
            'cross_asset_corr': corr,
        }, r_meta

    meta_dn, ser_meta_dn = _combine_meta(df_dn)
    meta_ct, ser_meta_ct = _combine_meta(df_ct)

    # Save daily OOS returns CSV (compact) for dashboard / further analysis
    ret_csv_df = pd.DataFrame({
        'futures_dn': df_dn['global_futures'],
        'equities_dn': df_dn['us_equities'],
        'etfs_dn': df_dn['global_etfs'],
        'meta_tradfi_dn': ser_meta_dn,
        'futures_cont': df_ct['global_futures'],
        'equities_cont': df_ct['us_equities'],
        'etfs_cont': df_ct['global_etfs'],
        'meta_tradfi_cont': ser_meta_ct,
    })
    ret_csv_df.to_csv(out_dir / 'multi_asset_xs_returns.csv')

    # Generate high-resolution dark-theme benchmark plot
    _plot_multi_asset_benchmark(df_dn, df_ct, ser_meta_dn, ser_meta_ct, all_results, out_dir / 'multi_asset_xs_benchmark.png')

    summary = {
        'generated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'start_year': start_year,
        'universes': all_results,
        'tradfi_meta_portfolio': {
            'dollar_neutral_3asset': meta_dn,
            'cont_trend_3asset': meta_ct,
        },
    }
    atomic_json_write(out_dir / 'multi_asset_xs_results.json', summary)
    print('\n=== 3-ASSET TRADFI META-PORTFOLIO (Futures + US Equities + Global ETFs) ===', flush=True)
    print('  DN 3-Asset:', json.dumps(meta_dn, ensure_ascii=False), flush=True)
    print('  ContTrend 3-Asset:', json.dumps(meta_ct, ensure_ascii=False), flush=True)
    return summary


def _plot_multi_asset_benchmark(
    df_dn: pd.DataFrame,
    df_ct: pd.DataFrame,
    ser_meta_dn: pd.Series,
    ser_meta_ct: pd.Series,
    all_results: dict,
    out_path: Path,
) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'figure.facecolor': '#0b1020', 'axes.facecolor': '#11182c',
        'axes.edgecolor': '#283553', 'text.color': '#e2e8f0',
        'axes.labelcolor': '#cbd5e1', 'xtick.color': '#94a3b8', 'ytick.color': '#94a3b8',
        'grid.color': '#1e293b', 'legend.facecolor': '#0f172a', 'legend.edgecolor': '#334155',
    })
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=150)

    # Panel 1: Cumulative Equity Curves (Dollar-Neutral)
    ax = axes[0, 0]
    palette = {'global_futures': '#38bdf8', 'us_equities': '#a78bfa', 'global_etfs': '#fbbf24'}
    names = {'global_futures': 'Global Futures (22)', 'us_equities': 'US Equities (36)', 'global_etfs': 'Global ETFs (20)'}
    for k in UNIVERSES:
        eq = (1.0 + df_dn[k]).cumprod() - 1.0
        sh = all_results[k]['models']['RSI_Ensemble_DN']['cost1']['sharpe']
        ax.plot(eq.index, eq * 100.0, lw=1.6, color=palette[k], alpha=0.9, label=f'{names[k]} (SR {sh:.2f})')
    eq_m = (1.0 + ser_meta_dn).cumprod() - 1.0
    sh_m = float((ser_meta_dn.mean() / max(ser_meta_dn.std(ddof=1), 1e-12)) * math.sqrt(252.0))
    ax.plot(eq_m.index, eq_m * 100.0, lw=2.5, color='#10b981', label=f'3-Asset Meta DN (SR {sh_m:.2f})')
    ax.axvspan(pd.Timestamp('2022-01-01'), pd.Timestamp('2022-12-31'), color='#f43f5e', alpha=0.10, label='2022 Bear Market')
    ax.set_title('True Dollar-Neutral OOS Cumulative Return (Net 1x Cost)', fontsize=11.5, fontweight='bold')
    ax.set_ylabel('Cumulative Return (%)')
    ax.grid(True, alpha=0.45)
    ax.legend(fontsize=8.5, loc='upper left')

    # Panel 2: All-Weather Continuous Trend Neutralization
    ax = axes[0, 1]
    for k in UNIVERSES:
        eq = (1.0 + df_ct[k]).cumprod() - 1.0
        sh = all_results[k]['models']['RSI_Ensemble_ContTrend']['cost1']['sharpe']
        ax.plot(eq.index, eq * 100.0, lw=1.6, color=palette[k], alpha=0.9, label=f'{names[k]} (SR {sh:.2f})')
    eq_mc = (1.0 + ser_meta_ct).cumprod() - 1.0
    sh_mc = float((ser_meta_ct.mean() / max(ser_meta_ct.std(ddof=1), 1e-12)) * math.sqrt(252.0))
    ax.plot(eq_mc.index, eq_mc * 100.0, lw=2.5, color='#34d399', label=f'3-Asset Meta ContTrend (SR {sh_mc:.2f})')
    ax.axvspan(pd.Timestamp('2022-01-01'), pd.Timestamp('2022-12-31'), color='#f43f5e', alpha=0.10)
    ax.set_title('All-Weather ContTrend Neutralization OOS Return (Net 1x Cost)', fontsize=11.5, fontweight='bold')
    ax.set_ylabel('Cumulative Return (%)')
    ax.grid(True, alpha=0.45)
    ax.legend(fontsize=8.5, loc='upper left')

    # Panel 3: Model Ablation Sharpe Comparison across Universes
    ax = axes[1, 0]
    m_order = ['StructFactor_DN', 'CausalRidge_DN', 'GPU_CrossTimeMixer_DN', 'RSI_Ensemble_DN', 'RSI_Ensemble_ContTrend']
    m_labels = ['Struct\n(Zero-ML)', 'Causal\nRidge', 'GPU\nCrossTM', 'RSI Ens\n(True DN)', 'RSI Ens\n(ContTrend)']
    x = np.arange(len(m_order))
    w_bar = 0.25
    for idx, k in enumerate(UNIVERSES):
        vals = [all_results[k]['models'][m]['cost1']['sharpe'] for m in m_order]
        ax.bar(x + (idx - 1) * w_bar, vals, width=w_bar, color=palette[k], alpha=0.9, label=names[k])
    ax.axhline(0.0, color='#64748b', lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=9)
    ax.set_ylabel('OOS Net Sharpe (1x Cost)')
    ax.set_title('Cross-Asset Model Ablation (2019-2026 Walk-Forward OOS)', fontsize=11.5, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.45)
    ax.legend(fontsize=8.5)

    # Panel 4: Underwater Drawdown + Correlation Matrix Inset
    ax = axes[1, 1]
    dd_dn = ((1.0 + ser_meta_dn).cumprod() / (1.0 + ser_meta_dn).cumprod().cummax() - 1.0) * 100.0
    dd_ct = ((1.0 + ser_meta_ct).cumprod() / (1.0 + ser_meta_ct).cumprod().cummax() - 1.0) * 100.0
    ax.fill_between(dd_dn.index, dd_dn, 0, color='#38bdf8', alpha=0.25, label=f'Meta DN MDD {dd_dn.min():.2f}%')
    ax.plot(dd_dn.index, dd_dn, color='#38bdf8', lw=1.4)
    ax.plot(dd_ct.index, dd_ct, color='#f43f5e', lw=1.4, ls='--', label=f'Meta ContTrend MDD {dd_ct.min():.2f}%')
    corr = df_dn.corr()
    corr_txt = (
        'Cross-Asset Daily Return Correlation (DN):\n'
        f'  Fut vs Eq:  {corr.loc["global_futures", "us_equities"]:+.3f}\n'
        f'  Fut vs ETF: {corr.loc["global_futures", "global_etfs"]:+.3f}\n'
        f'  Eq  vs ETF: {corr.loc["us_equities", "global_etfs"]:+.3f}'
    )
    ax.text(0.03, 0.10, corr_txt, transform=ax.transAxes, fontsize=9, family='monospace',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#0f172a', edgecolor='#334155', alpha=0.92))
    ax.set_title('3-Asset Meta-Portfolio Underwater Drawdown & Diversification', fontsize=11.5, fontweight='bold')
    ax.set_ylabel('Drawdown (%)')
    ax.grid(True, alpha=0.45)
    ax.legend(fontsize=8.5, loc='lower right')

    fig.suptitle('RSI Multi-Asset Cross-Sectional Alpha Engine: Global Futures · US Equities · Sector ETFs (Colab T4 GPU)',
                 fontsize=13.5, fontweight='bold', y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    run_all_multi_asset()
