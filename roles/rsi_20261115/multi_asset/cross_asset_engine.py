"""GPU-Accelerated 4-Asset Cross-Sectional Alpha & Risk Engine (Futures, US Equities, ETFs, Crypto).

Self-contained zero-leakage walk-forward GPU engine transferring our RSI institutional architecture
(CausalCrossTimeMixer + CausalRidge + Structured Factor + No-Reinflate Conviction Budgeting +
Continuous Trend Neutralization + Causal DD/Corr Risk Throttle) across FOUR major asset classes:
  1. Global Continuous Futures (22 CME/ICE contracts: Equity Index, Metals, Energy, Ags, Rates, FX)
  2. US Large-Cap Equities (36 liquid S&P 500 leaders spanning all 10 GICS sectors)
  3. Global Macro & Sector ETFs (20 liquid cross-asset & US sector ETFs)
  4. Liquid Crypto Majors (20 top digital assets, updated to live market date)

Design invariants (strictly causal, zero lookahead):
  - All 18 cross-sectional features at bar t depend strictly on prices <= t.
  - Expanding annual walk-forward refits (2019..2026 OOS; 2021..2026 for Crypto) enforce a strict
    20-trading-day purge gap between training/validation labels and the test fold start.
  - Portfolio PnL enforces strict 1-bar implementation lag: weights decided at bar t-1 close earn
    bar t return minus realistic one-way transaction cost * |dw| (plus 2x cost stress test).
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
import torch.nn.functional as F_

UNIVERSES: dict[str, dict] = {
    'global_futures': {
        'label': '全球主流期货横截面 (22 品种: 股指/金属/能源/农产品/国债/外汇)',
        'short_name': 'Global Futures (22)',
        'benchmark': 'ES=F',
        'cost_bps_1x': 3.0,
        'target_vol': 0.08,
        'max_gross': 2.5,
        'q': 0.30,
        'periods_per_year': 252.0,
        'start_year': 2019,
        'symbols': [
            'ES=F', 'NQ=F', 'YM=F', 'RTY=F',
            'GC=F', 'SI=F', 'HG=F', 'PL=F',
            'CL=F', 'NG=F', 'RB=F', 'HO=F',
            'ZC=F', 'ZS=F', 'ZW=F', 'KC=F', 'SB=F',
            'ZN=F', 'ZB=F', '6E=F', '6J=F', '6B=F',
        ],
    },
    'us_equities': {
        'label': '美股大盘龙头横截面 (36 只 S&P 500 跨 10 行业龙头)',
        'short_name': 'US Equities (36)',
        'benchmark': 'SPY',
        'cost_bps_1x': 5.0,
        'target_vol': 0.08,
        'max_gross': 2.5,
        'q': 0.25,
        'periods_per_year': 252.0,
        'start_year': 2019,
        'symbols': [
            'AAPL', 'MSFT', 'NVDA', 'GOOGL', 'AMZN', 'META', 'AVGO', 'AMD', 'ORCL', 'CRM',
            'JPM', 'BAC', 'GS', 'MS', 'BLK', 'V',
            'LLY', 'UNH', 'JNJ', 'ABBV', 'MRK', 'TMO',
            'XOM', 'CVX', 'CAT', 'GE', 'HON', 'UNP', 'LIN',
            'WMT', 'COST', 'HD', 'MCD', 'PG', 'KO', 'NEE',
        ],
    },
    'global_etfs': {
        'label': '全球多资产与美股行业 ETF 横截面 (20 只高流动性 ETF)',
        'short_name': 'Global ETFs (20)',
        'benchmark': 'SPY',
        'cost_bps_1x': 4.0,
        'target_vol': 0.08,
        'max_gross': 2.5,
        'q': 0.30,
        'periods_per_year': 252.0,
        'start_year': 2019,
        'symbols': [
            'SPY', 'QQQ', 'IWM', 'EFA', 'EEM',
            'TLT', 'IEF', 'HYG', 'GLD', 'SLV', 'USO',
            'XLK', 'XLF', 'XLE', 'XLV', 'XLI', 'XLP', 'XLU', 'XLY', 'XLB',
        ],
    },
    'crypto_majors': {
        'label': '主流加密货币横截面 (20 币种, 实时更新至最新日线)',
        'short_name': 'Crypto Majors (20)',
        'benchmark': 'BTC-USD',
        'cost_bps_1x': 8.0,
        'target_vol': 0.08,
        'max_gross': 2.0,
        'q': 0.30,
        'periods_per_year': 365.0,
        'start_year': 2021,
        'symbols': [
            'BTC-USD', 'ETH-USD', 'BNB-USD', 'SOL-USD', 'XRP-USD',
            'ADA-USD', 'DOGE-USD', 'LINK-USD', 'LTC-USD', 'BCH-USD',
            'AVAX-USD', 'DOT-USD', 'UNI7083-USD', 'ATOM-USD', 'XLM-USD',
            'ETC-USD', 'FIL-USD', 'NEAR-USD', 'AAVE-USD', 'TRX-USD',
        ],
    },
}

HORIZON_MA = 5
SEQ_LEN_MA = 45
SEEDS_MA = (101, 202, 303)
PURGE_DAYS = 20


# ---------------------------------------------------------------- Self-Contained GPU Architecture
class CrossCoinAttnBlock(nn.Module):
    def __init__(self, d_model: int, heads: int = 4, dropout: float = 0.25):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        key_pad = ~mask
        all_pad = key_pad.all(dim=1)
        if all_pad.any():
            key_pad = key_pad.clone()
            key_pad[all_pad, 0] = False
        q = self.norm1(h)
        a, _ = self.attn(q, q, q, key_padding_mask=key_pad, need_weights=False)
        h = h + self.drop(a)
        h = h + self.drop(self.ff(self.norm2(h)))
        return h * mask.unsqueeze(-1).to(h.dtype)


class CausalCrossTimeMixer(nn.Module):
    """Gen 19 GPU Architecture: 3-Scale Causal PDM TimeMixer + Zero-Init Cross-Asset Attention."""

    def __init__(self, n_channels: int, seq_len: int = 45, d_model: int = 32, heads: int = 4,
                 dropout: float = 0.25, horizon: int = HORIZON_MA):
        super().__init__()
        self.d_model = d_model
        self.l0 = min(15, seq_len)
        self.l1 = max(1, seq_len // 3)
        self.l2 = max(1, seq_len // 9)
        self.in_norm = nn.LayerNorm(n_channels)
        self.proj0 = nn.Linear(n_channels, d_model)
        self.proj1 = nn.Linear(n_channels, d_model)
        self.proj2 = nn.Linear(n_channels, d_model)
        self.s0_to_s1 = nn.Linear(self.l0, self.l1)
        self.s1_to_s2 = nn.Linear(self.l1, self.l2)
        self.t2_to_t1 = nn.Linear(self.l2, self.l1)
        self.t1_to_t0 = nn.Linear(self.l1, self.l0)
        self.tpool0 = nn.Linear(self.l0, 1)
        self.tpool1 = nn.Linear(self.l1, 1)
        self.tpool2 = nn.Linear(self.l2, 1)
        self.scale_gate = nn.Linear(d_model * 3, 3)
        self.cross_attn = CrossCoinAttnBlock(d_model, heads=heads, dropout=dropout)
        self.cross_alpha = nn.Parameter(torch.zeros(1))
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, horizon))

    @staticmethod
    def _causal_decomp(z: torch.Tensor, k: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
        if z.shape[-1] < 2:
            return z, torch.zeros_like(z)
        k_eff = min(k, z.shape[-1])
        z_pad = F_.pad(z, (k_eff - 1, 0), mode='replicate')
        trend = F_.avg_pool1d(z_pad, kernel_size=k_eff, stride=1)
        return trend, z - trend

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, seq_l, c = x.shape
        xn = self.in_norm(x).reshape(b * n, seq_l, c)
        x0 = xn[:, -self.l0:, :]
        x_t = xn.transpose(1, 2)
        x1 = F_.avg_pool1d(x_t[:, :, -self.l1 * 3:], kernel_size=3, stride=3).transpose(1, 2)
        x2 = F_.avg_pool1d(x_t[:, :, -self.l2 * 9:], kernel_size=9, stride=9).transpose(1, 2)
        h0 = self.proj0(x0).transpose(1, 2)
        h1 = self.proj1(x1).transpose(1, 2)
        h2 = self.proj2(x2).transpose(1, 2)
        t0, s0 = self._causal_decomp(h0, k=5)
        t1, s1 = self._causal_decomp(h1, k=5)
        t2, s2 = self._causal_decomp(h2, k=3)
        s1_m = s1 + F_.gelu(self.s0_to_s1(s0))
        s2_m = s2 + F_.gelu(self.s1_to_s2(s1_m))
        t1_m = t1 + F_.gelu(self.t2_to_t1(t2))
        t0_m = t0 + F_.gelu(self.t1_to_t0(t1_m))
        p0 = self.tpool0(t0_m + s0).squeeze(-1)
        p1 = self.tpool1(t1_m + s1_m).squeeze(-1)
        p2 = self.tpool2(t2 + s2_m).squeeze(-1)
        w = torch.softmax(self.scale_gate(torch.cat([p0, p1, p2], dim=-1)), dim=-1)
        h_asset = (w[:, 0:1] * p0 + w[:, 1:2] * p1 + w[:, 2:3] * p2).reshape(b, n, self.d_model)
        cross_delta = self.cross_attn(h_asset, mask) - h_asset
        h_final = self.final_norm(h_asset + torch.tanh(self.cross_alpha) * cross_delta)
        return self.head(h_final)


def _causal_ewma_3d(arr: np.ndarray, halflife: float) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    lam = float(math.exp(-math.log(2.0) / float(halflife)))
    out = np.empty_like(a, dtype=np.float32)
    out[0] = a[0]
    for t in range(1, a.shape[0]):
        out[t] = (1.0 - lam) * a[t] + lam * out[t - 1]
    return out


def _xs_bins(values: np.ndarray, valid: np.ndarray, n_bins: int = 5) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.float32)
    for t in range(values.shape[0]):
        idx = np.flatnonzero(valid[t])
        if len(idx) < 4:
            continue
        order = idx[np.argsort(values[t, idx])]
        ranks = np.linspace(0.0, 1.0, len(order))
        out[t, order] = np.floor(np.minimum(ranks * n_bins, n_bins - 1)).astype(np.float32)
    return out


def _listnet_loss(scores: torch.Tensor, bins: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    ok_day = valid.sum(dim=1) >= 4
    if not ok_day.any():
        return scores.sum() * 0.0
    s = scores[ok_day].masked_fill(~valid[ok_day], -1e9)
    y = bins[ok_day].masked_fill(~valid[ok_day], -1e9)
    p_y = torch.softmax(y, dim=1)
    log_p_s = torch.log_softmax(s, dim=1)
    return -(p_y * log_p_s).sum(dim=1).mean()


def _portfolio_weights(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(scores.dtype)
    cnt = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean = (scores * m).sum(dim=1, keepdim=True) / cnt
    c = (scores - mean) * m
    denom = c.abs().sum(dim=1, keepdim=True).clamp(min=1e-6)
    return c / denom


# ---------------------------------------------------------------- Data Ingestion (Yahoo Finance)
def _download_yahoo_ohlc(sym: str, range_str: str = '12y') -> pd.DataFrame | None:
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
            ratio = np.where((raw_close > 0) & np.isfinite(raw_close) & np.isfinite(close), close / raw_close, 1.0)
            high = np.asarray(q['high'], dtype=float) * ratio
            low = np.asarray(q['low'], dtype=float) * ratio
            df = pd.DataFrame({'close': close, 'high': high, 'low': low}, index=ts)
            df = df[~df.index.duplicated(keep='last')].sort_index()
            df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=['close'])
            df = df[df['close'] > 0]
            return df
        except Exception:
            time.sleep(0.35 * (attempt + 1))
    return None


def fetch_or_load_universe(name: str, cache_dir: Path, range_str: str = '12y') -> dict[str, pd.DataFrame]:
    cfg = UNIVERSES[name]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp, hp, lp = cache_dir / f'{name}_close.csv', cache_dir / f'{name}_high.csv', cache_dir / f'{name}_low.csv'
    if cp.is_file() and hp.is_file() and lp.is_file():
        return {
            'close': pd.read_csv(cp, index_col=0, parse_dates=True),
            'high': pd.read_csv(hp, index_col=0, parse_dates=True),
            'low': pd.read_csv(lp, index_col=0, parse_dates=True),
        }
    all_syms = list(dict.fromkeys(list(cfg['symbols']) + [cfg['benchmark']]))
    closes, highs, lows = {}, {}, {}
    for sym in all_syms:
        df = _download_yahoo_ohlc(sym, range_str=range_str)
        if df is not None and len(df) >= 700:
            closes[sym] = df['close']
            highs[sym] = df['high'].fillna(df['close'])
            lows[sym] = df['low'].fillna(df['close'])
        time.sleep(0.06)
    c_df = pd.DataFrame(closes).sort_index().ffill(limit=3)
    h_df = pd.DataFrame(highs).reindex(c_df.index).ffill(limit=3).fillna(c_df)
    l_df = pd.DataFrame(lows).reindex(c_df.index).ffill(limit=3).fillna(c_df)
    present = [s for s in cfg['symbols'] if s in c_df.columns]
    valid_dates = c_df[present].notna().sum(axis=1) >= max(6, int(0.55 * len(present)))
    c_df, h_df, l_df = c_df.loc[valid_dates], h_df.loc[valid_dates], l_df.loc[valid_dates]
    c_df.to_csv(cp)
    h_df.to_csv(hp)
    l_df.to_csv(lp)
    return {'close': c_df, 'high': h_df, 'low': l_df}


def _xs_rank(df: pd.DataFrame) -> np.ndarray:
    r = df.rank(axis=1, pct=True).to_numpy(dtype=np.float32)
    return np.nan_to_num(2.0 * r - 1.0, nan=0.0).astype(np.float32)


def build_causal_features_and_targets(panel: dict[str, pd.DataFrame], symbols: list[str]) -> dict:
    syms = [s for s in symbols if s in panel['close'].columns]
    close = panel['close'][syms].astype(float)
    high = panel['high'][syms].astype(float)
    low = panel['low'][syms].astype(float)

    ret1 = close.pct_change().clip(-0.35, 0.35)
    log_c = np.log(close.clip(lower=1e-8))
    vol10 = ret1.rolling(10, min_periods=5).std().clip(lower=1e-4)
    vol20 = ret1.rolling(20, min_periods=10).std().clip(lower=1e-4)
    vol60 = ret1.rolling(60, min_periods=20).std().clip(lower=1e-4)
    dvol20 = np.sqrt((ret1.clip(upper=0.0) ** 2).rolling(20, min_periods=10).mean()).clip(lower=1e-4)

    mom5 = (log_c - log_c.shift(5)) / (vol20 * math.sqrt(5.0))
    mom10 = (log_c - log_c.shift(10)) / (vol20 * math.sqrt(10.0))
    mom21 = (log_c - log_c.shift(21)) / (vol20 * math.sqrt(21.0))
    mom63 = (log_c - log_c.shift(63)) / (vol60 * math.sqrt(63.0))
    mom126 = (log_c - log_c.shift(126)) / (vol60 * math.sqrt(126.0))
    mom252 = (log_c - log_c.shift(252)) / (vol60 * math.sqrt(252.0))
    mom_skip = (log_c.shift(5) - log_c.shift(126)) / (vol60 * math.sqrt(121.0))
    rev1 = -(ret1 / vol20)
    rev3 = -((log_c - log_c.shift(3)) / (vol20 * math.sqrt(3.0)))
    hl_rng = np.log((high / low.clip(lower=1e-8)).clip(lower=1.0)).rolling(10, min_periods=5).mean()
    vol_ratio = np.log(vol10 / vol60)
    low_vol = -vol20
    downside_ratio = -(dvol20 / vol20)
    ma20 = close / close.rolling(20, min_periods=10).mean() - 1.0
    ma50 = close / close.rolling(50, min_periods=20).mean() - 1.0
    ma200 = close / close.rolling(200, min_periods=60).mean() - 1.0
    hi252 = close / close.rolling(252, min_periods=60).max() - 1.0
    pos_frac21 = (ret1 > 0).astype(float).rolling(21, min_periods=10).mean()

    raw_feats = [
        mom5, mom10, mom21, mom63, mom126, mom252, mom_skip,
        rev1, rev3, hl_rng, vol_ratio, low_vol, downside_ratio,
        ma20, ma50, ma200, hi252, pos_frac21,
    ]
    X = np.stack([_xs_rank(f) for f in raw_feats], axis=-1)
    X_sm = _causal_ewma_3d(X, halflife=5.0)
    struct_score = (
        0.15 * _xs_rank(mom21) + 0.20 * _xs_rank(mom63) + 0.20 * _xs_rank(mom126)
        + 0.15 * _xs_rank(mom_skip) + 0.10 * _xs_rank(hi252) + 0.10 * _xs_rank(low_vol) + 0.10 * _xs_rank(rev3)
    ).astype(np.float64)

    T, N = close.shape
    ret_np = ret1.to_numpy(dtype=np.float64)
    vol_np = vol20.to_numpy(dtype=np.float64)
    mask = np.isfinite(close.to_numpy(dtype=np.float64)) & np.isfinite(vol_np) & (vol_np > 1e-5)
    mask[:65, :] = False

    yz = np.full((T, N, HORIZON_MA), np.nan, dtype=np.float32)
    for h in range(HORIZON_MA):
        fwd = np.full((T, N), np.nan, dtype=np.float64)
        fwd[:T - 1 - h] = ret_np[1 + h:]
        scaled = np.clip(fwd / np.maximum(vol_np, 1e-4), -4.0, 4.0)
        for t in range(T):
            ok = mask[t] & np.isfinite(scaled[t])
            if ok.sum() >= 6:
                v = scaled[t, ok]
                sd = float(np.std(v))
                if sd > 1e-6:
                    yz[t, ok, h] = ((v - float(np.mean(v))) / sd).astype(np.float32)

    return {
        'dates': close.index, 'symbols': syms, 'close': close.to_numpy(dtype=np.float64),
        'ret1': np.nan_to_num(ret_np, nan=0.0), 'vol20': vol_np, 'mask': mask,
        'X': X, 'X_sm': X_sm, 'struct': struct_score, 'Yz': yz,
    }


def _train_walkforward_ridge_ma(data: dict, test_years: list[int], ridge_alpha: float = 200.0) -> np.ndarray:
    dates, X, yz, mask = data['dates'], data['X_sm'], data['Yz'], data['mask']
    T, N, F = X.shape
    preds = np.full((T, N), np.nan, dtype=np.float64)
    hw = np.power(0.80, np.arange(HORIZON_MA, dtype=np.float64))
    hw /= hw.sum()
    y_sum = np.sum(np.nan_to_num(yz, nan=0.0) * hw[None, None, :], axis=-1)
    y_ok = mask & np.isfinite(yz).all(axis=-1)
    for yr in test_years:
        test_idx = np.flatnonzero(dates.year == yr)
        if len(test_idx) == 0:
            continue
        tr_end = int(test_idx[0]) - PURGE_DAYS
        if tr_end < 240:
            continue
        tr_rows = np.arange(65, tr_end)
        xm, ym = X[tr_rows][y_ok[tr_rows]], y_sum[tr_rows][y_ok[tr_rows]]
        if len(ym) < 200:
            continue
        w = np.linalg.solve(xm.T @ xm + float(ridge_alpha) * np.eye(F, dtype=np.float64), xm.T @ ym)
        preds[test_idx] = np.einsum('tnf,f->tn', X[test_idx], w)
    return preds


def _make_seq_batch(X: np.ndarray, rows: np.ndarray, seq_len: int) -> np.ndarray:
    B, N, F = len(rows), X.shape[1], X.shape[2]
    out = np.zeros((B, N, seq_len, F), dtype=np.float32)
    for i, r in enumerate(rows):
        lo = max(0, r - seq_len + 1)
        seg = X[lo:r + 1]
        L_eff = seg.shape[0]
        out[i, :, seq_len - L_eff:, :] = np.transpose(seg, (1, 0, 2))
        if L_eff < seq_len:
            out[i, :, :seq_len - L_eff, :] = out[i, :, seq_len - L_eff:seq_len - L_eff + 1, :]
    return out


def _train_walkforward_gpu_ctm(
    data: dict, test_years: list[int], *, cost_rate: float, max_epochs: int = 28, verbose: bool = True,
) -> tuple[np.ndarray, dict]:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dates, X, yz, mask = data['dates'], data['X'], data['Yz'], data['mask']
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
            y_np = yz[tg]
            valid_h = mask[tg] & np.isfinite(y_np).all(axis=2)
            hw_np = hw.detach().cpu().numpy()
            sums = np.where(valid_h, (np.nan_to_num(y_np) * hw_np[None, None, :]).sum(axis=2), 0.0)
            blks.append({
                'x': torch.as_tensor(_make_seq_batch(X, tg, SEQ_LEN_MA), dtype=torch.float32, device=device),
                'm': torch.as_tensor(mask[tg], dtype=torch.bool, device=device),
                'y': torch.as_tensor(np.nan_to_num(y_np, nan=0.0), dtype=torch.float32, device=device),
                'ok': torch.as_tensor(np.isfinite(y_np) & mask[tg, :, None], dtype=torch.bool, device=device),
                'bins': torch.as_tensor(_xs_bins(sums, valid_h), dtype=torch.float32, device=device),
                'valid': torch.as_tensor(valid_h, dtype=torch.bool, device=device),
            })
        return blks

    def _loss(model: nn.Module, blk: dict) -> torch.Tensor:
        pred = model(blk['x'], blk['m'])
        diff = torch.where(blk['ok'], pred - blk['y'], torch.zeros_like(pred))
        mse = (diff * diff).sum() / blk['ok'].float().sum().clamp(min=1.0)
        score = (pred * hw).sum(dim=-1)
        w = _portfolio_weights(score, blk['m'])
        dw = w[1:] - w[:-1]
        cost = float(cost_rate) * dw.abs().sum(dim=1).mean()
        rank = _listnet_loss(score, blk['bins'], blk['valid'])
        smooth = (dw * dw).sum(dim=1).mean()
        return mse + 0.25 * rank + 80.0 * cost + 0.10 * smooth

    for yr in test_years:
        test_idx = np.flatnonzero(dates.year == yr)
        if len(test_idx) == 0:
            continue
        cutoff = int(test_idx[0]) - PURGE_DAYS
        if cutoff < 300:
            continue
        va_len = min(180, max(80, int((cutoff - 65) * 0.18)))
        tr_end = cutoff - va_len - PURGE_DAYS
        if tr_end < 150:
            continue
        tr_blks = _build_blocks(np.arange(65, tr_end))
        va_blks = _build_blocks(np.arange(tr_end + PURGE_DAYS, cutoff))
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
                seed_preds[si, test_idx] = (p * hw).sum(dim=-1).detach().cpu().numpy()
        if verbose:
            print(f'  [GPU-CTM] fold={yr} device={device} tr={tr_end-65} te={len(test_idx)}', flush=True)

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
        lg_s, sh_s = float(w[lg].sum()), float(-w[sh].sum())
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
    data: dict, bench_close: pd.Series, sleeves: dict[str, tuple[np.ndarray, float, float]],
    *, start_year: int = 2019, periods_per_year: float = 252.0, target_vol: float = 0.08,
    max_gross: float = 2.5, q: float = 0.30, band: float = 0.006, cost_bps_1x: float = 4.0,
    neutral_mode: str = 'dollar_neutral', no_reinflate: bool = True, use_risk_throttle: bool = True,
) -> dict:
    dates, ret1, vol20 = data['dates'], data['ret1'], data['vol20']
    T, N = ret1.shape
    smoothed = {k: (_ema_2d_causal(sc, a), wf) for k, (sc, wf, a) in sleeves.items()}
    b_aligned = bench_close.reindex(dates).ffill().to_numpy(dtype=np.float64)
    b_ma50 = pd.Series(b_aligned).rolling(50, min_periods=20).mean().to_numpy(dtype=np.float64)
    b_ma20 = pd.Series(b_aligned).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float64)

    oos_idx = np.flatnonzero(dates.year >= start_year)
    w_hist = np.zeros((T, N), dtype=np.float64)
    eq_sim, peak_sim, prev_w = 1.0, 1.0, np.zeros(N, dtype=np.float64)
    net_list = []

    for t in range(max(65, int(oos_idx[0]) - 1), T):
        eq_sim *= (1.0 + float(np.dot(prev_w, ret1[t])))
        peak_sim = max(peak_sim, eq_sim)
        dd_cur = eq_sim / max(peak_sim, 1e-8) - 1.0

        if neutral_mode == 'dollar_neutral':
            alpha_neut = 1.0
        elif np.isfinite(b_ma50[t]) and np.isfinite(b_ma20[t]) and b_ma50[t] > 0:
            trend = 0.6 * (b_aligned[t] / b_ma50[t] - 1.0) + 0.4 * (b_aligned[t] / b_ma20[t] - 1.0)
            alpha_neut = float(np.clip(1.0 - (trend + 0.02) / 0.10, 0.30, 1.0))
        else:
            alpha_neut = 1.0

        w_un, w_dn, tot_wf = np.zeros(N), np.zeros(N), 0.0
        for _, (sc_mat, wf) in smoothed.items():
            if not np.isfinite(sc_mat[t]).any():
                continue
            w_un += wf * _score_to_sleeve_w(sc_mat[t], vol20[t], q=q, dollar_neutral=False)
            w_dn += wf * _score_to_sleeve_w(sc_mat[t], vol20[t], q=q, dollar_neutral=True)
            tot_wf += wf
        if tot_wf > 1e-12:
            w_un /= tot_wf
            w_dn /= tot_wf
        w_raw = alpha_neut * w_dn + (1.0 - alpha_neut) * w_un
        if not no_reinflate:
            g_raw = float(np.abs(w_raw).sum())
            if g_raw > 1e-12:
                w_raw /= g_raw

        cov_win = ret1[max(0, t - 59):t + 1]
        if cov_win.shape[0] >= 25:
            cov = np.cov(cov_win, rowvar=False)
            cov_sh = 0.75 * cov + 0.25 * np.diag(np.diag(cov))
            ex_ante_vol = math.sqrt(max(float(w_raw @ cov_sh @ w_raw), 1e-10) * periods_per_year)
        else:
            ex_ante_vol = 0.15

        eff_tvol = float(target_vol)
        if use_risk_throttle:
            if dd_cur < -0.025:
                eff_tvol = min(eff_tvol, target_vol * max(0.55, 1.0 + 4.0 * (dd_cur + 0.025)))
            if cov_win.shape[0] >= 30:
                sd = np.std(cov_win, axis=0)
                ok_c = sd > 1e-6
                if ok_c.sum() >= 6:
                    cmat = np.corrcoef(cov_win[:, ok_c], rowvar=False)
                    mc = float(np.nanmean(cmat[np.triu_indices(cmat.shape[0], k=1)]))
                    if mc > 0.55:
                        eff_tvol = min(eff_tvol, target_vol * max(0.60, 1.0 - 0.8 * (mc - 0.55)))

        scale = min(max_gross / max(float(np.abs(w_raw).sum()), 1e-6), eff_tvol / max(ex_ante_vol, 1e-4))
        w_tgt = w_raw * scale
        w_new = np.where(np.abs(w_tgt - prev_w) >= band, w_tgt, prev_w)
        g_new = float(np.abs(w_new).sum())
        if g_new > max_gross:
            w_new *= (max_gross / g_new)
        w_hist[t] = w_new
        prev_w = w_new
        if t >= int(oos_idx[0]):
            net_list.append(float(np.sum(w_new)))

    oos_dates = dates[oos_idx]
    w_exec = w_hist[oos_idx - 1]
    w_prev = np.vstack([np.zeros((1, N)), w_exec[:-1]])
    gross_r = np.sum(w_exec * ret1[oos_idx], axis=1)
    to_daily = np.sum(np.abs(w_exec - w_prev), axis=1)

    def _stats(mult: float) -> dict:
        net_r = gross_r - (cost_bps_1x * 1e-4 * mult) * to_daily
        eq = np.cumprod(1.0 + net_r)
        n_d = len(net_r)
        ann_ret = float(eq[-1] ** (periods_per_year / max(n_d, 1)) - 1.0)
        ann_vol = float(np.std(net_r, ddof=1) * math.sqrt(periods_per_year))
        sharpe = float((np.mean(net_r) / max(np.std(net_r, ddof=1), 1e-12)) * math.sqrt(periods_per_year))
        mdd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0))
        calmar = float(ann_ret / abs(mdd)) if mdd < -1e-6 else 0.0
        ann_to = float(np.mean(to_daily) * periods_per_year)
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
                    'sharpe': round(float((np.mean(sr) / max(np.std(sr, ddof=1), 1e-12)) * math.sqrt(periods_per_year)), 3),
                    'ret_pct': round(float(np.prod(1.0 + sr) - 1.0) * 100.0, 2),
                }
        s_ret = pd.Series(net_r, index=oos_dates)
        mo = (1.0 + s_ret).resample('ME').prod() - 1.0
        return {
            'sharpe': round(sharpe, 4), 'annual_return_pct': round(ann_ret * 100.0, 2),
            'total_return_pct': round(float(eq[-1] - 1.0) * 100.0, 2),
            'annual_vol_pct': round(ann_vol * 100.0, 2), 'max_drawdown_pct': round(mdd * 100.0, 2),
            'calmar': round(calmar, 3), 'annual_turnover_x': round(ann_to, 2),
            'mean_gross': round(float(np.mean(np.sum(np.abs(w_exec), axis=1))), 3),
            'mean_net': round(float(np.mean(net_list)), 4),
            'monthly_win_rate_pct': round(float((mo > 0).mean() * 100.0) if len(mo) else 0.0, 1),
            'subwindows': subs, 'daily_returns': s_ret,
        }

    s1, s2 = _stats(1.0), _stats(2.0)
    latest_w = {data['symbols'][i]: round(float(w_hist[-1, i]), 5) for i in range(N) if abs(float(w_hist[-1, i])) > 1e-4}
    return {
        'cost1': {k: v for k, v in s1.items() if k != 'daily_returns'},
        'cost2': {k: v for k, v in s2.items() if k != 'daily_returns'},
        'daily_returns_1x': s1['daily_returns'],
        'latest_weights': latest_w, 'latest_date': str(dates[-1].date()),
    }


def _plot_benchmark(df_dn: pd.DataFrame, df_ct: pd.DataFrame, ser_dn: pd.Series, ser_ct: pd.Series,
                    all_results: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'figure.facecolor': '#0b1020', 'axes.facecolor': '#11182c', 'axes.edgecolor': '#283553',
        'text.color': '#e2e8f0', 'axes.labelcolor': '#cbd5e1', 'xtick.color': '#94a3b8',
        'ytick.color': '#94a3b8', 'grid.color': '#1e293b', 'legend.facecolor': '#0f172a', 'legend.edgecolor': '#334155',
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), dpi=150)
    palette = {'global_futures': '#38bdf8', 'us_equities': '#a78bfa', 'global_etfs': '#fbbf24', 'crypto_majors': '#fb7185'}

    for ax_i, (df_cur, ser_m, title, mkey) in enumerate([
        (df_dn, ser_dn, 'True Dollar-Neutral OOS Cumulative Return (Net 1x Cost)', 'RSI_Ensemble_DN'),
        (df_ct, ser_ct, 'All-Weather ContTrend OOS Cumulative Return (Net 1x Cost)', 'RSI_Ensemble_ContTrend'),
    ]):
        ax = axes[0, ax_i]
        for k in UNIVERSES:
            if k not in df_cur.columns:
                continue
            eq = (1.0 + df_cur[k].dropna()).cumprod() - 1.0
            sh = all_results[k]['models'][mkey]['cost1']['sharpe']
            ax.plot(eq.index, eq * 100.0, lw=1.6, color=palette[k], alpha=0.9,
                    label=f'{UNIVERSES[k]["short_name"]} (SR {sh:.2f})')
        eq_m = (1.0 + ser_m).cumprod() - 1.0
        sh_m = float((ser_m.mean() / max(ser_m.std(ddof=1), 1e-12)) * math.sqrt(252.0))
        ax.plot(eq_m.index, eq_m * 100.0, lw=2.6, color='#10b981', label=f'4-Asset Meta Portfolio (SR {sh_m:.2f})')
        ax.axvspan(pd.Timestamp('2022-01-01'), pd.Timestamp('2022-12-31'), color='#f43f5e', alpha=0.10, label='2022 Bear')
        ax.set_title(title, fontsize=11.5, fontweight='bold')
        ax.set_ylabel('Cumulative Return (%)')
        ax.grid(True, alpha=0.45)
        ax.legend(fontsize=8.2, loc='upper left')

    ax = axes[1, 0]
    m_order = ['StructFactor_DN', 'CausalRidge_DN', 'GPU_CrossTimeMixer_DN', 'RSI_Ensemble_DN', 'RSI_Ensemble_ContTrend']
    m_labels = ['Struct\n(Zero-ML)', 'Causal\nRidge', 'GPU\nCrossTM', 'RSI Ens\n(True DN)', 'RSI Ens\n(ContTrend)']
    x = np.arange(len(m_order))
    keys = [k for k in UNIVERSES if k in all_results]
    w_bar = 0.76 / max(len(keys), 1)
    for idx, k in enumerate(keys):
        vals = [all_results[k]['models'][m]['cost1']['sharpe'] for m in m_order]
        ax.bar(x + (idx - (len(keys) - 1) / 2.0) * w_bar, vals, width=w_bar, color=palette[k], alpha=0.9, label=UNIVERSES[k]['short_name'])
    ax.axhline(0.0, color='#64748b', lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=9)
    ax.set_ylabel('OOS Net Sharpe (1x Cost)')
    ax.set_title('4-Asset Model Ablation (Walk-Forward OOS Net 1x Cost)', fontsize=11.5, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.45)
    ax.legend(fontsize=8.2)

    ax = axes[1, 1]
    dd_dn = ((1.0 + ser_dn).cumprod() / (1.0 + ser_dn).cumprod().cummax() - 1.0) * 100.0
    dd_ct = ((1.0 + ser_ct).cumprod() / (1.0 + ser_ct).cumprod().cummax() - 1.0) * 100.0
    ax.fill_between(dd_dn.index, dd_dn, 0, color='#38bdf8', alpha=0.25, label=f'4-Asset Meta DN MDD {dd_dn.min():.2f}%')
    ax.plot(dd_dn.index, dd_dn, color='#38bdf8', lw=1.4)
    ax.plot(dd_ct.index, dd_ct, color='#f43f5e', lw=1.4, ls='--', label=f'4-Asset Meta ContTrend MDD {dd_ct.min():.2f}%')
    corr = df_dn.corr()
    lines = ['Cross-Asset Correlation (Daily DN):']
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            lines.append(f'  {a[:6]:6s} vs {b[:6]:6s}: {corr.loc[a, b]:+.3f}')
    ax.text(0.03, 0.08, '\n'.join(lines), transform=ax.transAxes, fontsize=8.5, family='monospace',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#0f172a', edgecolor='#334155', alpha=0.92))
    ax.set_title('4-Asset Meta-Portfolio Drawdown & Cross-Asset Diversification', fontsize=11.5, fontweight='bold')
    ax.set_ylabel('Drawdown (%)')
    ax.grid(True, alpha=0.45)
    ax.legend(fontsize=8.5, loc='lower right')

    fig.suptitle('RSI 4-Asset Cross-Sectional Alpha Engine: Global Futures · US Equities · Sector ETFs · Crypto (Colab T4 GPU)',
                 fontsize=13, fontweight='bold', y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_all_multi_asset(*, out_dir: Path | None = None, cache_dir: Path | None = None, max_epochs: int = 28) -> dict:
    t_all = time.perf_counter()
    out_dir = out_dir or Path('/content/multi_asset_out') if Path('/content').is_dir() else Path('roles/rsi_20261115/runs')
    cache_dir = cache_dir or (out_dir / 'data_cache')
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'[4-Asset GPU Engine] torch={torch.__version__} cuda={torch.cuda.is_available()} '
          f'gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}', flush=True)

    all_results, meta_dn_s, meta_ct_s = {}, {}, {}
    for uname, cfg in UNIVERSES.items():
        print(f'\n================ [{uname}] {cfg["label"]} ================', flush=True)
        panel = fetch_or_load_universe(uname, cache_dir=cache_dir)
        data = build_causal_features_and_targets(panel, cfg['symbols'])
        bench = panel['close'][cfg['benchmark']] if cfg['benchmark'] in panel['close'].columns else panel['close'].mean(axis=1)
        print(f'Loaded {len(data["symbols"])} assets x {len(data["dates"])} days ({data["dates"][0].date()} .. {data["dates"][-1].date()})', flush=True)
        test_years = list(range(cfg['start_year'], 2027))
        ridge_sc = _train_walkforward_ridge_ma(data, test_years=test_years, ridge_alpha=200.0)
        ctm_sc, gpu_meta = _train_walkforward_gpu_ctm(
            data, test_years=test_years, cost_rate=cfg['cost_bps_1x'] * 1e-4, max_epochs=max_epochs, verbose=True,
        )
        struct_sc = data['struct']
        common = dict(
            start_year=cfg['start_year'], periods_per_year=cfg['periods_per_year'],
            target_vol=cfg['target_vol'], max_gross=cfg['max_gross'], q=cfg['q'],
            band=0.006, cost_bps_1x=cfg['cost_bps_1x'],
        )
        models_eval = {
            'StructFactor_DN': simulate_multi_asset_portfolio(data, bench, {'struct': (struct_sc, 1.0, 0.35)}, neutral_mode='dollar_neutral', **common),
            'CausalRidge_DN': simulate_multi_asset_portfolio(data, bench, {'ridge': (ridge_sc, 1.0, 0.30)}, neutral_mode='dollar_neutral', **common),
            'GPU_CrossTimeMixer_DN': simulate_multi_asset_portfolio(data, bench, {'ctm': (ctm_sc, 1.0, 0.35)}, neutral_mode='dollar_neutral', **common),
            'RSI_Ensemble_DN': simulate_multi_asset_portfolio(
                data, bench, {'ctm': (ctm_sc, 0.40, 0.35), 'ridge': (ridge_sc, 0.25, 0.30), 'struct': (struct_sc, 0.35, 0.35)},
                neutral_mode='dollar_neutral', no_reinflate=True, use_risk_throttle=True, **common,
            ),
            'RSI_Ensemble_ContTrend': simulate_multi_asset_portfolio(
                data, bench, {'ctm': (ctm_sc, 0.40, 0.35), 'ridge': (ridge_sc, 0.25, 0.30), 'struct': (struct_sc, 0.35, 0.35)},
                neutral_mode='cont_trend_neutral', no_reinflate=True, use_risk_throttle=True, **common,
            ),
        }
        meta_dn_s[uname] = models_eval['RSI_Ensemble_DN']['daily_returns_1x']
        meta_ct_s[uname] = models_eval['RSI_Ensemble_ContTrend']['daily_returns_1x']
        all_results[uname] = {
            'label': cfg['label'], 'n_assets': len(data['symbols']), 'symbols': data['symbols'],
            'date_range': [str(data['dates'][0].date()), str(data['dates'][-1].date())],
            'oos_range': [str(meta_dn_s[uname].index[0].date()), str(meta_dn_s[uname].index[-1].date())],
            'cost_bps_1x': cfg['cost_bps_1x'], 'gpu_meta': gpu_meta,
            'models': {mn: {k: v for k, v in mr.items() if k != 'daily_returns_1x'} for mn, mr in models_eval.items()},
        }
        r_dn, r_ct = models_eval['RSI_Ensemble_DN']['cost1'], models_eval['RSI_Ensemble_ContTrend']['cost1']
        print(f'  => [{uname}] RSI_DN: SR={r_dn["sharpe"]:.2f} (2x={models_eval["RSI_Ensemble_DN"]["cost2"]["sharpe"]:.2f}) '
              f'Ann={r_dn["annual_return_pct"]:+.2f}% MDD={r_dn["max_drawdown_pct"]:.2f}% TO={r_dn["annual_turnover_x"]:.1f}x | '
              f'ContTrend: SR={r_ct["sharpe"]:.2f} Ann={r_ct["annual_return_pct"]:+.2f}% MDD={r_ct["max_drawdown_pct"]:.2f}%', flush=True)

    # Align on business/common dates starting 2019 (crypto contributes once active from 2021 via active-sleeve mean)
    df_dn = pd.DataFrame(meta_dn_s).sort_index()
    df_ct = pd.DataFrame(meta_ct_s).sort_index()
    # Restrict meta calendar to trading days where >=2 sleeves traded
    df_dn = df_dn.loc[df_dn.notna().sum(axis=1) >= 2]
    df_ct = df_ct.loc[df_ct.notna().sum(axis=1) >= 2]

    def _combine(df_r: pd.DataFrame) -> tuple[dict, pd.Series]:
        s_raw = df_r.mean(axis=1, skipna=True)
        rvol = s_raw.rolling(60, min_periods=20).std().shift(1) * math.sqrt(252.0)
        scale = (0.08 / rvol.clip(lower=0.02)).clip(upper=2.2).fillna(1.0)
        r_m = s_raw * scale
        eq = (1.0 + r_m).cumprod()
        ann_ret = float(eq.iloc[-1] ** (252.0 / max(len(r_m), 1)) - 1.0)
        sh = float((r_m.mean() / max(r_m.std(ddof=1), 1e-12)) * math.sqrt(252.0))
        mdd = float((eq / eq.cummax() - 1.0).min())
        cal = float(ann_ret / abs(mdd)) if mdd < -1e-6 else 0.0
        b22 = r_m[r_m.index.year == 2022]
        b22_ret = float((1.0 + b22).prod() - 1.0) * 100.0 if len(b22) >= 20 else 0.0
        b26 = r_m[r_m.index.year >= 2025]
        b26_ret = float((1.0 + b26).prod() - 1.0) * 100.0 if len(b26) >= 20 else 0.0
        return {
            'sharpe': round(sh, 4), 'annual_return_pct': round(ann_ret * 100.0, 2),
            'total_return_pct': round(float(eq.iloc[-1] - 1.0) * 100.0, 2),
            'max_drawdown_pct': round(mdd * 100.0, 2), 'calmar': round(cal, 3),
            'bear_2022_ret_pct': round(b22_ret, 2), 'recent_2025_2026_ret_pct': round(b26_ret, 2),
            'cross_asset_corr': df_r.corr().round(3).to_dict(),
        }, r_m

    meta_dn, ser_dn = _combine(df_dn)
    meta_ct, ser_ct = _combine(df_ct)

    ret_df = pd.DataFrame({
        'futures_dn': df_dn.get('global_futures'), 'equities_dn': df_dn.get('us_equities'),
        'etfs_dn': df_dn.get('global_etfs'), 'crypto_dn': df_dn.get('crypto_majors'),
        'meta_4asset_dn': ser_dn,
        'futures_cont': df_ct.get('global_futures'), 'equities_cont': df_ct.get('us_equities'),
        'etfs_cont': df_ct.get('global_etfs'), 'crypto_cont': df_ct.get('crypto_majors'),
        'meta_4asset_cont': ser_ct,
    })
    ret_df.to_csv(out_dir / 'multi_asset_xs_returns.csv')
    _plot_benchmark(df_dn, df_ct, ser_dn, ser_ct, all_results, out_dir / 'multi_asset_xs_benchmark.png')

    summary = {
        'generated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_sec': round(time.perf_counter() - t_all, 1),
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
        'universes': all_results,
        'meta_4asset_portfolio': {'dollar_neutral': meta_dn, 'cont_trend': meta_ct},
    }
    (out_dir / 'multi_asset_xs_results.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n[ALL DONE] Elapsed: {summary["elapsed_sec"]}s on {summary["gpu"]}', flush=True)
    print('=== FINAL_MULTI_ASSET_JSON_BEGIN ===')
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    print('=== FINAL_MULTI_ASSET_JSON_END ===')
    return summary


if __name__ == '__main__':
    run_all_multi_asset()
