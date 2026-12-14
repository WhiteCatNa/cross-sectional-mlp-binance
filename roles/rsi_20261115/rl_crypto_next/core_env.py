"""Core strictly-causal Binance Perpetual Futures MDP, Feature Panel, Correlation Preconditioner,
SqueezeGuard Simulator, V7 Reward Engine, and Canonical OOS Evaluator.

Strictly isolated inside `roles/rsi_20261115/rl_crypto_next/`. Reuses `causal_data.py` read-only.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

import numpy as np
import pandas as pd
import torch

from roles.rsi_20261115 import REFITS, ROOT
from roles.rsi_20261115.causal_data import build_causal_panel, protocol_metadata
from roles.rsi_20261115.multi_asset.paper_external_baselines import newey_west_alpha_test
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR

BARS_PER_DAY = 6
BARS_PER_YEAR = 365 * BARS_PER_DAY  # 2190 4h bars/year
PURGE_BARS = 7 * BARS_PER_DAY       # 42 bars = 7 days strict purge
WARMUP_BARS = 42 * BARS_PER_DAY     # 252 bars = 42 days warmup

MARKET_ODD_DIM = 40
MARKET_EVEN_DIM = 24
PORT_ODD_DIM = 2
PORT_EVEN_DIM = 6
STATE_ODD_DIM = MARKET_ODD_DIM + PORT_ODD_DIM    # 42
STATE_EVEN_DIM = MARKET_EVEN_DIM + PORT_EVEN_DIM  # 30


@dataclass(frozen=True)
class CryptoEnvConfig:
    """Configuration for CorrSqueezeCryptoEnv / CorrSqueezeDiffSim execution and risk projection."""

    rebalance_bars: int = 6
    target_vol_ann: float = 0.14
    max_gross: float = 2.0
    max_net: float = 0.50
    max_coin: float = 0.18
    deadband: float = 0.006
    deadband_mode: str = 'pre_ema'
    ema_alpha: float = 0.28
    zero_center: bool = True
    dd_throttle_start: float = 0.04
    dd_throttle_slope: float = 3.0
    dd_throttle_floor: float = 0.50
    vol_floor: float = 0.005
    vol_floor_rel: float = 0.75
    vol_power: float = 1.0
    squeeze_v6_mult: float = 0.85
    corr_lam: float = 0.45
    corr_window: int = 84
    conviction_knee: float = 0.10

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RewardConfigV7:
    """7-component + SqueezeTail + Effective-Breadth perpetual futures reward config."""

    preset: str = 'crypto_perp_v7'
    fee_rate: float = 0.0004
    impact_coef: float = 0.025
    dsr_eta: float = 0.01
    norm_eta: float = 0.02
    ret_clip: float = 4.0
    w_dsr: float = 1.0
    w_downside: float = 0.12
    w_dd_inc: float = 1.8
    w_dd_barrier: float = 0.30
    dd_barrier_mode: str = 'linear_capped'
    dd_barrier: float = 0.08
    dd_barrier_cap: float = 0.20
    pbrs_raw_dd: bool = True
    w_pbrs: float = 0.03
    pbrs_gamma: float = 0.99
    w_beta: float = 0.25
    beta_free: float = 0.15
    w_net: float = 0.25
    net_free: float = 0.15
    idle_mode: str = 'vol_util'
    w_idle: float = 0.08
    min_gross: float = 0.35
    min_vol_util: float = 0.45
    w_conc: float = 0.04
    w_to: float = 2.0
    funding_reward_mult: float = 1.0
    w_sq_tail: float = 0.15       # V7-H3: penalize single-coin extreme squeeze losses (> 3 sigma)
    sq_tail_z: float = 3.0
    w_eff_n: float = 0.015        # V7-H3: penalize low effective number of bets (breadth)
    eff_n_target_16: float = 6.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CryptoFoldSplit:
    """Strictly purged walk-forward fold boundaries on the 4h bar index."""

    refit: str
    train_start: int
    train_end: int
    val_start: int
    val_end: int
    test_start: int
    test_end: int
    purge_bars: int = PURGE_BARS

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CryptoMarketBundle:
    """Strictly causal 4h market bundle with ODD/EVEN features, v6 fast vol, and causal corr preconditioner inputs."""

    timestamps: pd.DatetimeIndex
    symbols: list[str]
    btc_idx: int
    alive: np.ndarray        # [T, N] bool
    ret1: np.ndarray         # [T, N] float32
    funding: np.ndarray      # [T, N] float32
    vol_ref: np.ndarray      # [T, N] float32 (v42)
    v6: np.ndarray           # [T, N] float32 (24h fast vol)
    btc_beta: np.ndarray     # [T, N] float32
    cov_shrunk: np.ndarray   # [T, N, N] float32 (42-bar shrunk covariance)
    X_odd: np.ndarray        # [T, N, 40] float32
    X_even: np.ndarray       # [T, N, 24] float32
    data_sha256: str


# ---------------------------------------------------------------------------
# Causal Feature & Covariance Construction Helpers
# ---------------------------------------------------------------------------

def _odd_rank_2d(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(np.where(valid, arr, np.nan))
    cnt = df.count(axis=1)
    ranked = (2.0 * df.rank(axis=1)).sub(cnt + 1.0, axis=0).div(cnt.clip(lower=1.0), axis=0)
    out = ranked.fillna(0.0).to_numpy(np.float32)
    return np.where(valid, out, 0.0).astype(np.float32)


def _even_rank_2d(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    return _odd_rank_2d(arr, valid)


def _ewma_2d(arr: np.ndarray, halflife: float) -> np.ndarray:
    alpha = 1.0 - math.exp(-math.log(2.0) / max(float(halflife), 1e-6))
    out = np.empty_like(arr, dtype=np.float32)
    out[0] = arr[0]
    for t in range(1, len(arr)):
        out[t] = alpha * arr[t] + (1.0 - alpha) * out[t - 1]
    return out


def _causal_last_nonzero(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    df = pd.DataFrame(np.where(np.abs(arr) > 1e-12, arr, np.nan))
    return df.ffill().fillna(0.0).to_numpy(np.float64)


def _rolling_shrunk_cov(r: np.ndarray, window: int, shrink: float = 0.35, var_floor: float = 0.005 ** 2) -> np.ndarray:
    """Exact causal rolling shrunk covariance [T, N, N] via prefix sums."""
    T, N = r.shape
    r64 = np.nan_to_num(r, nan=0.0).astype(np.float64)
    cs_r = np.zeros((T + 1, N), dtype=np.float64)
    cs_rr = np.zeros((T + 1, N, N), dtype=np.float64)
    cs_r[1:] = np.cumsum(r64, axis=0)
    cs_rr[1:] = np.cumsum(r64[:, :, None] * r64[:, None, :], axis=0)

    idx = np.arange(T)
    starts = np.maximum(0, idx - window + 1)
    cnt = (idx - starts + 1).astype(np.float64)[:, None, None]
    mean = (cs_r[idx + 1] - cs_r[starts]) / cnt[:, :, 0]
    e_xx = (cs_rr[idx + 1] - cs_rr[starts]) / cnt
    cov = e_xx - mean[:, :, None] * mean[:, None, :]
    diag = np.clip(np.diagonal(cov, axis1=1, axis2=2), var_floor, 1.0)
    diag_mat = np.zeros_like(cov)
    ar = np.arange(N)
    diag_mat[:, ar, ar] = diag
    shrunk = (1.0 - shrink) * cov + shrink * diag_mat
    return shrunk.astype(np.float32)


def compute_causal_corr_inv_panel(
    ret1: np.ndarray,
    alive: np.ndarray,
    *,
    lam: float = 0.45,
    window: int = 84,
) -> np.ndarray:
    """Precompute strictly causal shrunk correlation inverse P_corr[t, N, N] = ((1-lam) I + lam R_t)^{-1}.

    Strictly sign-even in `ret1` (uses r_i * r_j products only) and dead coins are isolated as identity.
    """
    T, N = ret1.shape
    if lam <= 1e-8:
        eye = np.eye(N, dtype=np.float32)[None, :, :]
        return np.broadcast_to(eye, (T, N, N)).copy()

    r64 = np.where(alive, np.nan_to_num(ret1, nan=0.0).astype(np.float64), 0.0)
    cs_r = np.zeros((T + 1, N), dtype=np.float64)
    cs_rr = np.zeros((T + 1, N, N), dtype=np.float64)
    cs_r[1:] = np.cumsum(r64, axis=0)
    cs_rr[1:] = np.cumsum(r64[:, :, None] * r64[:, None, :], axis=0)

    idx = np.arange(T)
    starts = np.maximum(0, idx - window + 1)
    cnt = (idx - starts + 1).astype(np.float64)[:, None, None]
    mean = (cs_r[idx + 1] - cs_r[starts]) / cnt[:, :, 0]
    e_xx = (cs_rr[idx + 1] - cs_rr[starts]) / cnt
    cov = e_xx - mean[:, :, None] * mean[:, None, :]

    var = np.clip(np.diagonal(cov, axis1=1, axis2=2), 1e-8, 1.0)
    inv_sd = 1.0 / np.sqrt(var)
    corr = cov * inv_sd[:, :, None] * inv_sd[:, None, :]
    # Mask dead coins so their cross-correlations are strictly 0 and diagonal is 1
    alive_f = alive.astype(np.float64)
    pair_mask = alive_f[:, :, None] * alive_f[:, None, :]
    corr = corr * pair_mask
    eye = np.eye(N, dtype=np.float64)[None, :, :]
    ar = np.arange(N)
    corr[:, ar, ar] = 1.0
    # Clip off-diagonals for numerical sanity before shrinkage
    corr = np.clip(corr, -0.99, 0.99)
    corr[:, ar, ar] = 1.0
    mat = (1.0 - float(lam)) * eye + float(lam) * corr
    inv_t = torch.linalg.inv(torch.from_numpy(mat.astype(np.float32)))
    inv_t = 0.5 * (inv_t + inv_t.transpose(-1, -2))
    return inv_t.numpy().astype(np.float32)


def _bundle_sha256(
    timestamps: pd.DatetimeIndex,
    symbols: list[str],
    ret1: np.ndarray,
    funding: np.ndarray,
    X_odd: np.ndarray,
    X_even: np.ndarray,
) -> str:
    h = hashlib.sha256()
    h.update('|'.join(symbols).encode('utf-8'))
    h.update(timestamps.as_unit('ns').asi8.tobytes())
    for arr in (ret1, funding, X_odd, X_even):
        h.update(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
    return h.hexdigest()


def build_crypto_bundle(
    *,
    symbols: list[str] | None = None,
    data_dir: Path | None = None,
    end_exclusive: str = '2026-09-01',
    cache_path: Path | None = None,
    force_rebuild: bool = False,
) -> CryptoMarketBundle:
    """Build or load strictly causal 4h Binance Perpetual Futures bundle."""
    if not force_rebuild and cache_path is not None and Path(cache_path).is_file():
        return load_crypto_bundle(cache_path=Path(cache_path))

    proto = protocol_metadata()
    syms = list(symbols) if symbols is not None else list(proto['trading_symbols'])
    if 'BTCUSDT' not in syms:
        raise ValueError('BTCUSDT must be in symbols')
    d_dir = Path(data_dir) if data_dir is not None else (ROOT / 'data')

    market, _ = build_causal_panel(syms, d_dir, end_exclusive=end_exclusive, use_causal_funding=True)
    timestamps = pd.DatetimeIndex(market.index)
    T, N = market.close.shape
    btc_idx = syms.index('BTCUSDT')
    alive = np.asarray(market.alive, dtype=bool)
    close = np.asarray(market.close, dtype=np.float64)
    funding_raw = np.where(alive, np.nan_to_num(np.asarray(market.funding, dtype=np.float64), nan=0.0), 0.0)

    lc = pd.DataFrame(np.where(alive & (close > 0), np.log(np.maximum(close, 1e-12)), np.nan), index=timestamps, columns=syms)
    r1_df = lc.diff().clip(-0.30, 0.30)
    ret1_raw = r1_df.fillna(0.0).to_numpy(np.float64)
    ret1 = np.where(alive, ret1_raw, 0.0).astype(np.float32)
    r1_clean_df = pd.DataFrame(np.where(alive, ret1_raw, np.nan), index=timestamps, columns=syms)

    # Strictly causal realized vols
    v6 = r1_clean_df.rolling(6, min_periods=3).std().clip(0.005, 0.60).fillna(0.005)
    v18 = r1_clean_df.rolling(18, min_periods=6).std().clip(0.005, 0.50).fillna(0.015)
    v42 = r1_clean_df.rolling(42, min_periods=12).std().clip(0.005, 0.50).fillna(0.015)
    v126 = r1_clean_df.rolling(126, min_periods=24).std().clip(0.005, 0.50).fillna(0.015)
    v252 = r1_clean_df.rolling(252, min_periods=42).std().clip(0.005, 0.50).fillna(0.015)
    v_ref_df = v42.clip(lower=0.005)
    vol_ref = np.where(alive, v_ref_df.to_numpy(np.float64), 0.015).astype(np.float32)
    v6_arr = np.where(alive, v6.to_numpy(np.float64), 0.015).astype(np.float32)

    # BTC beta & idiosyncratic return
    r_btc = r1_clean_df.iloc[:, btc_idx]
    btc_var = r_btc.rolling(126, min_periods=24).var().clip(lower=1e-6)
    btc_cov = r1_clean_df.rolling(126, min_periods=24).cov(r_btc)
    btc_beta_df = btc_cov.div(btc_var, axis=0).clip(-2.0, 4.0).fillna(1.0)
    btc_beta_df.iloc[:, btc_idx] = 1.0
    btc_beta = np.where(alive, btc_beta_df.to_numpy(np.float64), 1.0).astype(np.float32)
    idio_df = r1_clean_df.sub(btc_beta_df.mul(r_btc.fillna(0.0), axis=0))
    iv126 = idio_df.rolling(126, min_periods=24).std().clip(0.005, 0.50).fillna(0.015)

    def _tn(x) -> np.ndarray:
        arr = x.to_numpy(np.float64) if hasattr(x, 'to_numpy') else np.asarray(x, dtype=np.float64)
        return np.where(alive, np.nan_to_num(arr, nan=0.0), 0.0).astype(np.float32)

    # ---- SIGN-ODD MARKET CHANNELS (40) ----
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

    f_df = pd.DataFrame(funding_raw, index=timestamps, columns=syms)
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

    prem_raw = np.asarray(getattr(market, 'premium', np.zeros((T, N))), dtype=np.float64)
    prem_df = pd.DataFrame(np.where(alive, prem_raw, np.nan), index=timestamps, columns=syms).ffill(limit=6)
    prem_cur = _tn(np.tanh(prem_df / 0.002))
    prem_e6 = _tn(np.tanh(prem_df.ewm(span=6, adjust=False, min_periods=1).mean() / 0.002))
    prem_e42 = _tn(np.tanh(prem_df.ewm(span=42, adjust=False, min_periods=1).mean() / 0.002))
    rk_prem6 = _odd_rank_2d(prem_e6, alive)

    def _log_lsr(attr_name: str, scale: float = 1.0) -> np.ndarray:
        raw = getattr(market, attr_name, None)
        if raw is None:
            return np.zeros((T, N), dtype=np.float32)
        arr = np.asarray(raw, dtype=np.float64)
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
    btc_trend = np.repeat(moms[42][:, btc_idx:btc_idx + 1], N, axis=1)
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

    # ---- SIGN-EVEN MARKET CHANNELS (24) ----
    vrat_1 = _tn(np.tanh(np.log(v18 / v126)))
    vrat_2 = _tn(np.tanh(np.log(v42 / v252)))
    v_abs = _tn(np.tanh(np.log(v42 * math.sqrt(float(BARS_PER_YEAR)) / 0.80)))
    v_rk = _even_rank_2d(_tn(v42), alive)
    vofv = _tn(np.tanh(v6.rolling(18, min_periods=6).std() / v42 - 0.5))

    qv = np.asarray(getattr(market, 'quote_vol', np.zeros((T, N))), dtype=np.float64)
    qv_df = pd.DataFrame(np.where(alive & (qv > 0), np.log1p(np.maximum(qv, 0.0)), np.nan), index=timestamps, columns=syms)
    qv_z = qv_df.sub(qv_df.rolling(42, min_periods=12).mean()).div(qv_df.rolling(42, min_periods=12).std().clip(lower=0.1))
    qv_z_arr = _tn(np.tanh(qv_z / 2.0))
    qv_rk = _even_rank_2d(_tn(qv_df.fillna(0.0)), alive)

    def _oi_chg(span_bars: int) -> np.ndarray:
        oi_raw = np.asarray(getattr(market, 'oi_value', getattr(market, 'oi', np.zeros((T, N)))), dtype=np.float64)
        oi_df = pd.DataFrame(np.where(alive & (oi_raw > 0), np.log1p(np.maximum(oi_raw, 0.0)), np.nan), index=timestamps, columns=syms).ffill(limit=6)
        d_oi = oi_df - oi_df.shift(span_bars)
        return _tn(np.tanh(d_oi / 0.15))

    oi_d6 = _oi_chg(6)
    oi_d42 = _oi_chg(42)
    oi_rk = _even_rank_2d(oi_d42, alive)

    f_abs = _tn(np.tanh(np.abs(f_42_odd)))
    prem_abs = _tn(np.tanh(np.abs(prem_e6)))
    prem_rng = _tn(np.tanh(pd.DataFrame(np.where(alive, np.asarray(getattr(market, 'premium_hi', 0.0)) - np.asarray(getattr(market, 'premium_lo', 0.0)), np.nan)).fillna(0.0) / 0.004))
    lsr_conv = _tn(np.abs(ls_top_pos))

    def _xs_disp(arr: np.ndarray) -> np.ndarray:
        vals = np.where(alive, arr, np.nan)
        sd = np.nanstd(vals, axis=1, keepdims=True)
        sd = np.where(np.isfinite(sd), sd, 0.0)
        return np.where(alive, np.repeat(np.tanh((sd - 0.30) * 2.0), N, axis=1), 0.0).astype(np.float32)

    disp_m42 = _xs_disp(moms[42])
    disp_f42 = _xs_disp(f_42_odd)
    r_btc_s = pd.Series(ret1[:, btc_idx], index=timestamps)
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
    sha = _bundle_sha256(timestamps, syms, ret1, funding_arr, X_odd, X_even)

    bundle = CryptoMarketBundle(
        timestamps=timestamps,
        symbols=syms,
        btc_idx=btc_idx,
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
    if cache_path is not None:
        save_crypto_bundle(bundle, Path(cache_path))
    return bundle


def save_crypto_bundle(bundle: CryptoMarketBundle, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as f:
        np.savez(
            f,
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
        )
        tmp = f.name
    os.replace(tmp, path)


def load_crypto_bundle(
    *,
    symbols: list[str] | None = None,
    data_dir: Path | None = None,
    end_exclusive: str = '2026-09-01',
    cache_path: Path | None = None,
) -> CryptoMarketBundle:
    if cache_path is not None and Path(cache_path).is_file():
        with np.load(cache_path, allow_pickle=False) as z:
            syms = [str(s) for s in z['symbols'].tolist()]
            if symbols is None or syms == list(symbols):
                ts = pd.DatetimeIndex(pd.to_datetime(z['timestamps_ns']))
                v6 = np.asarray(z['v6'], dtype=np.float32) if 'v6' in z else np.asarray(z['vol_ref'], dtype=np.float32)
                alive_arr = np.asarray(z['alive'], dtype=bool)
                ret1_arr = np.asarray(z['ret1'], dtype=np.float32)
                cov_arr = (
                    np.asarray(z['cov_shrunk'], dtype=np.float32)
                    if 'cov_shrunk' in z
                    else _rolling_shrunk_cov(np.where(alive_arr, ret1_arr, np.nan), window=42, shrink=0.35, var_floor=0.005 ** 2)
                )
                return CryptoMarketBundle(
                    timestamps=ts,
                    symbols=syms,
                    btc_idx=int(z['btc_idx'][0]),
                    alive=alive_arr,
                    ret1=ret1_arr,
                    funding=np.asarray(z['funding'], dtype=np.float32),
                    vol_ref=np.asarray(z['vol_ref'], dtype=np.float32),
                    v6=v6,
                    btc_beta=np.asarray(z['btc_beta'], dtype=np.float32),
                    cov_shrunk=cov_arr,
                    X_odd=np.asarray(z['X_odd'], dtype=np.float32),
                    X_even=np.asarray(z['X_even'], dtype=np.float32),
                    data_sha256=str(z['data_sha256']),
                )
    return build_crypto_bundle(symbols=symbols, data_dir=data_dir, end_exclusive=end_exclusive, cache_path=cache_path)


def load_transfer_bundles_60_to_16(
    *,
    cache_dir: Path = BUNDLE_CACHE_DIR,
    end_exclusive: str = '2026-09-01',
    data_dir: Path | None = None,
) -> tuple[CryptoMarketBundle, CryptoMarketBundle, list[int]]:
    """Build or load aligned strictly-causal 60-coin training and 16-coin execution bundles."""
    proto = protocol_metadata()
    train_syms = list(proto['training_symbols'])
    exec_syms = list(proto['trading_symbols'])
    c60 = Path(cache_dir) / 'u60_binance_4h_bundle.npz'
    c16 = Path(cache_dir) / 'u16_binance_4h_bundle.npz'

    bundle_60 = load_crypto_bundle(symbols=train_syms, data_dir=data_dir, end_exclusive=end_exclusive, cache_path=c60)
    bundle_16 = load_crypto_bundle(symbols=exec_syms, data_dir=data_dir, end_exclusive=end_exclusive, cache_path=c16)
    if bundle_60.X_odd.shape[1] != len(train_syms) or bundle_16.X_odd.shape[1] != len(exec_syms):
        raise AssertionError(f'Shape mismatch: b60={bundle_60.X_odd.shape}, b16={bundle_16.X_odd.shape}')
    if not bundle_60.timestamps.equals(bundle_16.timestamps):
        raise AssertionError('60-coin and 16-coin 4h timestamp grids diverged')
    missing = [s for s in bundle_16.symbols if s not in bundle_60.symbols]
    if missing:
        raise AssertionError(f'Execution symbols missing from 60-coin panel: {missing}')
    exec_col_indices = [bundle_60.symbols.index(s) for s in bundle_16.symbols]
    return bundle_60, bundle_16, exec_col_indices


def compute_crypto_fold_splits(
    timestamps: pd.DatetimeIndex,
    refits: tuple[str, ...] = REFITS,
    *,
    purge_bars: int = PURGE_BARS,
    val_bars: int = 1095,
    warmup_bars: int = WARMUP_BARS,
    end_exclusive: str = '2026-09-01',
) -> list[CryptoFoldSplit]:
    """Build 6 strictly double-purged walk-forward splits (train | purge | val | purge | test)."""
    splits: list[CryptoFoldSplit] = []
    for fi, r_str in enumerate(refits):
        cut_ts = pd.Timestamp(r_str)
        stop_str = refits[fi + 1] if fi + 1 < len(refits) else end_exclusive
        stop_ts = pd.Timestamp(stop_str)
        test_start = int(timestamps.searchsorted(cut_ts, side='left'))
        test_end = int(timestamps.searchsorted(stop_ts, side='left'))
        val_end = max(warmup_bars + 2 * purge_bars + 64, test_start - purge_bars)
        val_start = max(warmup_bars + purge_bars + 32, val_end - val_bars)
        train_end = max(warmup_bars + 32, val_start - purge_bars)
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
# Shared Sign-Equivariant State & Projection Helpers
# ---------------------------------------------------------------------------

def build_portfolio_features_torch(
    w_prev: torch.Tensor,
    dw_prev: torch.Tensor,
    eq_dd: torch.Tensor,
    port_vol_ann: torch.Tensor,
    alive: torch.Tensor,
    *,
    step_sin: float,
    step_cos: float,
    target_vol_ann: float,
    max_coin: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct [B, N, 2] Sign-ODD and [B, N, 6] Sign-EVEN portfolio state features."""
    B, N = w_prev.shape
    scale_w = max(float(max_coin), 1e-4)
    odd_0 = (w_prev / scale_w).clamp(-1.5, 1.5) * alive
    odd_1 = (dw_prev / scale_w).clamp(-1.5, 1.5) * alive
    p_odd = torch.stack([odd_0, odd_1], dim=-1)

    abs_w = (torch.abs(w_prev) / scale_w).clamp(0.0, 1.5) * alive
    dd_feat = torch.tanh(eq_dd / 0.08)[:, None].expand(B, N) * alive
    vr_feat = torch.tanh((port_vol_ann / max(float(target_vol_ann), 1e-4)) - 1.0)[:, None].expand(B, N) * alive
    gross_feat = torch.tanh((torch.abs(w_prev).sum(dim=-1, keepdim=True) - 1.0)).expand(B, N) * alive
    s_sin = torch.full((B, N), float(step_sin), dtype=w_prev.dtype, device=w_prev.device) * alive
    s_cos = torch.full((B, N), float(step_cos), dtype=w_prev.dtype, device=w_prev.device) * alive
    p_even = torch.stack([abs_w, dd_feat, vr_feat, gross_feat, s_sin, s_cos], dim=-1)
    return p_odd, p_even


def compute_squeeze_eff_vol(
    v_ref: torch.Tensor,
    v6: torch.Tensor,
    alive: torch.Tensor,
    *,
    squeeze_v6_mult: float,
    vol_floor_rel: float,
    vol_floor: float,
) -> torch.Tensor:
    """Strictly sign-even SqueezeGuard volatility floor [B, N]."""
    B, N = v_ref.shape
    v = torch.clamp(v_ref, min=float(vol_floor))
    if float(squeeze_v6_mult) > 0.0:
        v = torch.maximum(v, float(squeeze_v6_mult) * torch.clamp(v6, min=float(vol_floor)))
    if float(vol_floor_rel) > 0.0:
        masked = torch.where(alive > 0.5, torch.clamp(v_ref, min=float(vol_floor)), torch.full_like(v_ref, float('nan')))
        med = torch.nanmedian(masked, dim=-1, keepdim=True).values
        med = torch.nan_to_num(med, nan=float(vol_floor))
        v = torch.maximum(v, float(vol_floor_rel) * med)
    return torch.where(alive > 0.5, v, torch.ones((B, N), dtype=v_ref.dtype, device=v_ref.device))


def project_weights_torch(
    score: torch.Tensor,
    w_prev: torch.Tensor,
    alive: torch.Tensor,
    v_eff: torch.Tensor,
    cov_t: torch.Tensor,
    p_corr_t: torch.Tensor | None,
    eq_dd: torch.Tensor,
    cfg: CryptoEnvConfig,
    *,
    apply_deadband: bool = True,
) -> torch.Tensor:
    """Shared differentiable & exact C0-capped portfolio weight projection (strictly sign-odd in score & w_prev)."""
    alive_f = (alive > 0.5).to(score.dtype)
    n_alive = alive_f.sum(dim=-1, keepdim=True).clamp(min=1.0)

    a_c = score * alive_f
    if cfg.zero_center:
        a_c = a_c - (a_c.sum(dim=-1, keepdim=True) / n_alive) * alive_f

    conviction = (torch.abs(a_c).sum(dim=-1, keepdim=True) / n_alive)
    conv_gate = torch.clamp(conviction / max(float(cfg.conviction_knee), 1e-6), max=1.0).squeeze(-1)

    if p_corr_t is not None and float(cfg.corr_lam) > 1e-8:
        a_p = torch.bmm(p_corr_t, a_c.unsqueeze(-1)).squeeze(-1) * alive_f
        if cfg.zero_center:
            a_p = a_p - (a_p.sum(dim=-1, keepdim=True) / n_alive) * alive_f
        # Preserve exact RMS conviction scale (sign-even multiplier => 0.00e+00 FP32 oddness preserved!)
        rms_c = torch.sqrt((a_c * a_c).sum(dim=-1, keepdim=True) / n_alive + 1e-12)
        rms_p = torch.sqrt((a_p * a_p).sum(dim=-1, keepdim=True) / n_alive + 1e-12)
        scale_match = torch.where(rms_p > 1e-9, rms_c / rms_p, torch.ones_like(rms_c))
        a_p = a_p * scale_match
    else:
        a_p = a_c

    w_risk = (a_p / torch.pow(v_eff, float(cfg.vol_power))) * alive_f
    if cfg.zero_center:
        w_risk = w_risk - (w_risk.sum(dim=-1, keepdim=True) / n_alive) * alive_f

    var_p = torch.einsum('bi,bij,bj->b', w_risk, cov_t, w_risk)
    vol_ann = torch.sqrt(var_p.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
    dd_scale = torch.clamp(
        1.0 - torch.relu(eq_dd - float(cfg.dd_throttle_start)) * float(cfg.dd_throttle_slope),
        min=float(cfg.dd_throttle_floor),
        max=1.0,
    )
    target_ann = float(cfg.target_vol_ann) * dd_scale * conv_gate
    w_target = w_risk * (target_ann / vol_ann.clamp(min=1e-4)).unsqueeze(-1) * alive_f

    alpha = float(cfg.ema_alpha)
    if apply_deadband and float(cfg.deadband) > 0.0:
        if cfg.deadband_mode == 'pre_ema':
            w_cand = torch.where(torch.abs(w_target - w_prev) < float(cfg.deadband), w_prev, w_target)
            w = (alpha * w_cand + (1.0 - alpha) * w_prev) * alive_f
        else:
            w_ema = alpha * w_target + (1.0 - alpha) * w_prev
            w = torch.where(torch.abs(w_ema - w_prev) < float(cfg.deadband), w_prev, w_ema) * alive_f
    else:
        w = (alpha * w_target + (1.0 - alpha) * w_prev) * alive_f

    # Hard C0 risk caps: coin <= max_coin, |net| <= max_net, gross <= max_gross
    max_coin = float(cfg.max_coin)
    max_net = float(cfg.max_net)
    max_gross = float(cfg.max_gross)
    for _ in range(2):
        w = torch.clamp(w, -max_coin, max_coin) * alive_f
        net = w.sum(dim=-1, keepdim=True)
        excess = net - torch.clamp(net, -max_net, max_net)
        w = w - (excess / n_alive) * alive_f
    w = torch.clamp(w, -max_coin, max_coin) * alive_f
    gross = torch.abs(w).sum(dim=-1, keepdim=True)
    w = w * torch.clamp(max_gross / gross.clamp(min=1e-8), max=1.0) * alive_f
    return w


# ---------------------------------------------------------------------------
# V7 Enhanced Perpetual Futures Reward Engine (Diff + Detached Parity)
# ---------------------------------------------------------------------------

@dataclass
class RewardState:
    ema_mean: torch.Tensor
    ema_m2: torch.Tensor
    peak: torch.Tensor
    equity: torch.Tensor
    prev_pot: torch.Tensor
    step_count: torch.Tensor

    @classmethod
    def zeros(cls, batch: int, device: torch.device) -> 'RewardState':
        return cls(
            ema_mean=torch.zeros(batch, dtype=torch.float32, device=device),
            ema_m2=torch.full((batch,), 1e-6, dtype=torch.float32, device=device),
            peak=torch.ones(batch, dtype=torch.float32, device=device),
            equity=torch.ones(batch, dtype=torch.float32, device=device),
            prev_pot=torch.zeros(batch, dtype=torch.float32, device=device),
            step_count=torch.zeros(batch, dtype=torch.float32, device=device),
        )

    def detach(self) -> 'RewardState':
        return RewardState(
            ema_mean=self.ema_mean.detach(),
            ema_m2=self.ema_m2.detach(),
            peak=self.peak.detach(),
            equity=self.equity.detach(),
            prev_pot=self.prev_pot.detach(),
            step_count=self.step_count.detach(),
        )


def reward_step_torch(
    state: RewardState,
    w_exec: torch.Tensor,
    w_prev: torch.Tensor,
    ret_t: torch.Tensor,
    funding_t: torch.Tensor,
    vol_ref_t: torch.Tensor,
    btc_beta_t: torch.Tensor,
    cov_t: torch.Tensor,
    alive_t: torch.Tensor,
    cfg: RewardConfigV7,
) -> tuple[torch.Tensor, RewardState, dict[str, torch.Tensor]]:
    """Differentiable V7 perpetual futures reward step (strictly sign-even under simultaneous -w, -ret, -funding)."""
    alive_f = (alive_t > 0.5).to(w_exec.dtype)
    n_alive = alive_f.sum(dim=-1).clamp(min=1.0)
    dw_abs = torch.abs(w_exec - w_prev) * alive_f

    price_pnl = torch.sum(w_exec * ret_t, dim=-1)
    fund_pnl = -float(cfg.funding_reward_mult) * torch.sum(w_exec * funding_t, dim=-1)
    fee_cost = float(cfg.fee_rate) * torch.sum(dw_abs, dim=-1)
    impact_cost = float(cfg.impact_coef) * torch.sum(vol_ref_t * torch.pow(dw_abs + 1e-12, 1.5), dim=-1)
    net_ret = price_pnl + fund_pnl - fee_cost - impact_cost

    # Mixed DSR core (45% Moody-Saffell + 55% normalized return)
    eta_d = float(cfg.dsr_eta)
    eta_n = float(cfg.norm_eta)
    prev_mean = state.ema_mean
    prev_m2 = state.ema_m2.clamp(min=1e-6)
    prev_var = torch.clamp(prev_m2 - prev_mean * prev_mean, min=1e-6)
    denom_std = torch.sqrt(prev_var + 1e-6)
    norm_r = torch.clamp((net_ret - prev_mean) / denom_std, -float(cfg.ret_clip), float(cfg.ret_clip))
    dsr_approx = (prev_m2 * net_ret - 0.5 * prev_mean * net_ret * net_ret) / torch.pow(prev_var + 1e-6, 1.5)
    dsr_approx = torch.clamp(dsr_approx, -float(cfg.ret_clip), float(cfg.ret_clip))
    dsr_core = 0.45 * dsr_approx + 0.55 * norm_r

    new_mean = (1.0 - eta_d) * prev_mean + eta_d * net_ret.detach()
    new_m2 = (1.0 - eta_n) * prev_m2 + eta_n * (net_ret.detach() * net_ret.detach())

    # Asymmetric downside & drawdown shaping
    downside_pen = float(cfg.w_downside) * torch.pow(torch.relu(-norm_r), 2.0)
    new_eq = torch.clamp(state.equity * (1.0 + net_ret), min=0.05)
    new_peak = torch.maximum(state.peak, new_eq)
    prev_dd = torch.clamp(1.0 - state.equity / state.peak.clamp(min=1e-4), min=0.0)
    new_dd = torch.clamp(1.0 - new_eq / new_peak.clamp(min=1e-4), min=0.0)
    dd_inc_pen = float(cfg.w_dd_inc) * torch.relu(new_dd - prev_dd)
    dd_excess = torch.clamp(new_dd - float(cfg.dd_barrier), min=0.0, max=float(cfg.dd_barrier_cap))
    dd_barrier_pen = float(cfg.w_dd_barrier) * dd_excess

    new_pot = -new_dd
    pbrs_dd = float(cfg.w_pbrs) * (float(cfg.pbrs_gamma) * new_pot - state.prev_pot)

    # Neutrality (net dollar & BTC beta)
    net_exp = torch.sum(w_exec, dim=-1)
    beta_exp = torch.sum(w_exec * btc_beta_t, dim=-1)
    net_pen = float(cfg.w_net) * torch.pow(torch.relu(torch.abs(net_exp) - float(cfg.net_free)), 2.0)
    beta_pen = float(cfg.w_beta) * torch.pow(torch.relu(torch.abs(beta_exp) - float(cfg.beta_free)), 2.0)

    # Vol-utilization idle floor & Herfindahl concentration
    port_var = torch.einsum('bi,bij,bj->b', w_exec, cov_t, w_exec)
    port_vol_ann = torch.sqrt(port_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
    vol_util = port_vol_ann / 0.14
    idle_pen = float(cfg.w_idle) * torch.pow(torch.relu(float(cfg.min_vol_util) - vol_util), 2.0)
    conc_pen = float(cfg.w_conc) * torch.sum(w_exec * w_exec, dim=-1)

    # Economic turnover drag
    to_drag_pen = float(cfg.w_to) * (fee_cost + impact_cost)

    # V7-H3: Single-coin extreme squeeze tail loss & effective breadth floor (strictly sign-even!)
    coin_loss = torch.relu(-w_exec * ret_t - float(cfg.sq_tail_z) * vol_ref_t * torch.abs(w_exec))
    sq_tail_pen = float(cfg.w_sq_tail) * (torch.sum(coin_loss * coin_loss, dim=-1) * 1e4)

    l1 = torch.sum(torch.abs(w_exec), dim=-1)
    l2 = torch.sum(w_exec * w_exec, dim=-1) + 1e-6
    eff_n = (l1 * l1) / l2
    target_eff = float(cfg.eff_n_target_16) * (n_alive / 16.0)
    eff_n_pen = float(cfg.w_eff_n) * torch.pow(torch.relu(target_eff - eff_n), 2.0)

    total = (
        float(cfg.w_dsr) * dsr_core
        - downside_pen
        - dd_inc_pen
        - dd_barrier_pen
        + pbrs_dd
        - net_pen
        - beta_pen
        - idle_pen
        - conc_pen
        - to_drag_pen
        - sq_tail_pen
        - eff_n_pen
    )

    next_state = RewardState(
        ema_mean=new_mean,
        ema_m2=new_m2,
        peak=new_peak.detach(),
        equity=new_eq.detach(),
        prev_pot=new_pot.detach(),
        step_count=state.step_count + 1.0,
    )
    comps = {
        'net_ret': net_ret,
        'dsr_core': float(cfg.w_dsr) * dsr_core,
        'downside_pen': -downside_pen,
        'dd_inc_pen': -dd_inc_pen,
        'dd_barrier_pen': -dd_barrier_pen,
        'pbrs_dd': pbrs_dd,
        'net_beta_pen': -(net_pen + beta_pen),
        'idle_conc_pen': -(idle_pen + conc_pen),
        'to_drag_pen': -to_drag_pen,
        'sq_tail_pen': -sq_tail_pen,
        'eff_n_pen': -eff_n_pen,
    }
    return total, next_state, comps


# ---------------------------------------------------------------------------
# Vectorized Rollout & Evaluation Environments
# ---------------------------------------------------------------------------

class CorrSqueezeCryptoEnv:
    """Vectorized batched Binance perpetual futures MDP with SqueezeGuard + CorrPreconditioning."""

    def __init__(
        self,
        bundle: CryptoMarketBundle,
        *,
        env_cfg: CryptoEnvConfig | None = None,
        reward_cfg: RewardConfigV7 | None = None,
        device: torch.device | str = 'cpu',
    ) -> None:
        self.bundle = bundle
        self.env_cfg = env_cfg or CryptoEnvConfig()
        self.reward_cfg = reward_cfg or RewardConfigV7()
        self.device = torch.device(device)

        self.alive = torch.tensor(bundle.alive, dtype=torch.bool, device=self.device)
        self.ret1 = torch.tensor(bundle.ret1, dtype=torch.float32, device=self.device)
        self.funding = torch.tensor(bundle.funding, dtype=torch.float32, device=self.device)
        self.vol_ref = torch.tensor(bundle.vol_ref, dtype=torch.float32, device=self.device)
        self.v6 = torch.tensor(bundle.v6, dtype=torch.float32, device=self.device)
        self.btc_beta = torch.tensor(bundle.btc_beta, dtype=torch.float32, device=self.device)
        self.cov_shrunk = torch.tensor(bundle.cov_shrunk, dtype=torch.float32, device=self.device)
        self.X_odd = torch.tensor(bundle.X_odd, dtype=torch.float32, device=self.device)
        self.X_even = torch.tensor(bundle.X_even, dtype=torch.float32, device=self.device)

        p_corr_np = compute_causal_corr_inv_panel(
            bundle.ret1,
            bundle.alive,
            lam=float(self.env_cfg.corr_lam),
            window=int(self.env_cfg.corr_window),
        )
        self.p_corr = torch.tensor(p_corr_np, dtype=torch.float32, device=self.device)
        self.T, self.N = self.ret1.shape

    def build_obs(
        self,
        t_idx: torch.Tensor,
        w_prev: torch.Tensor,
        dw_prev: torch.Tensor,
        eq_dd: torch.Tensor,
        port_vol_ann: torch.Tensor,
        step_offset: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = w_prev.shape[0]
        alive_t = self.alive[t_idx].to(w_prev.dtype)
        m_odd = self.X_odd[t_idx]
        m_even = self.X_even[t_idx]
        if m_odd.ndim == 2:
            m_odd = m_odd.unsqueeze(0).expand(B, -1, -1)
            m_even = m_even.unsqueeze(0).expand(B, -1, -1)
        if alive_t.ndim == 1:
            alive_t = alive_t.unsqueeze(0).expand(B, -1)

        k_cyc = max(int(self.env_cfg.rebalance_bars), 1)
        phase = float((int(step_offset.flatten()[0].item()) if step_offset.numel() > 0 else 0) % k_cyc)
        ang = 2.0 * math.pi * phase / float(k_cyc)
        p_odd, p_even = build_portfolio_features_torch(
            w_prev,
            dw_prev,
            eq_dd,
            port_vol_ann,
            alive_t,
            step_sin=math.sin(ang),
            step_cos=math.cos(ang),
            target_vol_ann=self.env_cfg.target_vol_ann,
            max_coin=self.env_cfg.max_coin,
        )
        return torch.cat([m_odd, p_odd], dim=-1), torch.cat([m_even, p_even], dim=-1)


def deterministic_rollout_v7_actor(
    env: CorrSqueezeCryptoEnv,
    actor: torch.nn.Module,
    start_bar: int,
    end_bar: int,
    *,
    init_bar_offset: int = 0,
    log_gates: bool = False,
) -> tuple[np.ndarray, dict]:
    """Run strictly causal deterministic evaluation on `env` across `[start_bar, end_bar)`."""
    was_training = actor.training
    actor.eval()
    T_seg = end_bar - start_bar
    w_hist = np.zeros((T_seg, env.N), dtype=np.float32)

    w_prev = torch.zeros((1, env.N), dtype=torch.float32, device=env.device)
    dw_prev = torch.zeros_like(w_prev)
    rw_state = RewardState.zeros(1, env.device)
    r_cfg = env.reward_cfg
    e_cfg = env.env_cfg

    comp_acc: dict[str, list[float]] = {}
    gate_acc: list[np.ndarray] = []

    with torch.no_grad():
        for local_t, t in enumerate(range(start_bar, end_bar)):
            t_obs = t
            t_ret = min(t + 1, env.T - 1)
            eq_dd = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
            cov_t = env.cov_shrunk[t_obs].unsqueeze(0)
            p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
            s_off = torch.tensor([t_obs - init_bar_offset], device=env.device)
            s_odd, s_even = env.build_obs(torch.tensor(t_obs, device=env.device), w_prev, dw_prev, eq_dd, port_vol, s_off)

            out = actor(s_odd, s_even)
            mu = out[0] if isinstance(out, tuple) else out
            if log_gates and hasattr(actor, 'last_gates') and actor.last_gates is not None:
                gate_acc.append(actor.last_gates.detach().cpu().numpy()[0])

            should_reb = (local_t % max(int(e_cfg.rebalance_bars), 1)) == 0
            alive_t = env.alive[t_obs].unsqueeze(0).to(torch.float32)
            if should_reb:
                v_eff = compute_squeeze_eff_vol(
                    env.vol_ref[t_obs].unsqueeze(0),
                    env.v6[t_obs].unsqueeze(0),
                    alive_t,
                    squeeze_v6_mult=e_cfg.squeeze_v6_mult,
                    vol_floor_rel=e_cfg.vol_floor_rel,
                    vol_floor=e_cfg.vol_floor,
                )
                w_exec = project_weights_torch(
                    torch.tanh(mu),
                    w_prev,
                    alive_t,
                    v_eff,
                    cov_t,
                    env.p_corr[t_obs].unsqueeze(0),
                    eq_dd,
                    e_cfg,
                    apply_deadband=True,
                )
            else:
                w_exec = w_prev * alive_t

            w_hist[local_t] = w_exec[0].cpu().numpy()

            rew, rw_state, comps = reward_step_torch(
                rw_state,
                w_exec,
                w_prev,
                env.ret1[t_ret].unsqueeze(0),
                env.funding[t_ret].unsqueeze(0),
                env.vol_ref[t_obs].unsqueeze(0),
                env.btc_beta[t_obs].unsqueeze(0),
                cov_t,
                alive_t,
                r_cfg,
            )
            for ck, cv in comps.items():
                comp_acc.setdefault(ck, []).append(float(cv.item()))
            comp_acc.setdefault('total_reward', []).append(float(rew.item()))
            dw_prev = w_exec - w_prev
            w_prev = w_exec

    if was_training:
        actor.train()

    tot_arr = np.asarray(comp_acc.get('total_reward', [0.0]), dtype=np.float64)
    var_tot = max(float(np.var(tot_arr)), 1e-12)
    telem_mean: dict[str, float] = {}
    var_shares: dict[str, float] = {}
    for ck, arr_l in comp_acc.items():
        v = np.asarray(arr_l, dtype=np.float64)
        telem_mean[ck] = round(float(np.mean(v)), 5)
        if ck not in ('total_reward', 'net_ret') and len(v) > 2:
            cov_t_c = float(np.cov(v, tot_arr)[0, 1]) if var_tot > 1e-12 else 0.0
            var_shares[ck] = round(cov_t_c / var_tot, 4)

    info: dict = {
        'telem_mean': telem_mean,
        'var_shares': var_shares,
    }
    if gate_acc:
        g_mean = np.mean(np.stack(gate_acc, axis=0), axis=0)
        info['gate_mean'] = [round(float(x), 4) for x in g_mean]
    return w_hist, info


# ---------------------------------------------------------------------------
# Canonical OOS Evaluator (1x/2x/3x, Breadth, Subperiods, Newey-West Alpha)
# ---------------------------------------------------------------------------

def _calc_metrics_for_cost(
    we: np.ndarray,
    r_oos: np.ndarray,
    f_oos: np.ndarray,
    sig_oos: np.ndarray,
    btc_oos: np.ndarray,
    ts_oos: pd.DatetimeIndex,
    cost_mult: float,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
) -> dict:
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw_abs = np.abs(we - wp)
    price_bar = np.sum(we * r_oos, axis=1)
    fund_bar = -np.sum(we * f_oos, axis=1)
    fee_bar = float(cost_mult) * float(fee_rate) * np.sum(dw_abs, axis=1)
    imp_bar = float(cost_mult) * float(impact_coef) * np.sum(sig_oos * (dw_abs ** 1.5), axis=1)
    nr = price_bar + fund_bar - fee_bar - imp_bar

    sd4 = float(np.std(nr, ddof=1)) if len(nr) > 2 else 0.0
    sr4 = float(np.mean(nr) / sd4 * math.sqrt(float(BARS_PER_YEAR))) if sd4 > 1e-12 else 0.0

    # Daily compounded series for Newey-West Ex-BTC Alpha SR & MDD
    df_d = pd.DataFrame({'p': nr, 'b': btc_oos}, index=ts_oos)
    d_ret = df_d.resample('1D').apply(lambda x: float(np.prod(1.0 + x) - 1.0)).dropna()
    rp_d = d_ret['p'].to_numpy(np.float64)
    rb_d = d_ret['b'].to_numpy(np.float64)
    sd1 = float(np.std(rp_d, ddof=1)) if len(rp_d) > 2 else 0.0
    sr1d = float(np.mean(rp_d) / sd1 * math.sqrt(365.0)) if sd1 > 1e-12 else 0.0
    nw = newey_west_alpha_test(rp_d, rb_d) if len(rp_d) >= 10 else {'alpha_ann': 0.0, 't_alpha_nw': 0.0, 'p_alpha_nw': 1.0, 'beta': 0.0}
    a_sr = float(nw.get('alpha_ann', 0.0) / max(sd1 * math.sqrt(365.0), 1e-8)) if 'resid_sd_ann' not in nw else float(nw['alpha_ann'] / max(float(nw['resid_sd_ann']), 1e-8))
    # Match exact Newey-West residual Sharpe definition
    beta = float(nw.get('beta', 0.0))
    resid_d = rp_d - beta * rb_d
    r_sd = float(np.std(resid_d, ddof=1)) if len(resid_d) > 2 else 0.0
    alpha_sr_d = float(np.mean(resid_d) / r_sd * math.sqrt(365.0)) if r_sd > 1e-12 else 0.0

    eq = np.cumprod(np.maximum(1.0 + nr, 1e-6))
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    mdd_pct = float(np.min(dd) * 100.0)
    tot_ret_pct = float((eq[-1] - 1.0) * 100.0)
    years = float(len(nr)) / float(BARS_PER_YEAR)
    ann_ret_pct = float(((eq[-1] ** (1.0 / max(years, 1e-4))) - 1.0) * 100.0)
    ann_vol_pct = float(sd4 * math.sqrt(float(BARS_PER_YEAR)) * 100.0)
    calmar = float(ann_ret_pct / max(-mdd_pct, 1e-4))
    ann_to = float(np.sum(dw_abs) / max(years, 1e-4))

    return {
        'sharpe_4h': round(sr4, 4),
        'sharpe_1d': round(sr1d, 4),
        'ex_btc_alpha_sharpe_1d': round(alpha_sr_d, 4),
        'newey_west_ex_btc': {k: round(float(v), 5) if isinstance(v, (int, float, np.floating)) else v for k, v in nw.items()},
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
        'bars_4h': int(len(nr)),
    }


def eval_crypto_weight_matrix(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
    extra_caps: dict | None = None,
) -> dict:
    """Strict canonical 1x/2x/3x OOS accounting with breadth, Bear, subperiods, and C0 bias audit."""
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_idx = np.maximum(oix - 1, 0)
    we = np.asarray(weights_4h[prev_idx], dtype=np.float64)
    if oix[0] == 0:
        we[0] = 0.0

    r_oos = np.asarray(bundle.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle.vol_ref[prev_idx], dtype=np.float64)
    btc_oos = r_oos[:, bundle.btc_idx]
    ts_oos = ts[oix]

    c1 = _calc_metrics_for_cost(we, r_oos, f_oos, sig_oos, btc_oos, ts_oos, 1.0, fee_rate, impact_coef)
    c2 = _calc_metrics_for_cost(we, r_oos, f_oos, sig_oos, btc_oos, ts_oos, 2.0, fee_rate, impact_coef)

    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw_abs = np.abs(we - wp)
    gross_bar = np.sum(we * r_oos - we * f_oos, axis=1)
    cost_1x_bar = float(fee_rate) * np.sum(dw_abs, axis=1) + float(impact_coef) * np.sum(sig_oos * (dw_abs ** 1.5), axis=1)

    def _sr4(arr: np.ndarray) -> float:
        sd = float(np.std(arr, ddof=1)) if len(arr) > 2 else 0.0
        return float(np.mean(arr) / sd * math.sqrt(float(BARS_PER_YEAR))) if sd > 1e-12 else 0.0

    sr_0x = _sr4(gross_bar)
    sr_3x = _sr4(gross_bar - 3.0 * cost_1x_bar)
    slope = float(_sr4(gross_bar) - c1['sharpe_4h'])
    be_x = float(sr_0x / max(slope, 1e-8)) if sr_0x > 0 else 0.0

    # Coin attribution & leave-top-k-out breadth
    coin_net = np.sum(we * r_oos - we * f_oos - (float(fee_rate) * dw_abs + float(impact_coef) * sig_oos * (dw_abs ** 1.5)), axis=0)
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
        c_k = float(fee_rate) * np.sum(dw_k, axis=1) + float(impact_coef) * np.sum(sig_oos[:, keep] * (dw_k ** 1.5), axis=1)
        return round(_sr4(gr_k - float(mult) * c_k), 4)

    ranked_coins = sorted(range(len(bundle.symbols)), key=lambda j: coin_net[j], reverse=True)
    trx_idx = bundle.symbols.index('TRXUSDT') if 'TRXUSDT' in bundle.symbols else ranked_coins[0]
    xrp_idx = bundle.symbols.index('XRPUSDT') if 'XRPUSDT' in bundle.symbols else ranked_coins[-1]

    # Per-fold & Bear Regime (2025-09-01..2026-09-01) & 6 subperiods
    nr_1x_bar = gross_bar - cost_1x_bar
    per_fold_sr: dict[str, float] = {}
    for fi, r_str in enumerate(REFITS):
        s_ts = pd.Timestamp(r_str)
        e_ts = pd.Timestamp(REFITS[fi + 1]) if fi + 1 < len(REFITS) else pd.Timestamp(end)
        m = (ts_oos >= s_ts) & (ts_oos < e_ts)
        per_fold_sr[r_str] = round(_sr4(nr_1x_bar[m]), 4) if np.any(m) else 0.0

    bear_m = (ts_oos >= pd.Timestamp('2025-09-01')) & (ts_oos < pd.Timestamp(end))
    bear_sr = round(_sr4(nr_1x_bar[bear_m]), 4) if np.any(bear_m) else 0.0

    subperiods_spec = [
        ('24H1', '2024-01-01', '2024-07-01'),
        ('24H2', '2024-07-01', '2025-01-01'),
        ('25H1', '2025-01-01', '2025-07-01'),
        ('25H2', '2025-07-01', '2026-01-01'),
        ('26H1', '2026-01-01', '2026-07-01'),
        ('26JulAug', '2026-07-01', '2026-09-01'),
    ]
    subperiods_6: dict[str, dict] = {}
    nr_2x_bar = gross_bar - 2.0 * cost_1x_bar
    for sp_name, s0, s1 in subperiods_spec:
        m = (ts_oos >= pd.Timestamp(s0)) & (ts_oos < pd.Timestamp(s1))
        if np.any(m):
            eq_s = np.cumprod(np.maximum(1.0 + nr_1x_bar[m], 1e-6))
            pk_s = np.maximum.accumulate(eq_s)
            f_sub = np.sum(-np.sum(we[m] * f_oos[m], axis=1)) * 100.0
            subperiods_6[sp_name] = {
                'sharpe_4h_1x': round(_sr4(nr_1x_bar[m]), 4),
                'sharpe_4h_2x': round(_sr4(nr_2x_bar[m]), 4),
                'ret_pct_1x': round(float((eq_s[-1] - 1.0) * 100.0), 2),
                'funding_pnl_pct': round(float(f_sub), 2),
                'mdd_pct_1x': round(float(np.min(eq_s / pk_s - 1.0) * 100.0), 2),
                'bars_4h': int(np.sum(m)),
            }

    # C0 & bias audit
    dead_max = float(np.max(np.abs(we[~bundle.alive[prev_idx]]))) if np.any(~bundle.alive[prev_idx]) else 0.0
    pre_oos_max = float(np.max(np.abs(weights_4h[ts < pd.Timestamp(start)]))) if np.any(ts < pd.Timestamp(start)) else 0.0
    audit = {
        'dead_coin_max_abs_w': round(dead_max, 8),
        'pre_oos_max_abs_w': round(pre_oos_max, 8),
        'max_coin_abs': round(float(np.max(np.abs(we))), 4),
        'max_gross': round(float(np.max(np.sum(np.abs(we), axis=1))), 4),
        'max_abs_net': round(float(np.max(np.abs(np.sum(we, axis=1)))), 4),
        'mean_gross': round(float(np.mean(np.sum(np.abs(we), axis=1))), 4),
        'pct_long_bars': round(float(np.mean(np.sum(we, axis=1) > 0) * 100.0), 2),
        'min_fold_end_gross': round(float(min(np.sum(np.abs(we[np.flatnonzero((ts_oos >= pd.Timestamp(r)) & (ts_oos < (pd.Timestamp(REFITS[i + 1]) if i + 1 < len(REFITS) else pd.Timestamp(end))))[-1]])) for i, r in enumerate(REFITS))), 4),
    }
    if extra_caps:
        audit.update(extra_caps)

    return {
        'cost1': c1,
        'cost2': c2,
        'bear_sr_1x': bear_sr,
        'subwindows': {'bear_2025_09_to_2026_09': {'sharpe_4h_1x': bear_sr}},
        'risk_and_bias_audit': audit,
        'coin_attr': coin_attr,
        'stress_and_breadth': {
            'sharpe_4h_0x': round(sr_0x, 4),
            'sharpe_4h_3x': round(sr_3x, 4),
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
