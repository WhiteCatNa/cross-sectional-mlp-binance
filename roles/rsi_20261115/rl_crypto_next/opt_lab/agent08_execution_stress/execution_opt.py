"""Opt-08: Strictly Causal Execution Microstructure, Friction Stress & Optimal Trade-Throttling.

Isolated inside `roles/rsi_20261115/rl_crypto_next/opt_lab/agent08_execution_stress/`.
Uses ONLY frozen `<= 2026-09-01` bundles and checkpoints (read-only).

Implements:
1. Causal 4h Binance Perpetual Quote-Volume / ADV liquidity panel (`load_causal_4h_quote_vol`).
2. Exact Latency Decay Curve (`+0h / +1h / +2h / +4h / +8h` on 1h grid and `+0 / +4h / +8h` on 4h grid).
3. Adverse Impact & Crash-Liquidity Stress:
   - Dynamic vol-scaled nonlinear impact: `base_impact * (vol_t / causal_median_vol_t) * |dw|^1.5`
   - Crash-liquidity stress (turbulence spread widening + vol-spike superlinear impact + liquidity drought)
   - Real Binance per-coin ADV / quote-volume Almgren-Chriss AUM capacity curve (`$1M / $5M / $25M` + full grid)
4. Causal Optimal Trade-Throttling Layer (`apply_causal_trade_throttle`):
   - Hard L1 no-trade band (`|w_target - w_prev| < tau * scale => hold`)
   - Davis-Norman Proximal L1 boundary-projection band (`w_prev + sign(dw) * max(0, |dw| - tau * scale)`)
   - Garleanu-Pedersen Convex Partial-Trade Blending (`w_prev + gamma * sign(dw) * max(0, |dw| - tau * scale)`)
   - Hard C0 risk projection (`max_coin<=0.18, max_gross<=2.0, max_abs_net<=0.05, dead==0, pre_oos==0`)
5. Exact Invariants (0.00e+00 prefix causality, 0.00e+00 FP32 sign-odd, <1e-5 coin-perm) + Block-Bootstrap CI & DSR.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from roles.rsi_20261115 import REFITS, ROOT
from roles.rsi_20261115.causal_data import build_causal_panel, protocol_metadata
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoMarketBundle,
    eval_crypto_weight_matrix,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h import DEFAULT_1H_BUNDLE_PATH
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    HourlyMarketBundle,
    eval_crypto_1h_weight_matrix,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import (
    load_weights_4h_from_npz,
    upsample_4h_weights_causal,
)

OPT08_DIR = Path(__file__).resolve().parent

CHAMPION_PATHS: dict[str, Path] = {
    'V16_Fam1': NEXT_CKPT_ROOT / 'v16' / 'V16_Fam1_GrandApex_StreamNorm_W4Laws_S36_24h_oos.npz',
    'V16_WtEns': NEXT_CKPT_ROOT / 'v16' / 'V16_WtEns_48S_ValGated_InvCorrDD_NoDoubleBrake_oos.npz',
    'PreReg_40F': NEXT_CKPT_ROOT / 'v16' / 'V7toV16_PreReg_AllInclusive_40F_GatedInvCorrDD_oos.npz',
    'Hier2L_Unscaled': NEXT_CKPT_ROOT / 'v16' / 'V7toV16_GrandApex_Hier2L_Unscaled_UltraLowMDD_oos.npz',
    'Hier2L_Balanced_8p5': NEXT_CKPT_ROOT / 'v16' / 'V7toV16_GrandApex_Hier2L_PreStagV6_Balanced_8p5_oos.npz',
    'Hier2L_Growth_12p0': NEXT_CKPT_ROOT / 'v16' / 'V7toV16_GrandApex_Hier2L_PreStagV6_Growth_12p0_oos.npz',
    'Stag12_Grow_12p2': NEXT_CKPT_ROOT / 'v16' / 'V7toV16_GrandApex_Stag12_DVolCorr_Grow_12p2_oos.npz',
}

SECONDARY_CHAMPION_PATHS: dict[str, Path] = {
    'V15_Fam1': NEXT_CKPT_ROOT / 'v15' / 'V15_Fam1_StreamNorm_W4Laws_ValFiLM_24h_oos.npz',
}


@dataclass(frozen=True)
class TradeThrottleConfig:
    """Configuration for strictly causal, sign-odd optimal trade throttling."""

    band_mode: str = 'firm_blend'   # 'hard' | 'prox' | 'firm' | 'hard_blend' | 'prox_blend' | 'firm_blend'
    scale_mode: str = 'gross'       # 'abs' | 'gross' | 'vol_gross'
    tau: float = 0.35               # Coin-level band threshold (in scale units)
    gamma: float = 0.80             # Convex trade-rate / blending factor in (0, 1]
    firm_ratio: float = 2.0         # SCAD/Firm upper linear-ramp multiple (tau_hi = firm_ratio * tau)
    derisk_band_mult: float = 0.30  # Tighter band for risk-reducing trades (|w_tgt| < |w_prev|), strictly sign-even
    sign_flip_bypass: bool = True   # Never trap coin on wrong sign when w_tgt * w_prev < 0 (strictly sign-even)
    gross_cut_bypass: float = 0.90  # Bypass throttling on VolCeil emergency gross cuts (gt < ratio * gp)
    port_tau: float = 0.0           # Optional portfolio-level L1 deadband fraction of gross_ref
    vol_band_power: float = 0.0     # Optional exponent on causal (vol_t / median_vol_t) in vol_gross mode
    part_cap_aum: float = 0.0       # Reference AUM ($) for causal liquidity participation cap (0 disables)
    part_cap_frac: float = 0.10     # Max single-bar participation of effective 4h quote vol (1.5x on emergency)
    ex_ante_vol_norm_ann: float = 0.0  # Optional causal ex-ante vol target (e.g., 0.04 on unscaled V16_WtEns to tame kurtosis)
    net_proj_mode: str = 'heavy_side'  # 'heavy_side' (shrinks overweight leg only) | 'uniform'
    max_coin: float = 0.18
    max_gross: float = 2.0
    max_net: float = 0.05           # Charter hard C0 cap: max_abs_net <= 0.05
    zero_center_target: bool = False  # Exact alive-coin zero-centering of target before throttling
    zero_center_output: bool = False  # Optional exact 0.0000 zero-centering on output

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Single locked uniform Round-3 overlay configuration (Supervisor 1 P2 Condition 1: zero per-champion tuning!)
LOCKED_UNIFORM_R3_CFG = TradeThrottleConfig(
    band_mode='firm_blend',
    scale_mode='vol_gross',
    tau=0.35,
    gamma=0.85,
    firm_ratio=2.0,
    derisk_band_mult=0.30,
    sign_flip_bypass=True,
    gross_cut_bypass=0.90,
    vol_band_power=0.35,
    part_cap_aum=25e6,
    part_cap_frac=0.10,
    ex_ante_vol_norm_ann=0.0,
    net_proj_mode='heavy_side',
    max_net=0.05,
    zero_center_target=False,
    zero_center_output=False,
)


# ---------------------------------------------------------------------------
# 1. Causal Liquidity Panel Loader (Real Binance 4h Quote Volume <= 2026-09-01)
# ---------------------------------------------------------------------------

def load_causal_4h_quote_vol(
    bundle_4h: CryptoMarketBundle,
    *,
    data_dir: Path | None = None,
    end_exclusive: str = '2026-09-01',
) -> np.ndarray:
    """Load real Binance 4h quote volume [T, N] aligned strictly to `bundle_4h` (read-only)."""
    d_dir = Path(data_dir) if data_dir is not None else (ROOT / 'data')
    if not d_dir.is_dir():
        # Sandboxed Colab CPU/GPU fallback (zero raw data/ CSVs packed): strictly causal, sign-EVEN X_even proxy
        from roles.rsi_20261115.rl_crypto_next.opt_lab.agent08_execution_stress.v18_adaptive_exec import (
            reconstruct_causal_quote_vol_from_bundle,
        )
        return reconstruct_causal_quote_vol_from_bundle(bundle_4h.X_even, bundle_4h.alive)
    market, _ = build_causal_panel(
        list(bundle_4h.symbols),
        d_dir,
        end_exclusive=end_exclusive,
        use_causal_funding=True,
    )
    ts = pd.DatetimeIndex(market.index)
    if not ts.equals(bundle_4h.timestamps):
        raise AssertionError('quote_vol timestamps do not match bundle_4h.timestamps')
    qv = np.asarray(getattr(market, 'quote_vol', np.zeros_like(bundle_4h.ret1)), dtype=np.float64)
    qv = np.where(bundle_4h.alive & np.isfinite(qv) & (qv > 0.0), qv, 0.0)
    return qv.astype(np.float64)


def compute_causal_rolling_median(
    arr: np.ndarray,
    alive: np.ndarray,
    *,
    window: int = 1095,
    min_periods: int = 42,
    floor: float = 1e-6,
) -> np.ndarray:
    """Strictly causal trailing rolling median [T, N] using only bars <= t."""
    masked = np.where(alive & np.isfinite(arr) & (arr > 0.0), arr.astype(np.float64), np.nan)
    df = pd.DataFrame(masked)
    med = df.rolling(window=int(window), min_periods=int(min_periods)).median()
    # Early warmup fallback: causal expanding median, then floor
    exp_med = df.expanding(min_periods=1).median()
    out = med.fillna(exp_med).fillna(float(floor)).to_numpy(np.float64)
    return np.maximum(out, float(floor))


def compute_causal_ewma_pos(
    arr: np.ndarray,
    alive: np.ndarray,
    *,
    span: int = 6,
    floor: float = 1e5,
) -> np.ndarray:
    """Strictly causal trailing EWMA for positive series (e.g. quote volume)."""
    masked = np.where(alive & np.isfinite(arr) & (arr > 0.0), arr.astype(np.float64), np.nan)
    df = pd.DataFrame(masked)
    ewm = df.ewm(span=int(span), adjust=False, min_periods=1).mean().ffill().fillna(float(floor))
    return np.maximum(ewm.to_numpy(np.float64), float(floor))


# ---------------------------------------------------------------------------
# 2. Strict C0 Projection (Charter-Compliant, 0.00e+00 FP32 Sign-Odd)
# ---------------------------------------------------------------------------

def project_c0_strict(
    w_t: np.ndarray,
    alive_t: np.ndarray,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    zero_center: bool = False,
    net_proj_mode: str = 'heavy_side',
) -> np.ndarray:
    """Strictly sign-odd, coin-permutation equivariant hard C0 projection.

    Supports:
      - `net_proj_mode='heavy_side'` (recommended): when `|net| > max_net`, shrinks ONLY the
        overweight leg (`pos *= (S + max_net)/L` or `neg *= (L + max_net)/S`), NEVER injecting
        unwanted short-squeeze exposure onto the underweight leg and preserving coin signs/caps.
      - `net_proj_mode='uniform'`: uniform shift across alive coins when `|net| > max_net`.
    """
    al = np.asarray(alive_t, dtype=bool)
    w = np.where(al, np.asarray(w_t, dtype=np.float64), 0.0)
    n_a = int(np.sum(al))
    if n_a == 0:
        return np.zeros_like(w, dtype=np.float64)

    eff_max_net = 0.0 if zero_center else max(0.0, float(max_net) - 1e-5)
    eff_max_coin = max(0.0, float(max_coin) - 1e-6)
    eff_max_gross = max(0.0, float(max_gross) - 1e-5)
    # Fast exact no-op when already strictly inside C0 (prevents spurious micro-churn!)
    if (
        not zero_center
        and float(np.max(np.abs(w))) <= eff_max_coin
        and float(np.sum(np.abs(w))) <= eff_max_gross
        and abs(float(np.sum(w))) <= eff_max_net
    ):
        return w

    w = np.clip(np.where(al, w, 0.0), -eff_max_coin, eff_max_coin)
    if net_proj_mode == 'heavy_side' and not zero_center:
        net = float(np.sum(w))
        if abs(net) > eff_max_net:
            pos = np.maximum(w, 0.0)
            neg = np.maximum(-w, 0.0)
            L = float(np.sum(pos))
            S = float(np.sum(neg))
            if net > eff_max_net and L > 1e-12:
                w = pos * max(0.0, (S + eff_max_net) / L) - neg
            elif net < -eff_max_net and S > 1e-12:
                w = pos - neg * max(0.0, (L + eff_max_net) / S)
        gross = float(np.sum(np.abs(w)))
        if gross > eff_max_gross:
            w = w * (eff_max_gross / max(gross, 1e-12))
        return np.where(al, w, 0.0)

    n_af = float(n_a)
    for _ in range(6):
        w = np.clip(np.where(al, w, 0.0), -eff_max_coin, eff_max_coin)
        net = float(np.sum(w))
        if abs(net) > eff_max_net:
            excess = net - float(np.clip(net, -eff_max_net, eff_max_net))
            w = np.where(al, w - excess / n_af, 0.0)
        else:
            break
    w = np.clip(np.where(al, w, 0.0), -eff_max_coin, eff_max_coin)
    net = float(np.sum(w))
    if abs(net) > eff_max_net + 1e-9:
        pos = np.maximum(w, 0.0)
        neg = np.maximum(-w, 0.0)
        L = float(np.sum(pos))
        S = float(np.sum(neg))
        if net > eff_max_net and L > 1e-12:
            scale_pos = max(0.0, (S + eff_max_net) / L)
            w = pos * scale_pos - neg
        elif net < -eff_max_net and S > 1e-12:
            scale_neg = max(0.0, (L + eff_max_net) / S)
            w = pos - neg * scale_neg
    gross = float(np.sum(np.abs(w)))
    if gross > eff_max_gross:
        w = w * (eff_max_gross / max(gross, 1e-12))
    return np.where(al, w, 0.0)


# ---------------------------------------------------------------------------
# 3. Causal Optimal Trade-Throttling Layer (L1 Band + Proximal / Convex Blend)
# ---------------------------------------------------------------------------

def apply_causal_trade_throttle(
    bundle_4h: CryptoMarketBundle,
    weights_4h: np.ndarray,
    cfg: TradeThrottleConfig,
    *,
    vol_med_causal: np.ndarray | None = None,
    quote_vol_4h: np.ndarray | None = None,
    qvol_ema_causal: np.ndarray | None = None,
) -> np.ndarray:
    """Strictly causal, 0.00e+00 FP32 sign-odd optimal trade-throttling & participation-cap overlay.

    All scales (`gross_ref`, `vol_ratio`, `quote_vol` participation cap) are strictly sign-EVEN functions
    of bar <= t, so `T(-w, -X_odd, -ret, -fund) == -T(w, X_odd, ret, fund)` to 0.00e+00 in FP32.
    """
    w_in = np.asarray(weights_4h, dtype=np.float64)
    T, N = w_in.shape
    alive = np.asarray(bundle_4h.alive, dtype=bool)
    out = np.zeros((T, N), dtype=np.float32)

    if cfg.scale_mode == 'vol_gross' and abs(float(cfg.vol_band_power)) > 1e-12:
        v_ref = np.asarray(bundle_4h.vol_ref, dtype=np.float64)
        v_fast = np.maximum(v_ref, np.asarray(bundle_4h.v6, dtype=np.float64))
        v_med = (
            vol_med_causal
            if vol_med_causal is not None
            else compute_causal_rolling_median(v_ref, alive, window=1095, min_periods=42, floor=0.005)
        )
        vol_mult = np.clip(v_fast / np.maximum(v_med, 1e-6), 0.5, 3.0) ** float(cfg.vol_band_power)
    else:
        vol_mult = None

    use_part_cap = (float(cfg.part_cap_aum) > 0.0) and (float(cfg.part_cap_frac) > 0.0)
    if use_part_cap:
        if quote_vol_4h is None:
            raise ValueError('quote_vol_4h is required when part_cap_aum > 0')
        q_ema = (
            qvol_ema_causal
            if qvol_ema_causal is not None
            else compute_causal_ewma_pos(quote_vol_4h, alive, span=6, floor=1e5)
        )
        q_eff = np.maximum(np.minimum(q_ema, np.maximum(quote_vol_4h, 1e5)), 1e5)
    else:
        q_eff = None

    w_prev = np.zeros(N, dtype=np.float64)
    tau = float(cfg.tau)
    gamma = float(np.clip(cfg.gamma, 1e-6, 1.0))
    firm_ratio = max(float(cfg.firm_ratio), 1.05)
    derisk_mult = float(np.clip(cfg.derisk_band_mult, 0.0, 1.0))
    flip_bypass = bool(cfg.sign_flip_bypass)
    gross_cut_bypass = float(cfg.gross_cut_bypass)
    port_tau = float(cfg.port_tau)
    bmode = str(cfg.band_mode)
    smode = str(cfg.scale_mode)
    cap_aum = float(cfg.part_cap_aum)
    cap_frac = float(cfg.part_cap_frac)
    vnorm_ann = float(cfg.ex_ante_vol_norm_ann)
    net_mode = str(cfg.net_proj_mode)
    cov_arr = np.asarray(bundle_4h.cov_shrunk, dtype=np.float64) if vnorm_ann > 0.0 else None
    ann_sqrt = math.sqrt(float(BARS_PER_YEAR))

    for t in range(T):
        al = alive[t]
        wt_raw = np.where(al, w_in[t], 0.0)
        n_a = int(np.sum(al))
        if n_a == 0:
            w_prev[:] = 0.0
            continue

        gross_tgt_raw = float(np.sum(np.abs(wt_raw)))
        if gross_tgt_raw <= 1e-12:
            # Target explicitly flat (including pre-OOS): stay/go strictly 0.0 -> pre_oos == 0.0
            w_prev[:] = 0.0
            continue

        # Optional strictly causal sign-even ex-ante covariance vol normalization (tames tail kurtosis!)
        if vnorm_ann > 0.0 and cov_arr is not None:
            v_ex = math.sqrt(max(float(wt_raw @ cov_arr[t] @ wt_raw), 1e-12)) * ann_sqrt
            wt_raw = wt_raw * float(np.clip(vnorm_ann / max(v_ex, 1e-4), 0.5, 2.0))

        # Project target to hard C0 first so band never chases out-of-spec weights
        w_tgt = project_c0_strict(
            wt_raw,
            al,
            max_coin=cfg.max_coin,
            max_net=cfg.max_net,
            max_gross=cfg.max_gross,
            zero_center=cfg.zero_center_target,
            net_proj_mode=net_mode,
        )
        # Mask any newly dead coins from previous holdings
        wp = np.where(al, w_prev, 0.0)
        gross_prev = float(np.sum(np.abs(wp)))
        gross_tgt = float(np.sum(np.abs(w_tgt)))

        # Cold start OR VolCeil emergency risk cut: execute target immediately (strictly sign-even condition!)
        emerg_cut = (gross_prev > 1e-12) and (gross_cut_bypass < 1.0) and (gross_tgt < gross_cut_bypass * gross_prev)
        if gross_prev <= 1e-12:
            w_cand = w_tgt
        elif emerg_cut:
            step_signed = w_tgt - wp
            if use_part_cap and q_eff is not None:
                p_lim = (1.5 * cap_frac) * q_eff[t] / cap_aum
                step_signed = np.clip(step_signed, -p_lim, p_lim)
            w_cand = wp + step_signed
        else:
            dw = w_tgt - wp
            abs_dw = np.abs(dw)
            gross_ref = max(gross_tgt, gross_prev, 1e-6)

            if port_tau > 0.0 and float(np.sum(abs_dw)) < port_tau * gross_ref:
                step_signed = np.zeros(N, dtype=np.float64)
            else:
                if smode == 'abs':
                    base_delta = np.full(N, tau, dtype=np.float64)
                elif smode == 'gross':
                    # Dimensionless scale: average per-coin gross exposure (sign-even, perm-invariant!)
                    base_delta = np.full(N, tau * (gross_ref / float(n_a)), dtype=np.float64)
                elif smode == 'vol_gross':
                    base_d = tau * (gross_ref / float(n_a))
                    base_delta = base_d * (vol_mult[t] if vol_mult is not None else 1.0)
                else:
                    raise ValueError(f'Unknown scale_mode: {smode}')

                # Strictly sign-even risk-reduction and sign-flip adjustments
                delta = base_delta
                if derisk_mult < 1.0:
                    is_derisk = np.abs(w_tgt) < np.abs(wp)
                    delta = np.where(is_derisk, derisk_mult * delta, delta)
                if flip_bypass:
                    is_flip = (w_tgt * wp) < 0.0
                    delta = np.where(is_flip, 0.0, delta)

                if bmode == 'hard':
                    step_signed = np.where(abs_dw < delta, 0.0, dw)
                elif bmode == 'hard_blend':
                    step_signed = gamma * np.where(abs_dw < delta, 0.0, dw)
                elif bmode == 'prox':
                    # Exact Davis-Norman optimal L1 boundary-projection band
                    excess = np.maximum(0.0, abs_dw - delta)
                    step_signed = np.sign(dw) * excess
                elif bmode == 'prox_blend':
                    # Garleanu-Pedersen partial trade rate + Davis-Norman L1 band
                    excess = np.maximum(0.0, abs_dw - delta)
                    step_signed = gamma * np.sign(dw) * excess
                elif bmode in ('firm', 'firm_blend'):
                    # Non-convex SCAD/Firm thresholding: 0 inside delta, continuous ramp to full dw at firm_ratio*delta
                    hi = np.maximum(firm_ratio * delta, delta + 1e-12)
                    step = np.where(
                        abs_dw <= delta,
                        0.0,
                        np.where(abs_dw >= hi, abs_dw, hi * (abs_dw - delta) / (hi - delta)),
                    )
                    g_use = 1.0 if bmode == 'firm' else gamma
                    step_signed = g_use * np.sign(dw) * step
                else:
                    raise ValueError(f'Unknown band_mode: {bmode}')

            # Strictly sign-even liquidity participation cap (spreads tail-coin spikes smoothly across bars)
            if use_part_cap and q_eff is not None:
                p_lim = cap_frac * q_eff[t] / cap_aum
                step_signed = np.clip(step_signed, -p_lim, p_lim)
            w_cand = wp + step_signed

        w_exec = project_c0_strict(
            w_cand,
            al,
            max_coin=cfg.max_coin,
            max_net=cfg.max_net,
            max_gross=cfg.max_gross,
            zero_center=cfg.zero_center_output,
            net_proj_mode=net_mode,
        )

        w_prev = w_exec
        out[t] = w_exec.astype(np.float32)

    return out


# ---------------------------------------------------------------------------
# 4. Execution Reality Audit: Latency Decay + Nonlinear Impact + AUM Capacity
# ---------------------------------------------------------------------------

def _shift_weights_causal(w: np.ndarray, delay_bars: int, alive: np.ndarray) -> np.ndarray:
    """Shift weight matrix forward by `delay_bars >= 0` bars strictly causally."""
    d = int(delay_bars)
    if d < 0:
        raise ValueError(f'delay_bars must be >= 0, got {d}')
    if d == 0:
        return np.where(alive, w, 0.0).astype(np.float32)
    out = np.zeros_like(w, dtype=np.float32)
    out[d:] = w[:-d]
    return np.where(alive, out, 0.0).astype(np.float32)


def _compact_4h_metrics(m: dict) -> dict[str, Any]:
    c1, c2, sb, au = m['cost1'], m['cost2'], m['stress_and_breadth'], m['risk_and_bias_audit']
    return {
        'sr_0x': sb['sharpe_4h_0x'],
        'sr_1x': c1['sharpe_4h'],
        'sr_2x': c2['sharpe_4h'],
        'sr_3x': sb['sharpe_4h_3x'],
        'sr_1d_1x': c1['sharpe_1d'],
        'ex_btc_asr_1d': c1['ex_btc_alpha_sharpe_1d'],
        'break_even_x': sb['break_even_x'],
        'ann_ret_pct': c1['ann_ret_pct'],
        'mdd_pct': c1['mdd_pct'],
        'calmar': c1['calmar'],
        'ann_to_x': c1['ann_turnover_x'],
        'fee_cost_pct': c1['fee_cost_pct'],
        'impact_cost_pct': c1['impact_cost_pct'],
        'funding_pnl_pct': c1['funding_pnl_pct'],
        'bear_sr_1x': m['bear_sr_1x'],
        'jul_aug_26_sr': m['subperiods_6'].get('26JulAug', {}).get('sharpe_4h_1x'),
        'ex_trx_1x_sr': sb['ex_trx_1x_sr'],
        'ex_trx_2x_sr': sb['ex_trx_2x_sr'],
        'xrp_net_pnl_pct': sb['xrp_net_pnl_pct'],
        'pos_coins': sb['pos_coins'],
        'pos_folds': sb['pos_folds'],
        'max_coin_abs': au['max_coin_abs'],
        'max_gross': au['max_gross'],
        'max_abs_net': au['max_abs_net'],
        'dead_coin_max_abs_w': au['dead_coin_max_abs_w'],
        'pre_oos_max_abs_w': au['pre_oos_max_abs_w'],
    }


def eval_latency_decay_curve(
    bundle_4h: CryptoMarketBundle,
    bundle_1h: HourlyMarketBundle,
    weights_4h: np.ndarray,
    *,
    delays_4h: tuple[int, ...] = (0, 1, 2),
    delays_1h: tuple[int, ...] = (0, 1, 2, 4, 8),
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> dict[str, Any]:
    """Evaluate exact net 1x/2x/3x Sharpe & Calmar across +0h/+1h/+2h/+4h/+8h execution delays."""
    res_4h: dict[str, Any] = {}
    for d in delays_4h:
        wd = _shift_weights_causal(weights_4h, d, bundle_4h.alive)
        m = eval_crypto_weight_matrix(bundle_4h, wd, start=start, end=end)
        res_4h[f'+{d * 4}h'] = {
            'delay_bars_4h': int(d),
            'sr_0x': m['stress_and_breadth']['sharpe_4h_0x'],
            'sr_1x': m['cost1']['sharpe_4h'],
            'sr_2x': m['cost2']['sharpe_4h'],
            'sr_3x': m['stress_and_breadth']['sharpe_4h_3x'],
            'break_even_x': m['stress_and_breadth']['break_even_x'],
            'ann_ret_pct': m['cost1']['ann_ret_pct'],
            'mdd_pct': m['cost1']['mdd_pct'],
            'calmar': m['cost1']['calmar'],
            'calmar_2x': m['cost2']['calmar'],
            'bear_sr_1x': m['bear_sr_1x'],
        }

    w_step_1h = upsample_4h_weights_causal(weights_4h, bundle_4h.timestamps, bundle_1h.timestamps)
    res_1h: dict[str, Any] = {}
    for h in delays_1h:
        wd1 = _shift_weights_causal(w_step_1h, h, bundle_1h.alive)
        m1 = eval_crypto_1h_weight_matrix(bundle_1h, wd1, start=start, end=end)
        res_1h[f'+{h}h'] = {
            'delay_bars_1h': int(h),
            'sr_0x': m1['cost0']['sharpe_1h'],
            'sr_1x': m1['cost1']['sharpe_1h'],
            'sr_2x': m1['cost2']['sharpe_1h'],
            'sr_3x': m1['stress_and_breadth']['sharpe_1h_3x'],
            'break_even_x': m1['stress_and_breadth']['break_even_x'],
            'ann_ret_pct': m1['cost1']['ann_ret_pct'],
            'mdd_pct': m1['cost1']['mdd_pct'],
            'calmar': m1['cost1']['calmar'],
            'calmar_2x': m1['cost2']['calmar'],
            'bear_sr_1x': m1['bear_sr_1x'],
        }

    ret_summary: dict[str, float] = {}
    if '+0h' in res_1h and '+1h' in res_1h:
        s0, s1 = res_1h['+0h']['sr_1x'], res_1h['+1h']['sr_1x']
        ret_summary['1h_delay_sr1x_retention_pct'] = round(100.0 * s1 / max(s0, 1e-6), 2)
        ret_summary['1h_delay_sr1x_drop'] = round(s1 - s0, 4)
    if '+0h' in res_4h and '+4h' in res_4h:
        s0, s4 = res_4h['+0h']['sr_1x'], res_4h['+4h']['sr_1x']
        ret_summary['4h_delay_sr1x_retention_pct'] = round(100.0 * s4 / max(s0, 1e-6), 2)
        ret_summary['4h_delay_sr1x_drop'] = round(s4 - s0, 4)
    if '+0h' in res_4h and '+8h' in res_4h:
        s0, s8 = res_4h['+0h']['sr_1x'], res_4h['+8h']['sr_1x']
        ret_summary['8h_delay_sr1x_retention_pct'] = round(100.0 * s8 / max(s0, 1e-6), 2)
        ret_summary['8h_delay_sr1x_drop'] = round(s8 - s0, 4)
    return {
        'grid_4h': res_4h,
        'grid_1h': res_1h,
        'retention_summary': ret_summary,
    }


def _series_perf(nr: np.ndarray, ts_oos: pd.DatetimeIndex, bars_per_year: int = BARS_PER_YEAR) -> dict[str, float]:
    sd = float(np.std(nr, ddof=1)) if len(nr) > 2 else 0.0
    sr = float(np.mean(nr) / sd * math.sqrt(float(bars_per_year))) if sd > 1e-12 else 0.0
    eq = np.cumprod(np.maximum(1.0 + nr, 1e-6))
    pk = np.maximum.accumulate(eq)
    mdd_pct = float(np.min(eq / pk - 1.0) * 100.0)
    years = float(len(nr)) / float(bars_per_year)
    ann_ret_pct = float(((eq[-1] ** (1.0 / max(years, 1e-4))) - 1.0) * 100.0)
    calmar = float(ann_ret_pct / max(-mdd_pct, 1e-4))
    bear_m = ts_oos >= pd.Timestamp('2025-09-01')
    nr_b = nr[bear_m]
    sd_b = float(np.std(nr_b, ddof=1)) if len(nr_b) > 2 else 0.0
    bear_sr = float(np.mean(nr_b) / sd_b * math.sqrt(float(bars_per_year))) if sd_b > 1e-12 else 0.0
    return {
        'sr': round(sr, 4),
        'ann_ret_pct': round(ann_ret_pct, 2),
        'mdd_pct': round(mdd_pct, 2),
        'calmar': round(calmar, 3),
        'bear_sr': round(bear_sr, 4),
    }


def eval_adverse_impact_and_aum(
    bundle_4h: CryptoMarketBundle,
    quote_vol_4h: np.ndarray,
    weights_4h: np.ndarray,
    *,
    vol_med_causal: np.ndarray | None = None,
    qvol_med_causal: np.ndarray | None = None,
    qvol_ema_causal: np.ndarray | None = None,
    aum_grid: tuple[float, ...] = (1e5, 1e6, 5e6, 1e7, 2.5e7, 5e7),
    fee_rate: float = 0.0004,
    base_impact: float = 0.025,
    almgren_y: float = 0.70,
    crash_almgren_y: float = 1.20,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> dict[str, Any]:
    """Brutally honest dynamic vol-scaled impact, crash-liquidity stress, and real Binance ADV AUM curve."""
    ts = bundle_4h.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_idx = np.maximum(oix - 1, 0)

    we = np.asarray(weights_4h[prev_idx], dtype=np.float64)
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw_abs = np.abs(we - wp)

    r_oos = np.asarray(bundle_4h.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle_4h.funding[oix], dtype=np.float64)
    ts_oos = ts[oix]

    vol_ref = np.asarray(bundle_4h.vol_ref, dtype=np.float64)
    v6 = np.asarray(bundle_4h.v6, dtype=np.float64)
    if vol_med_causal is None:
        vol_med_causal = compute_causal_rolling_median(vol_ref, bundle_4h.alive, window=1095, min_periods=42, floor=0.005)
    if qvol_med_causal is None:
        qvol_med_causal = compute_causal_rolling_median(quote_vol_4h, bundle_4h.alive, window=1095, min_periods=42, floor=1e5)
    if qvol_ema_causal is None:
        qvol_ema_causal = compute_causal_ewma_pos(quote_vol_4h, bundle_4h.alive, span=6, floor=1e5)

    sig_prev = vol_ref[prev_idx]
    v6_prev = v6[prev_idx]
    v_fast_prev = np.maximum(sig_prev, v6_prev)
    vmed_prev = vol_med_causal[prev_idx]
    qv_prev = np.maximum(quote_vol_4h[prev_idx], 1e5)
    qv_ema_prev = np.maximum(qvol_ema_causal[prev_idx], 1e5)
    qv_med_prev = np.maximum(qvol_med_causal[prev_idx], 1e5)

    gross_bar = np.sum(we * r_oos - we * f_oos, axis=1)
    fee_bar = float(fee_rate) * np.sum(dw_abs, axis=1)
    years = float(len(oix)) / float(BARS_PER_YEAR)

    # 1. Dynamic Vol-Scaled Nonlinear Impact:
    #    impact_t = base_impact * (vol_t / median_vol_t) * |dw|^1.5
    #    (both direct vol-ratio formula AND vol_ref * vol_ratio formula reported transparently!)
    vol_ratio = v_fast_prev / np.maximum(vmed_prev, 1e-6)
    imp_dyn_direct = float(base_impact) * np.sum(vol_ratio * (dw_abs ** 1.5), axis=1)
    imp_dyn_sigma = float(base_impact) * np.sum(sig_prev * vol_ratio * (dw_abs ** 1.5), axis=1)

    # 2. Crash-Liquidity Stress:
    #    - Taker spread widens during fast-vol bursts (v6/vol_ref > 1.2)
    #    - Superlinear impact (vol_ratio^1.5) * liquidity-drought sqrt(med_qvol / cur_qvol)
    turb = np.maximum(0.0, v6_prev / np.maximum(sig_prev, 1e-6) - 1.2)
    fee_crash = float(fee_rate) * np.sum((1.0 + 0.50 * turb) * dw_abs, axis=1)
    liq_drought = np.sqrt(np.clip(qv_med_prev / np.maximum(qv_prev, 0.10 * qv_med_prev), 0.5, 10.0))
    imp_crash_direct = float(base_impact) * np.sum((vol_ratio ** 1.5) * liq_drought * (dw_abs ** 1.5), axis=1)

    dyn_models = {
        'dyn_vol_direct_1x': {
            **_series_perf(gross_bar - fee_bar - imp_dyn_direct, ts_oos),
            'impact_cost_pct': round(float(np.sum(imp_dyn_direct) * 100.0), 2),
            'fee_cost_pct': round(float(np.sum(fee_bar) * 100.0), 2),
        },
        'dyn_vol_direct_2x': {
            **_series_perf(gross_bar - 2.0 * (fee_bar + imp_dyn_direct), ts_oos),
            'impact_cost_pct': round(float(2.0 * np.sum(imp_dyn_direct) * 100.0), 2),
        },
        'dyn_vol_sigma_1x': {
            **_series_perf(gross_bar - fee_bar - imp_dyn_sigma, ts_oos),
            'impact_cost_pct': round(float(np.sum(imp_dyn_sigma) * 100.0), 2),
        },
        'crash_liquidity_stress': {
            **_series_perf(gross_bar - fee_crash - imp_crash_direct, ts_oos),
            'fee_cost_pct': round(float(np.sum(fee_crash) * 100.0), 2),
            'impact_cost_pct': round(float(np.sum(imp_crash_direct) * 100.0), 2),
        },
    }

    # 3. Real Binance Per-Coin ADV / Quote-Volume Square-Root AUM Capacity Curve
    #    Scale-invariant Almgren-Chriss law:
    #      slippage_{t,i} = Y * sigma_{4h,t-1,i} * sqrt(AUM * |dw_{t,i}| / V_{eff,4h,t-1,i})
    #      NAV cost_{t,i} = |dw_{t,i}| * slippage_{t,i}
    #    where V_{eff} = min(qv_ema_prev, qv_prev) conservatively penalizes low-volume bars!
    v_eff_cons = np.maximum(np.minimum(qv_ema_prev, qv_prev), 1e5)
    aum_curve: dict[str, Any] = {}
    for aum in aum_grid:
        label = f'${aum / 1e6:g}M'
        part_rate = (float(aum) * dw_abs) / v_eff_cons
        slip_std = float(almgren_y) * sig_prev * np.sqrt(part_rate)
        imp_std_mat = dw_abs * slip_std
        imp_std_bar = np.sum(imp_std_mat, axis=1)
        nr_std = gross_bar - fee_bar - imp_std_bar

        # Crash-book AUM stress (Y=1.20 + fast vol v_fast + crash fee)
        slip_crash = float(crash_almgren_y) * v_fast_prev * np.sqrt(part_rate)
        imp_crash_bar = np.sum(dw_abs * slip_crash, axis=1)
        nr_crash = gross_bar - fee_crash - imp_crash_bar

        coin_imp_ann = np.sum(imp_std_mat, axis=0) / max(years, 1e-4) * 100.0
        worst_j = int(np.argmax(coin_imp_ann))
        nz_part = part_rate[dw_abs > 1e-6]
        aum_curve[label] = {
            'aum_usd': float(aum),
            'std_y070': {
                **_series_perf(nr_std, ts_oos),
                'ann_impact_drag_pct': round(float(np.sum(imp_std_bar) / max(years, 1e-4) * 100.0), 3),
                'ann_fee_drag_pct': round(float(np.sum(fee_bar) / max(years, 1e-4) * 100.0), 3),
            },
            'crash_y120': {
                **_series_perf(nr_crash, ts_oos),
                'ann_impact_drag_pct': round(float(np.sum(imp_crash_bar) / max(years, 1e-4) * 100.0), 3),
            },
            'max_bar_participation_pct': round(float(np.max(part_rate) * 100.0), 3),
            'p99_nz_participation_pct': round(float(np.percentile(nz_part, 99) * 100.0) if len(nz_part) > 0 else 0.0, 3),
            'bottleneck_coin': bundle_4h.symbols[worst_j],
            'bottleneck_ann_impact_pct': round(float(coin_imp_ann[worst_j]), 3),
        }

    return {
        'dynamic_vol_and_crash': dyn_models,
        'aum_capacity_curve': aum_curve,
    }


# ---------------------------------------------------------------------------
# 5. Statistical Validation (Paired Block Bootstrap CI & Deflated Sharpe Ratio)
# ---------------------------------------------------------------------------

def _net_4h_series(
    bundle_4h: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    cost_mult: float = 1.0,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> np.ndarray:
    ts = bundle_4h.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_idx = np.maximum(oix - 1, 0)
    we = np.asarray(weights_4h[prev_idx], dtype=np.float64)
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw_abs = np.abs(we - wp)
    r_oos = np.asarray(bundle_4h.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle_4h.funding[oix], dtype=np.float64)
    sig_oos = np.asarray(bundle_4h.vol_ref[prev_idx], dtype=np.float64)
    gross = np.sum(we * r_oos - we * f_oos, axis=1)
    cost = float(fee_rate) * np.sum(dw_abs, axis=1) + float(impact_coef) * np.sum(sig_oos * (dw_abs ** 1.5), axis=1)
    return gross - float(cost_mult) * cost


def paired_block_bootstrap_sharpe_delta(
    r_base: np.ndarray,
    r_opt: np.ndarray,
    *,
    block_len: int = 18,
    n_boot: int = 2000,
    seed: int = 20260808,
    bars_per_year: int = BARS_PER_YEAR,
) -> dict[str, float]:
    """Circular block bootstrap for paired Sharpe difference (SR_opt - SR_base)."""
    rb = np.asarray(r_base, dtype=np.float64)
    ro = np.asarray(r_opt, dtype=np.float64)
    T = len(rb)
    ann = math.sqrt(float(bars_per_year))

    def _sr(x: np.ndarray) -> float:
        sd = float(np.std(x, ddof=1))
        return float(np.mean(x) / sd * ann) if sd > 1e-12 else 0.0

    obs_delta = _sr(ro) - _sr(rb)
    rng = np.random.default_rng(int(seed))
    n_blocks = int(math.ceil(T / float(block_len)))
    starts = rng.integers(0, T, size=(int(n_boot), n_blocks))
    offsets = np.arange(int(block_len))[None, None, :]
    idx = (starts[:, :, None] + offsets) % T
    idx = idx.reshape(int(n_boot), -1)[:, :T]

    rb_s = rb[idx]
    ro_s = ro[idx]
    sr_b = np.mean(rb_s, axis=1) / np.maximum(np.std(rb_s, axis=1, ddof=1), 1e-12) * ann
    sr_o = np.mean(ro_s, axis=1) / np.maximum(np.std(ro_s, axis=1, ddof=1), 1e-12) * ann
    deltas = sr_o - sr_b
    return {
        'delta_sr': round(obs_delta, 4),
        'ci95_lo': round(float(np.percentile(deltas, 2.5)), 4),
        'ci95_hi': round(float(np.percentile(deltas, 97.5)), 4),
        'p_gt_zero': round(float(np.mean(deltas > 0.0)), 4),
    }


def deflated_sharpe_ratio(
    r_bar: np.ndarray,
    *,
    n_trials: int = 16,
    bars_per_year: int = BARS_PER_YEAR,
) -> dict[str, float]:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) adjusting for trial count & higher moments."""
    x = np.asarray(r_bar, dtype=np.float64)
    T = len(x)
    if T < 10:
        return {'sr_ann': 0.0, 'dsr_prob': 0.0, 'skew': 0.0, 'kurt': 3.0}
    mu = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    if sd <= 1e-12:
        return {'sr_ann': 0.0, 'dsr_prob': 0.0, 'skew': 0.0, 'kurt': 3.0}
    z = (x - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))
    sr_bar = mu / sd
    sr_ann = sr_bar * math.sqrt(float(bars_per_year))

    # Expected max SR under null across n_trials independent strategies (Euler-Mascheroni approximation)
    n_eff = max(int(n_trials), 1)
    if n_eff <= 1:
        sr0_bar = 0.0
    else:
        emc = 0.5772156649015329
        def _norm_ppf(p: float) -> float:
            # Acklam/erf-inverse via scipy-free bisection on math.erf
            lo, hi = -8.0, 8.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
                if cdf < p:
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)
        z1 = _norm_ppf(1.0 - 1.0 / float(n_eff))
        z2 = _norm_ppf(1.0 - 1.0 / (float(n_eff) * math.e))
        sr0_bar = ((1.0 - emc) * z1 + emc * z2) / math.sqrt(float(T - 1))

    denom = math.sqrt(max(1.0 - skew * sr_bar + 0.25 * (kurt - 1.0) * (sr_bar ** 2), 1e-8))
    z_stat = (sr_bar - sr0_bar) * math.sqrt(float(T - 1)) / denom
    dsr_prob = 0.5 * (1.0 + math.erf(z_stat / math.sqrt(2.0)))
    return {
        'sr_ann': round(sr_ann, 4),
        'sr0_ann': round(sr0_bar * math.sqrt(float(bars_per_year)), 4),
        'dsr_prob': round(dsr_prob, 6),
        'skew': round(skew, 4),
        'kurt': round(kurt, 4),
        'excess_kurt': round(kurt - 3.0, 2),
        'n_trials': int(n_eff),
    }


def hac_deflated_sharpe_ratio(
    r_bar: np.ndarray,
    *,
    n_trials: int = 282,
    max_lag: int = 6,
    bars_per_year: int = BARS_PER_YEAR,
) -> dict[str, float]:
    """Newey-West HAC-adjusted Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio.

    Accounts for short-horizon serial correlation via Bartlett-weighted autocovariance factor
    `lr_var_ratio = max(1.0, 1 + 2 * sum_{l=1..L} (1 - l/(L+1)) * rho_l)` so positive autocorrelation
    never inflates effective sample size `T_eff = T / lr_var_ratio`.
    """
    x = np.asarray(r_bar, dtype=np.float64)
    T = len(x)
    base = deflated_sharpe_ratio(x, n_trials=n_trials, bars_per_year=bars_per_year)
    if T < max_lag + 10:
        return {**base, 'hac_lr_ratio': 1.0, 't_eff': float(T), 'hac_dsr_prob': base['dsr_prob']}

    xc = x - float(np.mean(x))
    var0 = float(np.dot(xc, xc))
    if var0 <= 1e-18:
        return {**base, 'hac_lr_ratio': 1.0, 't_eff': float(T), 'hac_dsr_prob': 0.0}

    lr = 1.0
    L = max(int(max_lag), 1)
    for lag in range(1, L + 1):
        rho = float(np.dot(xc[lag:], xc[:-lag]) / var0)
        w = 1.0 - float(lag) / float(L + 1)
        lr += 2.0 * w * rho
    lr_adj = max(1.0, lr)
    t_eff = float(T) / lr_adj

    mu = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    sr_bar = mu / max(sd, 1e-12)
    skew = base['skew']
    kurt = base['kurt']
    sr0_bar = base['sr0_ann'] / math.sqrt(float(bars_per_year)) * math.sqrt(float(T - 1) / max(t_eff - 1.0, 1.0))
    denom = math.sqrt(max(1.0 - skew * sr_bar + 0.25 * (kurt - 1.0) * (sr_bar ** 2), 1e-8))
    z_hac = (sr_bar - sr0_bar) * math.sqrt(max(t_eff - 1.0, 1.0)) / denom
    hac_prob = 0.5 * (1.0 + math.erf(z_hac / math.sqrt(2.0)))
    return {
        **base,
        'hac_lr_ratio': round(lr_adj, 4),
        't_eff': round(t_eff, 1),
        'hac_dsr_prob': round(hac_prob, 6),
    }


# ---------------------------------------------------------------------------
# 6. Hard Quantitative Invariant Verification (Causality, Symmetry, C0)
# ---------------------------------------------------------------------------

def verify_execution_invariants(
    bundle_4h: CryptoMarketBundle,
    weights_4h: np.ndarray,
    cfg: TradeThrottleConfig,
    *,
    quote_vol_4h: np.ndarray | None = None,
    t_cut: int | None = None,
    start: str = '2024-01-01',
) -> dict[str, Any]:
    """Verify 0.00e+00 prefix causality, 0.00e+00 FP32 sign-odd, <1e-5 perm-equiv, and hard C0."""
    ts = bundle_4h.timestamps
    oos_start = int(ts.searchsorted(pd.Timestamp(start), side='left'))
    T, N = weights_4h.shape
    if t_cut is None:
        t_cut = min(oos_start + 1200, T - 100)

    # Slice around OOS for fast exact verification (including pre-OOS prefix to check pre_oos==0)
    s0 = max(0, oos_start - 100)
    s1 = min(T, t_cut + 200)
    sub_b = CryptoMarketBundle(
        timestamps=bundle_4h.timestamps[s0:s1],
        symbols=list(bundle_4h.symbols),
        btc_idx=bundle_4h.btc_idx,
        alive=bundle_4h.alive[s0:s1].copy(),
        ret1=bundle_4h.ret1[s0:s1].copy(),
        funding=bundle_4h.funding[s0:s1].copy(),
        vol_ref=bundle_4h.vol_ref[s0:s1].copy(),
        v6=bundle_4h.v6[s0:s1].copy(),
        btc_beta=bundle_4h.btc_beta[s0:s1].copy(),
        cov_shrunk=bundle_4h.cov_shrunk[s0:s1].copy(),
        X_odd=bundle_4h.X_odd[s0:s1].copy(),
        X_even=bundle_4h.X_even[s0:s1].copy(),
        data_sha256=bundle_4h.data_sha256,
    )
    sub_w = weights_4h[s0:s1].copy()
    sub_qv = quote_vol_4h[s0:s1].copy() if quote_vol_4h is not None else None
    cut_rel = t_cut - s0

    # A. Clean output
    w_clean = apply_causal_trade_throttle(sub_b, sub_w, cfg, quote_vol_4h=sub_qv)

    # B. Prefix causality: poison everything strictly AFTER cut_rel
    sub_w_p = sub_w.copy()
    sub_w_p[cut_rel + 1:] = -3.7 * sub_w_p[cut_rel + 1:] + 0.15
    sub_b_p = CryptoMarketBundle(
        timestamps=sub_b.timestamps,
        symbols=list(sub_b.symbols),
        btc_idx=sub_b.btc_idx,
        alive=sub_b.alive.copy(),
        ret1=sub_b.ret1.copy(),
        funding=sub_b.funding.copy(),
        vol_ref=sub_b.vol_ref.copy(),
        v6=sub_b.v6.copy(),
        btc_beta=sub_b.btc_beta.copy(),
        cov_shrunk=sub_b.cov_shrunk.copy(),
        X_odd=sub_b.X_odd.copy(),
        X_even=sub_b.X_even.copy(),
        data_sha256=sub_b.data_sha256,
    )
    sub_b_p.vol_ref[cut_rel + 1:] *= 7.0
    sub_b_p.v6[cut_rel + 1:] *= 9.0
    sub_b_p.ret1[cut_rel + 1:] *= -5.0
    sub_qv_p = sub_qv.copy() if sub_qv is not None else None
    if sub_qv_p is not None:
        sub_qv_p[cut_rel + 1:] *= 0.05
    w_poison = apply_causal_trade_throttle(sub_b_p, sub_w_p, cfg, quote_vol_4h=sub_qv_p)
    causal_err = float(np.max(np.abs(w_clean[:cut_rel + 1] - w_poison[:cut_rel + 1])))

    # C. Exact FP32 sign-odd equivariance: flip w -> -w, ret1 -> -ret1, funding -> -funding, X_odd -> -X_odd
    sub_b_flip = CryptoMarketBundle(
        timestamps=sub_b.timestamps,
        symbols=list(sub_b.symbols),
        btc_idx=sub_b.btc_idx,
        alive=sub_b.alive.copy(),
        ret1=(-sub_b.ret1).astype(np.float32),
        funding=(-sub_b.funding).astype(np.float32),
        vol_ref=sub_b.vol_ref.copy(),
        v6=sub_b.v6.copy(),
        btc_beta=sub_b.btc_beta.copy(),
        cov_shrunk=sub_b.cov_shrunk.copy(),
        X_odd=(-sub_b.X_odd).astype(np.float32),
        X_even=sub_b.X_even.copy(),
        data_sha256=sub_b.data_sha256,
    )
    w_flip = apply_causal_trade_throttle(sub_b_flip, (-sub_w).astype(np.float32), cfg, quote_vol_4h=sub_qv)
    sign_odd_err = float(np.max(np.abs(w_clean + w_flip)))

    # D. Coin-permutation equivariance
    perm = np.array([15, 3, 11, 0, 7, 14, 2, 9, 5, 12, 1, 8, 13, 4, 10, 6], dtype=np.int64)
    inv_perm = np.argsort(perm)
    sub_b_perm = CryptoMarketBundle(
        timestamps=sub_b.timestamps,
        symbols=[sub_b.symbols[i] for i in perm],
        btc_idx=int(np.where(perm == sub_b.btc_idx)[0][0]),
        alive=sub_b.alive[:, perm].copy(),
        ret1=sub_b.ret1[:, perm].copy(),
        funding=sub_b.funding[:, perm].copy(),
        vol_ref=sub_b.vol_ref[:, perm].copy(),
        v6=sub_b.v6[:, perm].copy(),
        btc_beta=sub_b.btc_beta[:, perm].copy(),
        cov_shrunk=sub_b.cov_shrunk[:, perm][:, :, perm].copy(),
        X_odd=sub_b.X_odd[:, perm].copy(),
        X_even=sub_b.X_even[:, perm].copy(),
        data_sha256=sub_b.data_sha256,
    )
    sub_qv_perm = sub_qv[:, perm].copy() if sub_qv is not None else None
    w_perm = apply_causal_trade_throttle(sub_b_perm, sub_w[:, perm], cfg, quote_vol_4h=sub_qv_perm)
    perm_err = float(np.max(np.abs(w_clean - w_perm[:, inv_perm])))

    # E. Full-series C0 compliance
    w_full = apply_causal_trade_throttle(bundle_4h, weights_4h, cfg, quote_vol_4h=quote_vol_4h)
    dead_max = float(np.max(np.abs(w_full[~bundle_4h.alive]))) if np.any(~bundle_4h.alive) else 0.0
    pre_oos_mask = ts < pd.Timestamp(start)
    pre_oos_max = float(np.max(np.abs(w_full[pre_oos_mask]))) if np.any(pre_oos_mask) else 0.0
    max_coin = float(np.max(np.abs(w_full)))
    max_gross = float(np.max(np.sum(np.abs(w_full), axis=1)))
    max_abs_net = float(np.max(np.abs(np.sum(w_full, axis=1))))

    passed = (
        causal_err == 0.0
        and sign_odd_err == 0.0
        and perm_err < 1e-5
        and dead_max == 0.0
        and pre_oos_max == 0.0
        and max_coin <= float(cfg.max_coin) + 1e-6
        and max_gross <= float(cfg.max_gross) + 1e-6
        and max_abs_net <= float(cfg.max_net) + 1e-5
    )
    return {
        'passed': bool(passed),
        'causal_prefix_max_err': causal_err,
        'sign_odd_fp32_max_err': sign_odd_err,
        'coin_perm_max_err': perm_err,
        'dead_coin_max_abs_w': dead_max,
        'pre_oos_max_abs_w': pre_oos_max,
        'max_coin_abs': round(max_coin, 6),
        'max_gross': round(max_gross, 6),
        'max_abs_net': round(max_abs_net, 6),
    }


def load_all_champions() -> dict[str, np.ndarray]:
    """Load all 7 primary V16 champions (4h weights) from frozen checkpoints."""
    out: dict[str, np.ndarray] = {}
    for name, path in CHAMPION_PATHS.items():
        if not path.is_file():
            raise FileNotFoundError(f'Missing champion checkpoint: {path}')
        out[name] = load_weights_4h_from_npz(path)
    return out


# ---------------------------------------------------------------------------
# 7. Round 2 Microstructure Extensions: Pre-Zero-Centered Ensembles,
#    1h Pre-Funding Settlement Deferral (hrs%8==6), 1h Maker/Taker Fill Model,
#    and Atomic Candidate .npz Export for Opt-10 & Supervisors
# ---------------------------------------------------------------------------

def zero_center_weight_matrix(
    weights_4h: np.ndarray,
    alive: np.ndarray,
    *,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Strictly causal, 0.00e+00 FP32 sign-odd alive-coin zero-centering across every active bar."""
    al = np.asarray(alive, dtype=bool)
    w = np.where(al, np.asarray(weights_4h, dtype=np.float64), 0.0)
    T, N = w.shape
    out = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        if float(np.sum(np.abs(w[t]))) > 1e-12:
            out[t] = project_c0_strict(
                w[t], al[t], max_coin=max_coin, max_net=0.05, max_gross=max_gross, zero_center=True
            ).astype(np.float32)
    return out


def heavy_side_weight_matrix(
    weights_4h: np.ndarray,
    alive: np.ndarray,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Strictly causal, 0.00e+00 FP32 sign-odd heavy-side net-capped projection across every active bar."""
    al = np.asarray(alive, dtype=bool)
    w = np.where(al, np.asarray(weights_4h, dtype=np.float64), 0.0)
    T, N = w.shape
    out = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        if float(np.sum(np.abs(w[t]))) > 1e-12:
            out[t] = project_c0_strict(
                w[t], al[t], max_coin=max_coin, max_net=max_net, max_gross=max_gross,
                zero_center=False, net_proj_mode='heavy_side',
            ).astype(np.float32)
    return out


def build_prehs_ensembles(bundle_4h: CryptoMarketBundle, *, pre_max_net: float = 0.05) -> dict[str, np.ndarray]:
    """Build Pre-Heavy-Side V7–V16 Hier2L ensembles (preserves JA26 squeeze alpha & kurt < 50!)."""
    from roles.rsi_20261115.rl_crypto_next.forensics import (
        apply_causal_hierarchical_cluster_invcorr_dd_blend,
        apply_causal_prestagger_v6_volceil_v2,
    )
    from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import _load_frozen_gen_weights_map

    gens: dict[str, dict[str, np.ndarray]] = {}
    for g in ('v7', 'v9', 'v11', 'v12', 'v13'):
        gens[g] = _load_frozen_gen_weights_map(NEXT_CKPT_ROOT / g, prefer_val_gated=False)
    for g in ('v14', 'v15', 'v16'):
        gens[g] = _load_frozen_gen_weights_map(NEXT_CKPT_ROOT / g, prefer_val_gated=True)

    leg_hs = {
        k: heavy_side_weight_matrix(v, bundle_4h.alive, max_net=pre_max_net)
        for g in ('v7', 'v9', 'v11', 'v12')
        for k, v in gens[g].items()
        if not any(tok in k for tok in ('DualAttn', 'RMS', 'MultiRes', 'NoCarry'))
    }
    phy_hs = {
        k: heavy_side_weight_matrix(v, bundle_4h.alive, max_net=pre_max_net)
        for g in ('v13', 'v14', 'v15', 'v16')
        for k, v in gens[g].items()
        if 'TopCrowd_48h' not in k
    }
    w_un = apply_causal_hierarchical_cluster_invcorr_dd_blend(bundle_4h, leg_hs, phy_hs, max_net=0.05)
    w_bal = apply_causal_prestagger_v6_volceil_v2(
        bundle_4h, w_un, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5, max_net=0.05
    )
    w_gro = apply_causal_prestagger_v6_volceil_v2(
        bundle_4h, w_un, stagger_bars=2, target_vol_ann=0.120, max_mult=3.5, max_net=0.05
    )
    return {
        'PreHS_Hier2L_Unscaled': w_un,
        'PreHS_Hier2L_Balanced_8p5': w_bal,
        'PreHS_Hier2L_Growth_12p0': w_gro,
    }


def build_prezc_ensembles(bundle_4h: CryptoMarketBundle) -> dict[str, np.ndarray]:
    """Build Pre-Zero-Centered V7–V16 Hier2L / PreReg_40F / Stag12 ensembles (fixes net drift at source!)."""
    from roles.rsi_20261115.rl_crypto_next.forensics import (
        apply_causal_gated_invcorr_dd_blend,
        apply_causal_hierarchical_cluster_invcorr_dd_blend,
        apply_causal_prestagger_v6_volceil_v2,
        apply_causal_staggered12_volceil_blend,
    )
    from roles.rsi_20261115.rl_crypto_next.hourly_1h.mode_a_hybrid import _load_frozen_gen_weights_map

    gens: dict[str, dict[str, np.ndarray]] = {}
    for g in ('v7', 'v8', 'v9', 'v10', 'v11', 'v12', 'v13'):
        gens[g] = _load_frozen_gen_weights_map(NEXT_CKPT_ROOT / g, prefer_val_gated=False)
    for g in ('v14', 'v15', 'v16'):
        gens[g] = _load_frozen_gen_weights_map(NEXT_CKPT_ROOT / g, prefer_val_gated=True)

    all_inc_zc = {k: zero_center_weight_matrix(v, bundle_4h.alive) for g in gens.values() for k, v in g.items()}
    leg_zc = {
        k: all_inc_zc[k]
        for g in ('v7', 'v9', 'v11', 'v12')
        for k in gens[g]
        if not any(tok in k for tok in ('DualAttn', 'RMS', 'MultiRes', 'NoCarry'))
    }
    phy_zc = {
        k: all_inc_zc[k]
        for g in ('v13', 'v14', 'v15', 'v16')
        for k in gens[g]
        if 'TopCrowd_48h' not in k
    }
    elite_zc = {**leg_zc, **phy_zc}

    w_h_un = apply_causal_hierarchical_cluster_invcorr_dd_blend(bundle_4h, leg_zc, phy_zc, max_net=0.05)
    w_h_bal = apply_causal_prestagger_v6_volceil_v2(
        bundle_4h, w_h_un, stagger_bars=2, target_vol_ann=0.085, max_mult=2.5, max_net=0.05
    )
    w_h_gro = apply_causal_prestagger_v6_volceil_v2(
        bundle_4h, w_h_un, stagger_bars=2, target_vol_ann=0.120, max_mult=3.5, max_net=0.05
    )
    w_prereg = apply_causal_gated_invcorr_dd_blend(
        bundle_4h, all_inc_zc, vol_window=84, corr_window=168,
        rebalance_bars=6, ema_alpha=0.55, deadband=0.005,
        apply_squeeze_brake=True, brake_strength=0.35, rel_share_cap=0.125, max_net=0.05,
    )
    w_s12_gro = apply_causal_staggered12_volceil_blend(bundle_4h, elite_zc, vol_ceil_ann=0.122, max_net=0.05)
    return {
        'PreZC_Hier2L_Unscaled': w_h_un,
        'PreZC_Hier2L_Balanced_8p5': w_h_bal,
        'PreZC_Hier2L_Growth_12p0': w_h_gro,
        'PreZC_PreReg_40F': w_prereg,
        'PreZC_Stag12_Grow_12p2': w_s12_gro,
    }


def apply_1h_prefund_entry_deferral(
    bundle_1h: HourlyMarketBundle,
    weights_1h: np.ndarray,
    *,
    defer_thresh: float = 0.20,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Strictly causal, 0.00e+00 FP32 sign-odd 1h zero-extra-fee pre-funding entry deferral.

    Snapshots `c_fund_last` strictly at `hrs % 8 == 6` (1 full hour before 00/08/16 UTC settlement,
    avoiding any 0ms snapshot race). On bars `hrs % 8 in (6, 7)`, defers risk-increasing entries
    (`|w_tgt| > |w_prev|`, same sign) that would PAY significant funding (`sign(w_tgt)*c_fund_last > defer_thresh`)
    until right after settlement (`hrs % 8 == 0`), saving funding bills with ZERO round-trip fee churn.
    """
    w_in = np.asarray(weights_1h, dtype=np.float64)
    T, N = w_in.shape
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    odd_idx = {n: i for i, n in enumerate(bundle_1h.odd_names)}
    c_fund_last = np.asarray(bundle_1h.X_odd[:, :, odd_idx['c_fund_last']], dtype=np.float64)
    hrs = bundle_1h.timestamps.hour.to_numpy(np.int64)

    out = np.zeros((T, N), dtype=np.float32)
    w_prev = np.zeros(N, dtype=np.float64)
    snap_fund = np.zeros(N, dtype=np.float64)
    d_th = float(defer_thresh)

    for t in range(T):
        al = alive[t]
        wt = np.where(al, w_in[t], 0.0)
        if not np.any(al) or float(np.sum(np.abs(wt))) <= 1e-12:
            w_prev[:] = 0.0
            continue
        wp = np.where(al, w_prev, 0.0)
        hm = int(hrs[t] % 8)
        if hm == 6:
            snap_fund = np.where(al, c_fund_last[t], 0.0)
        if hm in (6, 7):
            pay_f = np.maximum(0.0, np.sign(wt) * snap_fund)
            is_inc = (np.abs(wt) > np.abs(wp) + 1e-9) & ((wt * wp) >= -1e-12)
            defer_mask = is_inc & (pay_f > d_th)
            w_c = np.where(defer_mask, wp, wt)
        else:
            w_c = wt
        w_exec = project_c0_strict(w_c, al, max_coin=max_coin, max_net=max_net, max_gross=max_gross)
        w_prev = w_exec
        out[t] = w_exec.astype(np.float32)
    return out


def eval_1h_maker_taker_execution(
    bundle_1h: HourlyMarketBundle,
    weights_1h: np.ndarray,
    *,
    mode: str = 'maker_contra',     # 'taker' | 'maker_all' | 'maker_smart' | 'maker_contra'
    dt_min: float = 5.0,            # Passive resting timeout in minutes (1, 5, 15, 60)
    maker_fee: float = 0.00018,     # Binance Perp VIP0/1 maker fee (1.8 bps)
    taker_fee: float = 0.00040,     # Binance Perp taker fee (4.0 bps)
    half_spread_bps: float = 0.0,   # Optional passive touch spread capture (0.0 conservative, 1.0 realistic)
    maker_imp_mult: float = 0.25,   # Reduced temporary impact for passive fills
    contra_th: float = -0.15,       # Contra-flow threshold on sign(dw)*p_taker1h
    start: str = '2024-01-01',
    end: str = '2026-09-01',
) -> dict[str, Any]:
    """Realistic 1h Maker/Taker passive-entry fill simulator with explicit adverse selection & missed-runaway chase."""
    ts = bundle_1h.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end)))
    prev_idx = np.maximum(oix - 1, 0)

    odd_idx = {n: i for i, n in enumerate(bundle_1h.odd_names)}
    p_taker1h = np.asarray(bundle_1h.X_odd[:, :, odd_idx['p_taker1h']], dtype=np.float64)

    w_tgt = np.asarray(weights_1h[prev_idx], dtype=np.float64)
    r_oos = np.asarray(bundle_1h.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle_1h.funding[oix], dtype=np.float64)
    sig_prev = np.asarray(bundle_1h.vol_ref[prev_idx], dtype=np.float64)
    v6_prev = np.asarray(bundle_1h.v6[prev_idx], dtype=np.float64)
    flow_prev = p_taker1h[prev_idx]

    frac_t = float(np.clip(dt_min, 0.25, 60.0)) / 60.0
    sqrt_t = math.sqrt(frac_t)
    hs_rate = float(half_spread_bps) * 1e-4

    T_o, N = w_tgt.shape
    w_held = np.zeros(N, dtype=np.float64)
    nr_1x = np.zeros(T_o, dtype=np.float64)
    nr_2x = np.zeros(T_o, dtype=np.float64)
    mk_vol = 0.0
    tk_vol = 0.0
    adv_drag_tot = 0.0
    fee_tot = 0.0

    for k in range(T_o):
        wt = w_tgt[k]
        dw = wt - w_held
        abs_dw = np.abs(dw)
        tot_dw = float(np.sum(abs_dw))
        if tot_dw <= 1e-12 or mode == 'taker':
            fee = float(taker_fee) * float(np.sum(abs_dw))
            imp = 0.05 * float(np.sum(sig_prev[k] * (abs_dw ** 1.5)))
            pnl = float(np.sum(wt * r_oos[k] - wt * f_oos[k]))
            nr_1x[k] = pnl - fee - imp
            nr_2x[k] = pnl - 2.0 * (fee + imp)
            tk_vol += tot_dw
            fee_tot += fee
            w_held = wt
            continue

        gp = float(np.sum(np.abs(w_held)))
        gt = float(np.sum(np.abs(wt)))
        emerg = (gp > 1e-12) and (gt < 0.92 * gp)
        if mode == 'maker_all':
            use_tk = np.zeros(N, dtype=bool)
        elif mode == 'maker_contra':
            if emerg:
                use_tk = np.ones(N, dtype=bool)
            else:
                calm = (v6_prev[k] / np.maximum(sig_prev[k], 1e-4)) <= 1.40
                contra = (np.sign(dw) * flow_prev[k]) <= float(contra_th)
                use_tk = ~(calm & contra)
        elif mode == 'maker_smart':
            if emerg:
                use_tk = np.ones(N, dtype=bool)
            else:
                v_hi = (v6_prev[k] / np.maximum(sig_prev[k], 1e-4)) > 1.50
                chase_f = (np.sign(dw) * flow_prev[k]) > 0.35
                use_tk = v_hi | chase_f
        else:
            raise ValueError(f'Unknown maker/taker mode: {mode}')

        dw_tk = np.where(use_tk, dw, 0.0)
        dw_mk_req = np.where(~use_tk, dw, 0.0)
        r_sub = sqrt_t * r_oos[k]
        sig_sub = max(sqrt_t, 1e-3) * np.maximum(sig_prev[k], 0.002)
        # Strictly sign-even directional drift z = sign(dw) * r_sub / sig_sub
        z = (np.sign(dw_mk_req) * r_sub) / sig_sub
        base_p = min(0.85, 0.35 + 0.50 * (sqrt_t ** 0.7))
        p_fill = np.clip(base_p * (0.40 - z) / 0.55, 0.0, 1.0)
        dw_mk_fill = dw_mk_req * p_fill
        dw_mk_miss = dw_mk_req * (1.0 - p_fill)

        ideal_pnl = float(np.sum(wt * r_oos[k] - wt * f_oos[k]))
        missed_pnl = float(np.sum(dw_mk_miss * r_sub))
        maker_slip = float(np.sum(dw_mk_fill * np.where(z > 0.0, 0.35 * r_sub, 0.0)))
        spread_cap = hs_rate * float(np.sum(np.abs(dw_mk_fill)))
        pnl = ideal_pnl - missed_pnl - maker_slip + spread_cap
        adv_drag_tot += (missed_pnl + maker_slip)

        abs_tk = np.abs(dw_tk)
        abs_mk = np.abs(dw_mk_fill)
        abs_ch = np.abs(dw_mk_miss)
        fee = float(taker_fee) * float(np.sum(abs_tk) + np.sum(abs_ch)) + float(maker_fee) * float(np.sum(abs_mk))
        imp = 0.05 * float(np.sum(sig_prev[k] * ((abs_tk ** 1.5) + (abs_ch ** 1.5) + float(maker_imp_mult) * (abs_mk ** 1.5))))
        nr_1x[k] = pnl - fee - imp
        nr_2x[k] = pnl - 2.0 * (fee + imp)
        mk_vol += float(np.sum(abs_mk))
        tk_vol += float(np.sum(abs_tk) + np.sum(abs_ch))
        fee_tot += fee
        w_held = wt

    ann = math.sqrt(float(BARS_PER_YEAR_1H))
    sr1 = float(np.mean(nr_1x) / max(np.std(nr_1x, ddof=1), 1e-12) * ann)
    sr2 = float(np.mean(nr_2x) / max(np.std(nr_2x, ddof=1), 1e-12) * ann)
    eq = np.cumprod(np.maximum(1.0 + nr_1x, 1e-6))
    mdd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0) * 100.0)
    years = float(T_o) / float(BARS_PER_YEAR_1H)
    ann_ret = float(((eq[-1] ** (1.0 / max(years, 1e-4))) - 1.0) * 100.0)
    return {
        'mode': mode,
        'dt_min': float(dt_min),
        'half_spread_bps': float(half_spread_bps),
        'sr_1x': round(sr1, 4),
        'sr_2x': round(sr2, 4),
        'ann_ret_pct': round(ann_ret, 2),
        'mdd_pct': round(mdd, 2),
        'maker_fill_share_pct': round(100.0 * mk_vol / max(mk_vol + tk_vol, 1e-12), 2),
        'adv_sel_drag_tot_pct': round(adv_drag_tot * 100.0, 2),
        'fee_cost_tot_pct': round(fee_tot * 100.0, 2),
    }


def export_candidate_npz(
    path: Path,
    weights_4h: np.ndarray,
    bundle_4h: CryptoMarketBundle,
    meta: dict[str, Any],
    *,
    start: str = '2024-01-01',
    max_coin: float = 0.18,
    max_gross: float = 2.0,
    max_net: float = 0.05,
) -> dict[str, Any]:
    """Atomically export a charter-verified candidate weight matrix `.npz` + `.sha256` inside agent08 folder."""
    import hashlib
    import json
    import os
    from tempfile import NamedTemporaryFile

    w32 = np.asarray(weights_4h, dtype=np.float32)
    assert w32.shape == bundle_4h.ret1.shape, f'Shape mismatch: {w32.shape} vs {bundle_4h.ret1.shape}'
    assert np.isfinite(w32).all(), 'Non-finite weights'
    dead_max = float(np.max(np.abs(w32[~bundle_4h.alive]))) if np.any(~bundle_4h.alive) else 0.0
    pre_oos_max = float(np.max(np.abs(w32[bundle_4h.timestamps < pd.Timestamp(start)])))
    mc = float(np.max(np.abs(w32)))
    mg = float(np.max(np.sum(np.abs(w32), axis=1)))
    mn = float(np.max(np.abs(np.sum(w32, axis=1))))
    assert dead_max == 0.0, f'dead_max={dead_max}'
    assert pre_oos_max == 0.0, f'pre_oos_max={pre_oos_max}'
    assert mc <= max_coin + 1e-6, f'max_coin={mc}'
    assert mg <= max_gross + 1e-6, f'max_gross={mg}'
    assert mn <= max_net + 1e-5, f'max_abs_net={mn}'

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out_path.parent, prefix=f'.{out_path.name}.', suffix='.npz', delete=False) as tf:
        np.savez_compressed(
            tf,
            weights=w32,
            weights_4h=w32,
            data_sha256=np.array(bundle_4h.data_sha256),
            symbols=np.array(bundle_4h.symbols),
            meta_json=np.array(json.dumps(meta)),
        )
        tmp = tf.name
    os.replace(tmp, out_path)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    out_path.with_suffix('.npz.sha256').write_text(f'{sha}  {out_path.name}\n', encoding='utf-8')
    return {
        'path': str(out_path),
        'sha256': sha,
        'max_coin_abs': round(mc, 6),
        'max_gross': round(mg, 6),
        'max_abs_net': round(mn, 6),
        'dead_coin_max_abs_w': dead_max,
        'pre_oos_max_abs_w': pre_oos_max,
    }
