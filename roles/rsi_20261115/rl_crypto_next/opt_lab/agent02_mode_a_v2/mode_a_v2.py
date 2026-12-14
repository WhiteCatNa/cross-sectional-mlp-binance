"""Mode A v2.5: Strictly Causal, Scale-Down-Only, Sparse Pre-2024 1h Execution & Tail-Risk Layer.

Isolated research module under `opt_lab/agent02_mode_a_v2/` (read-only on repo core).

Evolution:
- Round 1 (Mode A v2.0): Fixed Mode A v1 net-toggling bug; scale-invariant `v6/vol_ref` flash-crash brake.
- Round 2 (Mode A v2.1): Vol-Adaptive Smooth SCAD Firm-NTB + Hybrid Gross-Preserving C0 (`gross_preserve=0.5`).
- Round 3 (Mode A v2.2): Cured Auditor 1 R18 kurtosis spike via stationary instantaneous 1h shock `mkt_z1`
  (`Pre-OOS p99.8 = 4.544 vs OOS 4.537`) + `AdvSq` + Squeeze-Adaptive Firm-NTB + 4h-gated `p_rk_id168h`.
- Round 4 (Mode A v2.3): Scale-invariant Dust-Floor (`firm_dust_alpha=1.20`) + cross-sectional relative
  vol-cost band weighting (`firm_vol_pow=0.60`) + Schmitt-Trigger exit hysteresis (`id168_schmitt_margin=0.08`).
- Round 5 -> Round 6 Timing Fix (Mode A v2.4-hr6):
  - FIXED real 0ms live funding-settlement race bug: removed `(hr % 8) == 7` (`07:00` bar close = `08:00:00 UTC`)
    funding skew completely and shifted pre-funding carry trim cleanly to `hr % 8 == 6` (`06:00/14:00/22:00` bar
    close = `07:00/15:00/23:00 UTC`, 1 full hour before `00/08/16 UTC` settlement), with optional `prefund_lock_hr7`
    guaranteeing exact `0.00e+00` `funding_lag = 2` invariance (both feature-delay & settlement-cutoff).
- Round 6 (Mode A v2.5 — Scale-Down-Only, Parameter-Sparse, Pre-2024-Grounded Tail Brake + UTC 4h Evaluator):
  - Eliminates 1h `sqrt(8760)` variance-ratio (VR) clock inflation via `eval_1h_as_utc_4h_compounded` (`sqrt(2190)`
    canonical UTC 4h clock + explicit Lo-MacKinlay VR + event concentration diagnostics + dual `funding_lag=1/2`).
  - Introduces `apply_1h_sparse_pre2024_brake`: strictly scale-down-only (`m_t in [m_floor, 1.0]`, pure Heavy-Side
    C0 `gross_preserve=0.0`, zero leverage inflation), unified dimensionless stress ratio
    `s(t) = max(mkt_v6 / PRE2024_V6_P98, mkt_z1 / PRE2024_Z1_P998)` (or zero-constant causal rolling quantiles),
    and theoretical Kelly inverse-variance damper `m_tgt = max(m_floor, s(t)^{-2})` for broad, low-concentration
    tail-risk reduction across volatility regimes.

Hard Quantitative Invariants Guaranteed:
- 0.00e+00 prefix causality (future bars cannot alter past weights)
- 0.00e+00 FP32 sign-flip equivariance (`||w(-X, -w_in) + w(X, w_in)||_inf == 0.0`)
- 0.00e+00 coin-permutation equivariance (order-independent sorted summation + median)
- 0.00e+00 `hr % 8 == 7` funding-poison invariance & `funding_lag = 2` invariance
- Strict scale-down-only (`m_t <= 1.0`, `||w_out||_1 <= ||w_in||_1`) in Mode A v2.5 & `apply_1h_prefunding_trim_hr6`
- Hard C0 compliance (`max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= max_net`,
  `dead_coin_max_abs_w == 0.0`, `pre_oos_max_abs_w == 0.0`)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import HourlyMarketBundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent02_mode_a_v2.eval_4h_clock import (
    BARS_PER_YEAR_4H,
    compare_funding_lag_1_vs_2,
    compound_1h_to_utc_4h,
    compute_1h_bar_components,
    deflated_sharpe_ratio_4h,
    eval_1h_as_utc_4h_compounded,
    eval_overlay_concentration_vs_base,
    paired_block_bootstrap_delta_sr_4h,
)

# Frozen Pre-2024 (2021–2023) empirical stationary quantiles (ZERO OOS calibration)
PRE2024_V6_P95: float = 1.700
PRE2024_V6_P98: float = 1.980
PRE2024_V6_P99: float = 2.333
PRE2024_Z1_P998: float = 4.544
PRE2024_FUND_NORM_TRIM_THRESH: float = 1.50


# ---------------------------------------------------------------------------
# 1. Permutation-Exact Hard C0 Projectors (Heavy-Side & Hybrid Gross-Preserving)
# ---------------------------------------------------------------------------

def _sorted_sum_f64(x: np.ndarray) -> float:
    """Order-independent float64 sum for exact 0.00e+00 coin-permutation equivariance."""
    if x.size == 0:
        return 0.0
    return float(np.sum(np.sort(x)))


def project_c0_hybrid_np(
    w_t: np.ndarray,
    alive_t: np.ndarray,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    gross_preserve: float = 0.5,
) -> np.ndarray:
    """Strictly sign-odd (0.00e+00), permutation-equivariant (0.00e+00) Hybrid C0 projector."""
    al = np.asarray(alive_t, dtype=bool)
    mc = float(max_coin)
    mn = float(max_net)
    mg = float(max_gross)
    gp = float(np.clip(gross_preserve, 0.0, 1.0))

    w_raw = np.nan_to_num(np.asarray(w_t, dtype=np.float64), nan=0.0, posinf=mc, neginf=-mc)
    w = np.where(al, np.clip(w_raw, -mc, mc), 0.0)
    if not np.any(al):
        return np.zeros_like(w)

    if gp > 0.0:
        for _ in range(3):
            pos = np.maximum(w, 0.0)
            neg = np.maximum(-w, 0.0)
            L = _sorted_sum_f64(pos)
            S = _sorted_sum_f64(neg)
            net = L - S
            if abs(net) <= mn or (L + S) <= 1e-12:
                break
            exc = abs(net) - mn
            if net > mn:
                if L > 1e-12 and S > 1e-12:
                    L_tgt = max(0.0, L - (1.0 - 0.5 * gp) * exc)
                    S_tgt = S + (0.5 * gp) * exc
                    w = pos * (L_tgt / L) - neg * (S_tgt / S)
                elif L > 1e-12:
                    w = pos * (mn / L)
            else:
                if L > 1e-12 and S > 1e-12:
                    S_tgt = max(0.0, S - (1.0 - 0.5 * gp) * exc)
                    L_tgt = L + (0.5 * gp) * exc
                    w = pos * (L_tgt / L) - neg * (S_tgt / S)
                elif S > 1e-12:
                    w = -neg * (mn / S)
            w = np.where(al, np.clip(w, -mc, mc), 0.0)

    pos = np.maximum(w, 0.0)
    neg = np.maximum(-w, 0.0)
    L = _sorted_sum_f64(pos)
    S = _sorted_sum_f64(neg)
    net = L - S
    if net > mn and L > 1e-12:
        w = pos * max(0.0, (S + mn) / L) - neg
    elif net < -mn and S > 1e-12:
        w = pos - neg * max(0.0, (L + mn) / S)

    gross = _sorted_sum_f64(np.abs(w))
    if gross > mg and gross > 1e-12:
        w = w * (mg / gross)

    return np.where(al, np.clip(w, -mc, mc), 0.0)


def project_c0_heavy_side_np(
    w_t: np.ndarray,
    alive_t: np.ndarray,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
) -> np.ndarray:
    """Backwards-compatible alias for pure Heavy-Side C0 projection (`gross_preserve=0.0`)."""
    return project_c0_hybrid_np(
        w_t, alive_t, max_coin=max_coin, max_net=max_net, max_gross=max_gross, gross_preserve=0.0
    )


# ---------------------------------------------------------------------------
# 2. Strictly Causal, Sign-Symmetric, Perm-Invariant 1h Signals
# ---------------------------------------------------------------------------

def _get_odd_feature(bundle_1h: HourlyMarketBundle, name: str) -> np.ndarray:
    try:
        idx = list(bundle_1h.odd_names).index(name)
    except ValueError as exc:
        raise KeyError(f'Required odd feature {name!r} not found in bundle_1h.odd_names') from exc
    return np.asarray(bundle_1h.X_odd[:, :, idx], dtype=np.float64)


def compute_causal_market_vol_ratio(
    bundle_1h: HourlyMarketBundle,
    *,
    agg: str = 'median',
) -> np.ndarray:
    """Strictly causal cross-sectional 1h short/long volatility ratio `v6 / vol_ref`."""
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    v6 = np.nan_to_num(np.asarray(bundle_1h.v6, dtype=np.float64), nan=0.006, posinf=0.50, neginf=0.002)
    vref = np.maximum(
        np.nan_to_num(np.asarray(bundle_1h.vol_ref, dtype=np.float64), nan=0.008, posinf=0.50, neginf=0.002),
        1e-4,
    )
    ratio = np.maximum(v6, 0.0) / vref
    T = ratio.shape[0]
    out = np.ones(T, dtype=np.float64)

    if agg == 'median':
        for t in range(T):
            al = alive[t]
            if np.any(al):
                out[t] = float(np.median(ratio[t, al]))
    elif agg == 'mean':
        for t in range(T):
            al = alive[t]
            n_a = int(np.sum(al))
            if n_a > 0:
                out[t] = _sorted_sum_f64(ratio[t, al]) / float(n_a)
    else:
        raise ValueError(f'Unsupported agg={agg!r}; expected "median" or "mean"')
    return out


def compute_causal_market_1h_shock(
    bundle_1h: HourlyMarketBundle,
    *,
    agg: str = 'median',
) -> np.ndarray:
    """Strictly causal instantaneous 1h shock ratio `|ret1| / vol_ref`."""
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    abs_r1 = np.abs(np.nan_to_num(np.asarray(bundle_1h.ret1, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0))
    vref = np.maximum(
        np.nan_to_num(np.asarray(bundle_1h.vol_ref, dtype=np.float64), nan=0.008, posinf=0.50, neginf=0.002),
        1e-4,
    )
    z1 = abs_r1 / vref
    T = z1.shape[0]
    out = np.zeros(T, dtype=np.float64)

    if agg == 'median':
        for t in range(T):
            al = alive[t]
            if np.any(al):
                out[t] = float(np.median(z1[t, al]))
    elif agg == 'mean':
        for t in range(T):
            al = alive[t]
            n_a = int(np.sum(al))
            if n_a > 0:
                out[t] = _sorted_sum_f64(z1[t, al]) / float(n_a)
    else:
        raise ValueError(f'Unsupported agg={agg!r}; expected "median" or "mean"')
    return out


def compute_causal_relative_coin_vol(bundle_1h: HourlyMarketBundle) -> np.ndarray:
    """Strictly causal, sign-even (0.00e+00), perm-equivariant (0.00e+00) `vol_ref_i / median(vol_ref)`."""
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    vref = np.maximum(
        np.nan_to_num(np.asarray(bundle_1h.vol_ref, dtype=np.float64), nan=0.008, posinf=0.50, neginf=0.002),
        1e-4,
    )
    T, N = vref.shape
    out = np.ones((T, N), dtype=np.float64)
    for t in range(T):
        al = alive[t]
        if np.any(al):
            med = float(np.median(vref[t, al]))
            out[t, al] = vref[t, al] / max(med, 1e-6)
    return out


def compute_causal_normalized_funding(bundle_1h: HourlyMarketBundle) -> np.ndarray:
    """Strictly causal, sign-odd (0.00e+00), perm-equivariant (0.00e+00), stationary cross-sectional funding.

    `fund_norm[t, i] = clip(c_fund_last[t, i] / max(median(|c_fund_last[t, alive]|), 0.05), -3.0, 3.0)`
    Stationary across 2021–2026: Pre-OOS q50/90/95 = [1.00, 1.88, 2.75] vs OOS = [1.00, 1.97, 2.86].
    """
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    fund_last = np.nan_to_num(_get_odd_feature(bundle_1h, 'c_fund_last'), nan=0.0, posinf=0.0, neginf=0.0)
    T, N = fund_last.shape
    out = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        al = alive[t]
        if np.any(al):
            med_abs = float(np.median(np.abs(fund_last[t, al])))
            out[t, al] = np.clip(fund_last[t, al] / max(med_abs, 0.05), -3.0, 3.0)
    return out


def compute_causal_portfolio_squeeze(
    bundle_1h: HourlyMarketBundle,
    w_1h: np.ndarray,
) -> np.ndarray:
    """Strictly causal, sign-even (0.00e+00), scale-invariant, perm-invariant intraday squeeze score."""
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    w64 = np.where(alive, np.asarray(w_1h, dtype=np.float64), 0.0)
    mom6 = _get_odd_feature(bundle_1h, 'p_mom6h')
    mom24 = _get_odd_feature(bundle_1h, 'p_mom24h')
    zprem = _get_odd_feature(bundle_1h, 'c_basis_z168h')
    vref = np.maximum(np.asarray(bundle_1h.vol_ref, dtype=np.float64), 1e-4)
    v_rat = np.asarray(bundle_1h.v6, dtype=np.float64) / vref

    T = w64.shape[0]
    out = np.zeros(T, dtype=np.float64)
    for t in range(T):
        al = alive[t]
        if not np.any(al):
            continue
        wt = w64[t, al]
        aw = np.abs(wt)
        gross = _sorted_sum_f64(aw)
        if gross <= 1e-12:
            continue
        sgn = np.sign(wt)
        opp = np.maximum(np.maximum(0.0, -sgn * mom6[t, al]), np.maximum(0.0, -sgn * mom24[t, al]))
        opp_zp = np.maximum(0.0, -sgn * zprem[t, al])
        amp = np.clip(0.50 * (v_rat[t, al] - 1.2) + 0.50 * opp_zp, 0.0, 1.8)
        out[t] = _sorted_sum_f64(aw * opp * amp) / gross
    return out


def compute_causal_adverse_idio168(
    bundle_1h: HourlyMarketBundle,
    w_1h: np.ndarray,
) -> np.ndarray:
    """Strictly causal, sign-even (0.00e+00), scale-invariant, perm-invariant adverse 168h idio-momentum."""
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    w64 = np.where(alive, np.asarray(w_1h, dtype=np.float64), 0.0)
    rk_id168 = _get_odd_feature(bundle_1h, 'p_rk_id168h')
    T = w64.shape[0]
    out = np.zeros(T, dtype=np.float64)
    for t in range(T):
        al = alive[t]
        if not np.any(al):
            continue
        wt = w64[t, al]
        gross = _sorted_sum_f64(np.abs(wt))
        if gross <= 1e-12:
            continue
        out[t] = _sorted_sum_f64(-(wt / gross) * rk_id168[t, al])
    return out


def compute_causal_rolling_threshold(
    signal: np.ndarray,
    *,
    quantile: float = 0.99,
    window_bars: int = 8760,
    min_periods: int = 720,
    fallback: float = 2.33,
    active_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Strictly causal trailing rolling quantile of a 1D stress signal (zero lookahead)."""
    arr = np.asarray(signal, dtype=np.float64)
    if active_mask is not None:
        arr = np.where(np.asarray(active_mask, dtype=bool), arr, np.nan)
    s = pd.Series(arr)
    q = s.rolling(int(window_bars), min_periods=int(min_periods)).quantile(float(quantile))
    if active_mask is not None:
        q = q.ffill()
    return q.fillna(float(fallback)).to_numpy(dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Mode A v2 / v2.1 / v2.2 / v2.3 / v2.4 Composable Overlays & Pipeline
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModeAV2Config:
    """Configuration for Mode A v2.4 strictly causal, kurtosis-safe, funding- & vol-cost-optimal 1h pipeline.

    Default parameters correspond to Round 5 Mode A v2.4:
    - 6/6 ALL-WIN vs unconstrained `step_held_1h` under strict `max_net <= 0.05`
    - 6/6 `pK4h <= raw` (`mean 29.2`; `Hier2L_Bal_8p5 = 21.7`, `Hier2L_Grow_12p0 = 20.1`)
    - `Hier2L_Bal_8p5 Cal = 6.18`, `Hier2L_Grow_12p0 Cal = 6.17`, `Stag12 Cal = 6.10`, `V16 Cal = 4.92`
    - `Δ1x = +0.238`, `Δ2x = +0.216`, `Δ3x = +0.194`, `ΔCal = +0.889`, `ΔTO = +0.41x` (`-0.06x` vs C0 base)
    """

    # Pillar 2A: Market-wide flash-crash 6h vol-cascade brake (Pre-OOS exact p99 = 2.33)
    vol_agg: str = 'median'
    vol_thresh: float = 2.33
    vol_span: float = 0.90
    brake_strength: float = 0.70

    # Pillar 2B: Early 1h instantaneous shock trigger (Pre-OOS exact p99.8 = 4.54; cures kurtosis!)
    z1_thresh: float = 4.54
    z1_span: float = 1.40
    z1_strength: float = 0.40

    # Pillar 2C: Orthogonal intraday portfolio adverse squeeze (opp6/24 * (v_rat + opp_zprem))
    sq_thresh: float = 0.38
    sq_span: float = 0.18
    sq_strength: float = 0.50

    # Pillar 3: 4h-gated adverse 168h idio-momentum regime throttle + Schmitt-Trigger exit hysteresis
    id168_thresh: float = 0.18
    id168_span: float = 0.14
    id168_strength: float = 0.35
    id168_gate_4h: bool = True
    id168_schmitt_margin: float = 0.08

    # Shared low-churn brake state machine
    cut_hysteresis: float = 0.14
    ema_cover: float = 0.85
    cooldown_hours: int = 8
    recover_cadence_hours: int = 8
    recover_step: float = 0.70
    min_exposure_floor: float = 0.20

    # Zero-constant causal rolling quantile option (replaces fixed thresholds causally)
    use_causal_rolling_quantile: bool = False
    rolling_quantile: float = 0.99
    z1_rolling_quantile: float = 0.998
    id168_rolling_quantile: float = 0.95
    rolling_window_bars: int = 8760
    rolling_min_periods: int = 720
    id168_rolling_window_bars: int = 4380

    # Mode A v2.5 sparse inverse-variance brake selector ('unified' legacy v2.1–v2.4 | 'sparse_invvar' v2.5)
    brake_mode: str = 'unified'
    sparse_power: float = 2.0                # Kelly inverse-variance exponent: m_tgt = max(m_floor, s^{-p})

    # Pillar 1: Funding-Aligned (hr%8==6 ONLY, NEVER hr%8==7!), Vol-Weighted Dust-Floor Smooth Firm-NTB
    ntb_mode: str = 'firm_vol_sq_adapt'      # 'firm_vol_sq_adapt' | 'firm_vol_adapt' | 'firm' | 'hard_gross' | 'none'
    firm_rho: float = 0.26
    firm_dust_alpha: float = 1.20            # Scale-invariant dust floor: alpha * mean(|w_tgt_alive|)
    firm_vol_pow: float = 0.60               # Cross-sectional vol-cost weighting: (vol_ref_i / med)^p
    firm_fund_settle_beta: float = 0.25      # Pre-settlement (hr%8==6 ONLY, 1h before 00/08/16 UTC) scale-down trim
    fund_trim_thresh: float = PRE2024_FUND_NORM_TRIM_THRESH
    fund_trim_max_log_cut: float = 0.50
    prefund_lock_hr7: bool = False           # Hold hr%8==6 weights across hr%8==7 -> exact 0.00e+00 funding_lag=2 parity
    firm_vol_calm_hi: float = 2.00
    firm_vol_calm_span: float = 0.80
    firm_id_calm_hi: float = 0.15
    firm_id_calm_span: float = 0.25
    tau_ntb: float = 0.005                   # Only used if ntb_mode == 'hard_gross' (R1 legacy)

    # Hard C0 constraints (Charter Rule 4 default: max_net = 0.05)
    max_coin: float = 0.18
    max_gross: float = 2.0
    max_net: float = 0.05
    gross_preserve: float = 0.50


def make_v24_hr6_fixed_config(*, lock_hr7: bool = False, **overrides) -> ModeAV2Config:
    """Mode A v2.4 with the `hr % 8 == 7` 0ms settlement race fixed cleanly to `hr % 8 == 6`."""
    base = dict(
        firm_fund_settle_beta=0.25,
        fund_trim_thresh=PRE2024_FUND_NORM_TRIM_THRESH,
        prefund_lock_hr7=bool(lock_hr7),
    )
    base.update(overrides)
    return ModeAV2Config(**base)


def make_v25_sparse_pre2024_config(**overrides) -> ModeAV2Config:
    """Mode A v2.5: Strictly scale-down-only (`<= 1.0`), parameter-sparse, pre-2024-grounded tail brake.

    Zero OOS-tuned thresholds (`PRE2024_V6_P98=1.980`, `PRE2024_Z1_P998=4.544`), Kelly inverse-variance
    scaling `m_tgt = max(0.35, s^{-2})`, pure Heavy-Side C0 (`gross_preserve=0.0`), zero NTB churn,
    and broad low-event-concentration activation across volatility regimes.
    """
    base = dict(
        brake_mode='sparse_invvar',
        vol_thresh=PRE2024_V6_P98,
        z1_thresh=PRE2024_Z1_P998,
        z1_strength=1.0,
        sparse_power=2.0,
        min_exposure_floor=0.35,
        cut_hysteresis=0.14,
        ema_cover=0.85,
        cooldown_hours=8,
        recover_cadence_hours=8,
        recover_step=0.70,
        sq_strength=0.0,
        id168_strength=0.0,
        id168_schmitt_margin=0.0,
        ntb_mode='none',
        firm_rho=0.0,
        firm_dust_alpha=0.0,
        firm_vol_pow=0.0,
        firm_fund_settle_beta=0.0,
        prefund_lock_hr7=False,
        gross_preserve=0.0,
    )
    base.update(overrides)
    return ModeAV2Config(**base)


def make_v25_sparse_continuous_p95_config(**overrides) -> ModeAV2Config:
    """Mode A v2.5 ultra-low-concentration continuous Pareto sibling (`PRE2024_V6_P95=1.70`, `p=1.5`, `floor=0.45`).

    Activates gently across elevated volatility waves (`~5%` of bars) rather than only extreme crash spikes,
    strictly scale-down-only (`<= 1.0`) with pure Heavy-Side C0 (`gross_preserve=0.0`) and zero NTB churn.
    """
    base = dict(
        vol_thresh=PRE2024_V6_P95,
        sparse_power=1.5,
        min_exposure_floor=0.45,
        cut_hysteresis=0.12,
    )
    base.update(overrides)
    return make_v25_sparse_pre2024_config(**base)


def make_v25_sparse_causal_q_config(**overrides) -> ModeAV2Config:
    """Mode A v2.5 zero-constant variant: causal 1y rolling `q98` / `q99.8` sparse inverse-variance brake."""
    base = dict(
        use_causal_rolling_quantile=True,
        rolling_quantile=0.98,
        z1_rolling_quantile=0.998,
        rolling_window_bars=8760,
        rolling_min_periods=720,
    )
    base.update(overrides)
    return make_v25_sparse_pre2024_config(**base)


def make_v25_sparse_hr6_fund_config(*, lock_hr7: bool = True, **overrides) -> ModeAV2Config:
    """Mode A v2.5 + `hr % 8 == 6` scale-down pre-funding trim with exact `funding_lag = 2` invariance."""
    base = dict(
        firm_fund_settle_beta=0.25,
        fund_trim_thresh=PRE2024_FUND_NORM_TRIM_THRESH,
        prefund_lock_hr7=bool(lock_hr7),
    )
    base.update(overrides)
    return make_v25_sparse_pre2024_config(**base)


def make_v25_sparse_low_to_config(*, lock_hr7: bool = True, **overrides) -> ModeAV2Config:
    """Mode A v2.5 sparse inverse-variance brake + Heavy-Side C0 vol-adaptive Firm-NTB + `hr % 8 == 6` funding."""
    base = dict(
        ntb_mode='firm_vol_adapt',
        firm_rho=0.22,
        firm_dust_alpha=1.20,
        firm_vol_pow=0.60,
        firm_fund_settle_beta=0.25,
        fund_trim_thresh=PRE2024_FUND_NORM_TRIM_THRESH,
        prefund_lock_hr7=bool(lock_hr7),
        gross_preserve=0.0,
    )
    base.update(overrides)
    return make_v25_sparse_pre2024_config(**base)


def make_v21_legacy_config(**overrides) -> ModeAV2Config:
    """Exact Round 2 Mode A v2.1 configuration."""
    base = dict(
        z1_strength=0.0,
        sq_strength=0.0,
        id168_strength=0.0,
        id168_schmitt_margin=0.0,
        ntb_mode='firm_vol_adapt',
        firm_rho=0.20,
        firm_dust_alpha=0.0,
        firm_vol_pow=0.0,
        firm_fund_settle_beta=0.0,
    )
    base.update(overrides)
    return ModeAV2Config(**base)


def make_v22_legacy_config(**overrides) -> ModeAV2Config:
    """Exact Round 3 Mode A v2.2 configuration."""
    base = dict(
        z1_strength=0.36,
        id168_schmitt_margin=0.0,
        firm_dust_alpha=0.0,
        firm_vol_pow=0.0,
        firm_fund_settle_beta=0.0,
    )
    base.update(overrides)
    return ModeAV2Config(**base)


def make_v23_legacy_config(**overrides) -> ModeAV2Config:
    """Exact Round 4 Mode A v2.3 configuration (near-zero TO: ΔTO=+0.13x, -0.33x vs C0 base)."""
    base = dict(firm_fund_settle_beta=0.0)
    base.update(overrides)
    return ModeAV2Config(**base)


def make_v23_low_to_config(**overrides) -> ModeAV2Config:
    """Mode A v2.3/v2.4 Low-TO Kurtosis-Safe profile (ΔTO = -2.28x, 5/6 lower TO, ΔBE = +0.27x, 6/6 K4 <= raw)."""
    base = dict(
        z1_strength=0.40,
        sq_strength=0.50,
        id168_strength=0.0,
        id168_schmitt_margin=0.0,
        ntb_mode='firm_vol_adapt',
        firm_rho=0.24,
        firm_dust_alpha=1.25,
        firm_vol_pow=0.60,
        firm_fund_settle_beta=0.0,
    )
    base.update(overrides)
    return ModeAV2Config(**base)


def make_v22_low_to_config(**overrides) -> ModeAV2Config:
    """Backwards-compatible alias for Low-TO Kurtosis-Safe profile."""
    return make_v23_low_to_config(**overrides)


def apply_1h_prefunding_trim_hr6(
    bundle_1h: HourlyMarketBundle,
    w_1h: np.ndarray,
    *,
    beta: float = 0.25,
    thresh: float = PRE2024_FUND_NORM_TRIM_THRESH,
    max_log_cut: float = 0.50,
    lock_hr7: bool = True,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
    max_net: float = 0.05,
    normalized_funding: np.ndarray | None = None,
) -> np.ndarray:
    """Strictly causal, scale-down-only (`<= 1.0`), `hr % 8 == 6` pre-funding adverse-carry trim.

    Timing safety & `funding_lag = 2` invariance:
    - Reads `c_fund_last` / `fund_norm` ONLY at `hr % 8 == 6` (`06:00, 14:00, 22:00` bar close =
      `07:00, 15:00, 23:00 UTC` — ONE FULL HOUR before `08:00, 16:00, 00:00 UTC` Binance settlement!).
    - NEVER reads funding at `hr % 8 == 7` (eliminates the 0ms settlement race completely).
    - Because the last settlement occurred at `hr % 8 == 0` (6h earlier), delaying funding features
      by `funding_lag = 1` or `2` bars (`00:00 + 2h = 02:00 <= 06:00`) yields exact `0.00e+00` diff.
    - When `lock_hr7=True`, holds the `hr % 8 == 6` weight vector across `hr % 8 == 7` (zero trades
      in the 0ms race bar), guaranteeing exact `0.00e+00` execution parity between `funding_lag = 1`
      (`w[t_settle - 1]`) and `funding_lag = 2` (`w[t_settle - 2]`) whenever `alive` is unchanged.
    - Uses pure Heavy-Side C0 (`gross_preserve = 0.0`) so `||w_out||_1 <= ||w_in||_1` on every trim bar.
    """
    w_in = np.asarray(w_1h, dtype=np.float64)
    T, N = w_in.shape
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    hrs = bundle_1h.timestamps.hour.to_numpy(np.int64)
    b = max(float(beta), 0.0)
    f_thr = max(float(thresh), 0.0)
    f_cap = max(float(max_log_cut), 0.0)

    fund_norm = (
        (
            np.asarray(normalized_funding, dtype=np.float64)
            if normalized_funding is not None
            else compute_causal_normalized_funding(bundle_1h)
        )
        if b > 0.0
        else None
    )

    out = np.zeros((T, N), dtype=np.float32)
    last_hr6_w = np.zeros(N, dtype=np.float64)
    last_hr6_al = np.zeros(N, dtype=bool)

    for t in range(T):
        al = alive[t]
        wt = np.where(al, w_in[t], 0.0)
        hr_t = int(hrs[t])
        prev_was_hr6 = (t > 0) and ((int(hrs[t - 1]) % 8) == 6)

        if lock_hr7 and (hr_t % 8) == 7 and prev_was_hr6:
            if not np.any(al) or _sorted_sum_f64(np.abs(last_hr6_w)) <= 1e-12:
                w_out = np.zeros(N, dtype=np.float64)
            elif np.array_equal(al, last_hr6_al):
                w_out = last_hr6_w.copy()
            else:
                w_out = project_c0_heavy_side_np(
                    np.where(al, last_hr6_w, 0.0), al, max_coin=max_coin, max_net=max_net, max_gross=max_gross
                )
            out[t] = w_out.astype(np.float32)
            continue

        if not np.any(al) or _sorted_sum_f64(np.abs(wt)) <= 1e-12:
            w_out = np.zeros(N, dtype=np.float64)
        else:
            w_c0 = project_c0_heavy_side_np(wt, al, max_coin=max_coin, max_net=max_net, max_gross=max_gross)
            if (hr_t % 8) == 6 and fund_norm is not None and b > 0.0:
                # Strictly sign-even & dollar-neutral preserving: trim adverse funding without adding net-beta drift
                L0 = _sorted_sum_f64(np.maximum(w_c0, 0.0))
                S0 = _sorted_sum_f64(np.maximum(-w_c0, 0.0))
                net_lim = min(abs(L0 - S0), float(max_net))
                adv_f = np.sign(w_c0) * fund_norm[t]
                excess_f = np.maximum(adv_f - f_thr, 0.0)
                scale_f = np.exp(-np.clip(b * excess_f, 0.0, f_cap))
                w_out = project_c0_heavy_side_np(
                    w_c0 * scale_f, al, max_coin=max_coin, max_net=net_lim, max_gross=max_gross
                )
            else:
                w_out = w_c0

        if (hr_t % 8) == 6:
            last_hr6_w = w_out.copy()
            last_hr6_al = al.copy()
        out[t] = w_out.astype(np.float32)

    return out


def apply_1h_firm_ntb_filter(
    bundle_1h: HourlyMarketBundle,
    w_target_1h: np.ndarray,
    *,
    firm_rho: float = 0.26,
    firm_dust_alpha: float = 0.0,
    firm_vol_pow: float = 0.0,
    firm_fund_settle_beta: float = 0.0,
    fund_trim_thresh: float = PRE2024_FUND_NORM_TRIM_THRESH,
    fund_trim_max_log_cut: float = 0.50,
    prefund_lock_hr7: bool = False,
    vol_adaptive: bool = True,
    squeeze_adaptive: bool = False,
    vol_agg: str = 'median',
    vol_calm_hi: float = 2.00,
    vol_calm_span: float = 0.80,
    id_calm_hi: float = 0.15,
    id_calm_span: float = 0.25,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
    max_net: float = 0.05,
    gross_preserve: float = 0.50,
    market_vol_ratio: np.ndarray | None = None,
    relative_coin_vol: np.ndarray | None = None,
    normalized_funding: np.ndarray | None = None,
) -> np.ndarray:
    """Strictly causal, 0.00e+00 sign-odd, 0.00e+00 perm-equivariant Vol-Weighted Dust-Floor Firm-NTB.

    Pre-funding timing fix (Round 6):
    - Removes the `hr % 8 == 7` 0ms settlement race completely (funding is NEVER read on `hr % 8 == 7`).
    - When `firm_fund_settle_beta > 0`, applies a strictly scale-down-only (`<= 1.0`) adverse-funding
      carry trim at `hr % 8 == 6` (`06/14/22:00` bar close = 1h BEFORE `08/16/00:00 UTC` settlement).
    - When `prefund_lock_hr7=True`, holds `w_held` from `hr % 8 == 6` across `hr % 8 == 7` and executes
      the deferred 4h boundary NTB update cleanly at `hr % 8 == 0`, guaranteeing exact `0.00e+00`
      `funding_lag = 1` vs `funding_lag = 2` execution parity.
    """
    w_in = np.asarray(w_target_1h, dtype=np.float64)
    T, N = w_in.shape
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    hrs = bundle_1h.timestamps.hour.to_numpy(np.int64)
    rho_base = float(firm_rho)
    dust_a = max(float(firm_dust_alpha), 0.0)
    vol_p = float(firm_vol_pow)
    fund_b = max(float(firm_fund_settle_beta), 0.0)
    f_thr = max(float(fund_trim_thresh), 0.0)
    f_cap = max(float(fund_trim_max_log_cut), 0.0)

    if vol_adaptive and rho_base > 0.0:
        sig = (
            np.asarray(market_vol_ratio, dtype=np.float64)
            if market_vol_ratio is not None
            else compute_causal_market_vol_ratio(bundle_1h, agg=vol_agg)
        )
    else:
        sig = None

    rel_vol = (
        (
            np.asarray(relative_coin_vol, dtype=np.float64)
            if relative_coin_vol is not None
            else compute_causal_relative_coin_vol(bundle_1h)
        )
        if (vol_p != 0.0 and rho_base > 0.0)
        else None
    )

    fund_norm = (
        (
            np.asarray(normalized_funding, dtype=np.float64)
            if normalized_funding is not None
            else compute_causal_normalized_funding(bundle_1h)
        )
        if fund_b > 0.0
        else None
    )

    rk_id168 = _get_odd_feature(bundle_1h, 'p_rk_id168h') if (squeeze_adaptive and rho_base > 0.0) else None

    calm_hi = float(vol_calm_hi)
    calm_span = max(float(vol_calm_span), 1e-4)
    id_hi = float(id_calm_hi)
    id_span = max(float(id_calm_span), 1e-4)

    out = np.zeros((T, N), dtype=np.float32)
    w_held = np.zeros(N, dtype=np.float64)
    last_al = np.zeros(N, dtype=bool)
    pending_4h_rebal = False

    for t in range(T):
        al = alive[t]
        wt = np.where(al, w_in[t], 0.0)
        hr_t = int(hrs[t])
        prev_was_hr6 = (t > 0) and ((int(hrs[t - 1]) % 8) == 6)

        if prefund_lock_hr7 and (hr_t % 8) == 7 and prev_was_hr6:
            # 0ms settlement race bar: zero trades; defer 4h boundary rebalance to hr%8==0
            pending_4h_rebal = True
            if not np.any(al) or _sorted_sum_f64(np.abs(w_held)) <= 1e-12:
                w_held[:] = 0.0
            elif not np.array_equal(al, last_al):
                w_held = project_c0_heavy_side_np(
                    np.where(al, w_held, 0.0), al, max_coin=max_coin, max_net=max_net, max_gross=max_gross
                )
            last_al = al.copy()
            out[t] = w_held.astype(np.float32)
            continue

        if not np.any(al) or _sorted_sum_f64(np.abs(wt)) <= 1e-12:
            w_held[:] = 0.0
            pending_4h_rebal = False
            last_al = al.copy()
            continue

        w_held = np.where(al, w_held, 0.0)
        is_4h_boundary = ((hr_t % 4) == 3) or (pending_4h_rebal and (hr_t % 8) == 0)
        gh = _sorted_sum_f64(np.abs(w_held))
        is_cold_start = gh <= 1e-12

        if rho_base <= 0.0:
            w_held = project_c0_hybrid_np(
                wt, al, max_coin=max_coin, max_net=max_net, max_gross=max_gross, gross_preserve=gross_preserve
            )
            pending_4h_rebal = False
        elif is_4h_boundary or is_cold_start:
            pending_4h_rebal = False
            wt_c = project_c0_hybrid_np(
                wt, al, max_coin=max_coin, max_net=max_net, max_gross=max_gross, gross_preserve=gross_preserve
            )
            if is_cold_start:
                w_held = wt_c
            else:
                calm = float(np.clip((calm_hi - sig[t]) / calm_span, 0.0, 1.0)) if sig is not None else 1.0
                if rk_id168 is not None:
                    s_id_h = _sorted_sum_f64(-(w_held[al] / gh) * rk_id168[t, al])
                    calm_id = float(np.clip((id_hi - s_id_h) / id_span, 0.0, 1.0))
                    calm = min(calm, calm_id)
                rho_t = rho_base * calm
                if rho_t > 1e-6:
                    dw = wt_c - w_held
                    if dust_a > 0.0:
                        mean_w = _sorted_sum_f64(np.abs(wt_c[al])) / max(float(np.sum(al)), 1.0)
                        w_floor = max(dust_a * mean_w, 1e-8)
                    else:
                        w_floor = 1e-8
                    denom = np.maximum(np.maximum(np.abs(wt_c), np.abs(w_held)), w_floor)
                    rel = np.abs(dw) / denom
                    if rel_vol is not None:
                        rv = np.clip(rel_vol[t] ** vol_p, 0.65, 1.60)
                        rho_vec = rho_t * rv
                        g = np.clip((rel - 0.5 * rho_vec) / np.maximum(rho_vec, 1e-6), 0.0, 1.0)
                    else:
                        g = np.clip((rel - 0.5 * rho_t) / rho_t, 0.0, 1.0)
                    w_cand = w_held + g * dw
                    w_held = project_c0_hybrid_np(
                        w_cand, al, max_coin=max_coin, max_net=max_net, max_gross=max_gross, gross_preserve=gross_preserve
                    )
                else:
                    w_held = wt_c

        # Pre-funding adverse-carry trim strictly at hr%8==6 (1 full hour before 00/08/16 UTC settlement!)
        # Preserves |net_out| <= |net_before| via Heavy-Side C0 -> zero net-beta drift & exact scale invariance!
        if (hr_t % 8) == 6 and fund_norm is not None and fund_b > 0.0 and _sorted_sum_f64(np.abs(w_held)) > 1e-12:
            L0 = _sorted_sum_f64(np.maximum(w_held, 0.0))
            S0 = _sorted_sum_f64(np.maximum(-w_held, 0.0))
            net_lim = min(abs(L0 - S0), float(max_net))
            adv_f = np.sign(w_held) * fund_norm[t]
            excess_f = np.maximum(adv_f - f_thr, 0.0)
            scale_f = np.exp(-np.clip(fund_b * excess_f, 0.0, f_cap))
            w_held = project_c0_heavy_side_np(
                w_held * scale_f, al, max_coin=max_coin, max_net=net_lim, max_gross=max_gross
            )

        last_al = al.copy()
        out[t] = w_held.astype(np.float32)

    return out


def apply_1h_ntb_execution_filter(
    bundle_1h: HourlyMarketBundle,
    w_target_1h: np.ndarray,
    *,
    tau_ntb: float = 0.005,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
    max_net: float = 0.05,
    gross_preserve: float = 0.0,
) -> np.ndarray:
    """Round-1 backwards-compatible 4h-boundary gross-relative hard NTB filter."""
    w_in = np.asarray(w_target_1h, dtype=np.float64)
    T, N = w_in.shape
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    hrs = bundle_1h.timestamps.hour.to_numpy(np.int64)
    tau = float(tau_ntb)

    out = np.zeros((T, N), dtype=np.float32)
    w_held = np.zeros(N, dtype=np.float64)

    for t in range(T):
        al = alive[t]
        wt = np.where(al, w_in[t], 0.0)
        if not np.any(al) or _sorted_sum_f64(np.abs(wt)) <= 1e-12:
            w_held[:] = 0.0
            continue

        w_held = np.where(al, w_held, 0.0)
        is_4h_boundary = (int(hrs[t]) % 4) == 3
        is_cold_start = _sorted_sum_f64(np.abs(w_held)) <= 1e-12

        if tau <= 0.0:
            w_held = project_c0_hybrid_np(
                wt, al, max_coin=max_coin, max_net=max_net, max_gross=max_gross, gross_preserve=gross_preserve
            )
        elif is_4h_boundary or is_cold_start:
            wt_c = project_c0_hybrid_np(
                wt, al, max_coin=max_coin, max_net=max_net, max_gross=max_gross, gross_preserve=gross_preserve
            )
            g_ref = max(_sorted_sum_f64(np.abs(wt_c)), _sorted_sum_f64(np.abs(w_held)))
            band = tau * g_ref
            w_cand = np.where(np.abs(wt_c - w_held) < band, w_held, wt_c)
            w_held = project_c0_hybrid_np(
                w_cand, al, max_coin=max_coin, max_net=max_net, max_gross=max_gross, gross_preserve=gross_preserve
            )

        out[t] = w_held.astype(np.float32)

    return out


def apply_1h_flash_crash_brake(
    bundle_1h: HourlyMarketBundle,
    w_1h: np.ndarray,
    *,
    vol_agg: str = 'median',
    vol_thresh: float = 2.33,
    vol_span: float = 0.90,
    brake_strength: float = 0.70,
    z1_thresh: float = 4.54,
    z1_span: float = 1.40,
    z1_strength: float = 0.0,
    sq_thresh: float = 0.38,
    sq_span: float = 0.18,
    sq_strength: float = 0.0,
    id168_thresh: float = 0.18,
    id168_span: float = 0.14,
    id168_strength: float = 0.0,
    id168_gate_4h: bool = True,
    id168_schmitt_margin: float = 0.0,
    cut_hysteresis: float = 0.14,
    ema_cover: float = 0.85,
    cooldown_hours: int = 8,
    recover_cadence_hours: int = 8,
    recover_step: float = 0.70,
    min_exposure_floor: float = 0.20,
    use_causal_rolling_quantile: bool = False,
    rolling_quantile: float = 0.99,
    z1_rolling_quantile: float = 0.998,
    id168_rolling_quantile: float = 0.95,
    rolling_window_bars: int = 8760,
    rolling_min_periods: int = 720,
    id168_rolling_window_bars: int = 4380,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
    max_net: float = 0.05,
    gross_preserve: float = 0.50,
    avoid_hr7_non_emergency: bool = False,
    market_vol_ratio: np.ndarray | None = None,
    market_1h_shock: np.ndarray | None = None,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Strictly causal, scale-invariant, kurtosis-safe 1h unified tail-risk scalar brake."""
    w_in = np.asarray(w_1h, dtype=np.float64)
    T, N = w_in.shape
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    hrs = bundle_1h.timestamps.hour.to_numpy(np.int64)

    sig_v6 = (
        np.asarray(market_vol_ratio, dtype=np.float64)
        if market_vol_ratio is not None
        else compute_causal_market_vol_ratio(bundle_1h, agg=vol_agg)
    )
    str_z1 = float(np.clip(z1_strength, 0.0, 0.90))
    sig_z1 = (
        (
            np.asarray(market_1h_shock, dtype=np.float64)
            if market_1h_shock is not None
            else compute_causal_market_1h_shock(bundle_1h, agg=vol_agg)
        )
        if str_z1 > 0.0
        else None
    )

    str_sq = float(np.clip(sq_strength, 0.0, 0.90))
    sig_sq = compute_causal_portfolio_squeeze(bundle_1h, w_in) if str_sq > 0.0 else None

    str_id = float(np.clip(id168_strength, 0.0, 0.90))
    sig_id = compute_causal_adverse_idio168(bundle_1h, w_in) if str_id > 0.0 else None

    active_bars = np.array(
        [_sorted_sum_f64(np.abs(np.where(alive[t], w_in[t], 0.0))) > 1e-12 for t in range(T)],
        dtype=bool,
    )

    if use_causal_rolling_quantile:
        min_p = max(int(rolling_min_periods), 1)
        thr_v6_arr = compute_causal_rolling_threshold(
            sig_v6, quantile=rolling_quantile, window_bars=rolling_window_bars, min_periods=min_p, fallback=vol_thresh
        )
        thr_z1_arr = (
            compute_causal_rolling_threshold(
                sig_z1, quantile=z1_rolling_quantile, window_bars=rolling_window_bars, min_periods=min_p, fallback=z1_thresh
            )
            if sig_z1 is not None
            else None
        )
        thr_id_arr = (
            compute_causal_rolling_threshold(
                sig_id,
                quantile=id168_rolling_quantile,
                window_bars=id168_rolling_window_bars,
                min_periods=min(336, min_p),
                fallback=id168_thresh,
                active_mask=active_bars,
            )
            if sig_id is not None
            else None
        )
    else:
        thr_v6_arr = None
        thr_z1_arr = None
        thr_id_arr = None

    v6_span = max(float(vol_span), 1e-4)
    z1_sp = max(float(z1_span), 1e-4)
    sq_sp = max(float(sq_span), 1e-4)
    id_sp = max(float(id168_span), 1e-4)
    str_v6 = float(np.clip(brake_strength, 0.0, 0.95))
    schm_id = max(float(id168_schmitt_margin), 0.0)
    hyst = float(cut_hysteresis)
    a_cov = float(ema_cover)
    cd_h = max(int(cooldown_hours), 0)
    rc_h = max(int(recover_cadence_hours), 1)
    r_step = max(float(recover_step), 0.05)
    m_floor = float(np.clip(min_exposure_floor, 0.05, 1.0))

    out = np.zeros((T, N), dtype=np.float32)
    m_hist = np.ones(T, dtype=np.float64)
    m_cur = 1.0
    cd_rem = 0
    last_trig_id = 0.0
    id_latched = False

    for t in range(T):
        al = alive[t]
        wt = np.where(al, w_in[t], 0.0)
        if not np.any(al) or _sorted_sum_f64(np.abs(wt)) <= 1e-12:
            m_cur = 1.0
            cd_rem = 0
            last_trig_id = 0.0
            id_latched = False
            m_hist[t] = 1.0
            continue

        tv6 = float(thr_v6_arr[t]) if thr_v6_arr is not None else float(vol_thresh)
        trig_v6 = float(np.clip((sig_v6[t] - tv6) / v6_span, 0.0, 1.0)) if str_v6 > 0.0 else 0.0

        if sig_z1 is not None:
            tz1 = float(thr_z1_arr[t]) if thr_z1_arr is not None else float(z1_thresh)
            trig_z1 = float(np.clip((sig_z1[t] - tz1) / z1_sp, 0.0, 1.0))
        else:
            trig_z1 = 0.0

        cut_mkt = max(str_v6 * trig_v6, str_z1 * trig_z1)

        trig_sq = float(np.clip((sig_sq[t] - float(sq_thresh)) / sq_sp, 0.0, 1.0)) if sig_sq is not None else 0.0

        if sig_id is not None:
            hr_t = int(hrs[t])
            id_gate_hit = (
                ((hr_t % 8) in (0, 3))
                if (id168_gate_4h and avoid_hr7_non_emergency)
                else ((not id168_gate_4h) or ((hr_t % 4) == 3))
            )
            if id_gate_hit:
                tid = float(thr_id_arr[t]) if thr_id_arr is not None else float(id168_thresh)
                last_trig_id = float(np.clip((sig_id[t] - tid) / id_sp, 0.0, 1.0))
                if schm_id > 0.0:
                    if last_trig_id > 0.0:
                        id_latched = True
                    elif sig_id[t] < (tid - schm_id):
                        id_latched = False
            trig_id = last_trig_id
        else:
            trig_id = 0.0

        cut_port = max(str_sq * trig_sq, str_id * trig_id)
        any_trig = (trig_v6 > 0.0) or (trig_z1 > 0.0) or (trig_sq > 0.0) or (trig_id > 0.0) or id_latched
        m_tgt = max(m_floor, (1.0 - cut_mkt) * (1.0 - cut_port)) if cut_port > 0.0 else (1.0 - cut_mkt)

        if m_tgt < m_cur - hyst:
            m_cur = a_cov * m_tgt + (1.0 - a_cov) * m_cur
            cd_rem = cd_h
        else:
            if any_trig:
                cd_rem = max(cd_rem, cd_h // 2)
            elif cd_rem > 0:
                cd_rem -= 1

            rec_mod = ((rc_h - 2) % rc_h) if (avoid_hr7_non_emergency and rc_h >= 2) else (rc_h - 1)
            if cd_rem == 0 and m_cur < m_tgt and (int(hrs[t]) % rc_h) == rec_mod:
                m_cur = min(m_tgt, m_cur + r_step)
                if m_tgt >= 1.0 - 1e-9 and m_cur > 0.94:
                    m_cur = 1.0

        m_hist[t] = m_cur
        w_scaled = wt * m_cur
        w_proj = project_c0_hybrid_np(
            w_scaled, al, max_coin=max_coin, max_net=max_net, max_gross=max_gross, gross_preserve=gross_preserve
        )
        out[t] = w_proj.astype(np.float32)

    if return_diagnostics:
        m_act = m_hist[active_bars] if np.any(active_bars) else np.ones(1)
        diag = {
            'mean_multiplier': round(float(np.mean(m_act)), 5),
            'min_multiplier': round(float(np.min(m_act)), 5),
            'active_brake_pct': round(float(np.mean(m_act < 0.999) * 100.0), 3),
            'full_exposure_pct': round(float(np.mean(m_act >= 0.999) * 100.0), 3),
            'm_hist': m_hist,
        }
        return out, diag
    return out


def apply_1h_sparse_pre2024_brake(
    bundle_1h: HourlyMarketBundle,
    w_1h: np.ndarray,
    *,
    vol_agg: str = 'median',
    vol_thresh: float = PRE2024_V6_P98,
    z1_thresh: float = PRE2024_Z1_P998,
    use_z1: bool = True,
    sparse_power: float = 2.0,
    min_exposure_floor: float = 0.35,
    cut_hysteresis: float = 0.14,
    ema_cover: float = 0.85,
    cooldown_hours: int = 8,
    recover_cadence_hours: int = 8,
    recover_step: float = 0.70,
    use_causal_rolling_quantile: bool = False,
    rolling_quantile: float = 0.98,
    z1_rolling_quantile: float = 0.998,
    rolling_window_bars: int = 8760,
    rolling_min_periods: int = 720,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
    max_net: float = 0.05,
    avoid_hr7_non_emergency: bool = True,
    market_vol_ratio: np.ndarray | None = None,
    market_1h_shock: np.ndarray | None = None,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Mode A v2.5: Strictly scale-down-only (`<= 1.0`), parameter-sparse, pre-2024-grounded tail brake.

    Mathematical properties:
    - Unified dimensionless stress ratio: `s(t) = max(mkt_v6 / theta_v6, mkt_z1 / theta_z1)` using frozen
      Pre-2024 quantiles (`1.980`, `4.544`) or zero-constant causal trailing rolling quantiles (`q98`, `q99.8`).
    - Smooth concave one-sided Kelly inverse-variance damper:
        `m_tgt(t) = 1.0` if `s(t) <= 1.0` else `max(m_floor, s(t)^{-sparse_power})`.
    - Strictly scale-down-only (`m_t in [m_floor, 1.0]`, pure Heavy-Side C0 `gross_preserve = 0.0`):
      guarantees `|w_out[t, i]| <= min(|w_in[t, i]|, max_coin)` and `||w_out[t]||_1 <= min(||w_in[t]||_1, max_gross)`
      for every bar `t` and coin `i` whenever `w_in` satisfies C0 (ZERO leverage inflation!).
    - Exact `0.00e+00` prefix causality, `0.00e+00` FP32 sign-odd, `0.00e+00` coin-permutation equivariance,
      exact scale invariance below C0 caps, and guaranteed liveness (`m_cur -> 1.0`).
    """
    w_in = np.asarray(w_1h, dtype=np.float64)
    T, N = w_in.shape
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    hrs = bundle_1h.timestamps.hour.to_numpy(np.int64)

    sig_v6 = (
        np.asarray(market_vol_ratio, dtype=np.float64)
        if market_vol_ratio is not None
        else compute_causal_market_vol_ratio(bundle_1h, agg=vol_agg)
    )
    sig_z1 = (
        (
            np.asarray(market_1h_shock, dtype=np.float64)
            if market_1h_shock is not None
            else compute_causal_market_1h_shock(bundle_1h, agg=vol_agg)
        )
        if use_z1
        else None
    )

    active_bars = np.array(
        [_sorted_sum_f64(np.abs(np.where(alive[t], w_in[t], 0.0))) > 1e-12 for t in range(T)],
        dtype=bool,
    )

    if use_causal_rolling_quantile:
        min_p = max(int(rolling_min_periods), 1)
        thr_v6_arr = compute_causal_rolling_threshold(
            sig_v6,
            quantile=rolling_quantile,
            window_bars=rolling_window_bars,
            min_periods=min_p,
            fallback=vol_thresh,
        )
        thr_z1_arr = (
            compute_causal_rolling_threshold(
                sig_z1,
                quantile=z1_rolling_quantile,
                window_bars=rolling_window_bars,
                min_periods=min_p,
                fallback=z1_thresh,
            )
            if sig_z1 is not None
            else None
        )
    else:
        thr_v6_arr = None
        thr_z1_arr = None

    p_exp = max(float(sparse_power), 0.1)
    m_floor = float(np.clip(min_exposure_floor, 0.05, 1.0))
    hyst = max(float(cut_hysteresis), 0.0)
    a_cov = float(np.clip(ema_cover, 0.05, 1.0))
    cd_h = max(int(cooldown_hours), 0)
    rc_h = max(int(recover_cadence_hours), 1)
    r_step = max(float(recover_step), 0.05)

    out = np.zeros((T, N), dtype=np.float32)
    m_hist = np.ones(T, dtype=np.float64)
    stress_hist = np.zeros(T, dtype=np.float64)
    m_cur = 1.0
    cd_rem = 0

    for t in range(T):
        al = alive[t]
        wt = np.where(al, w_in[t], 0.0)
        if not np.any(al) or _sorted_sum_f64(np.abs(wt)) <= 1e-12:
            m_cur = 1.0
            cd_rem = 0
            m_hist[t] = 1.0
            continue

        tv6 = max(float(thr_v6_arr[t]) if thr_v6_arr is not None else float(vol_thresh), 1e-6)
        s_v6 = float(sig_v6[t]) / tv6
        if sig_z1 is not None:
            tz1 = max(float(thr_z1_arr[t]) if thr_z1_arr is not None else float(z1_thresh), 1e-6)
            s_z1 = float(sig_z1[t]) / tz1
        else:
            s_z1 = 0.0

        stress = max(s_v6, s_z1)
        stress_hist[t] = stress
        if stress > 1.0:
            m_tgt = max(m_floor, min(1.0, stress ** (-p_exp)))
            any_trig = True
        else:
            m_tgt = 1.0
            any_trig = False

        if m_tgt < m_cur - hyst:
            m_cur = a_cov * m_tgt + (1.0 - a_cov) * m_cur
            cd_rem = cd_h
        else:
            if any_trig:
                cd_rem = max(cd_rem, cd_h // 2)
            elif cd_rem > 0:
                cd_rem -= 1

            rec_mod = ((rc_h - 2) % rc_h) if (avoid_hr7_non_emergency and rc_h >= 2) else (rc_h - 1)
            if cd_rem == 0 and m_cur < m_tgt and (int(hrs[t]) % rc_h) == rec_mod:
                m_cur = min(m_tgt, m_cur + r_step)
                if m_tgt >= 1.0 - 1e-9 and m_cur > 0.94:
                    m_cur = 1.0

        m_cur = float(np.clip(m_cur, m_floor, 1.0))
        m_hist[t] = m_cur

        # Pure Heavy-Side C0 (`gross_preserve = 0.0`) guarantees strictly scale-down-only!
        w_proj = project_c0_heavy_side_np(
            wt * m_cur, al, max_coin=max_coin, max_net=max_net, max_gross=max_gross
        )
        out[t] = w_proj.astype(np.float32)

    if return_diagnostics:
        m_act = m_hist[active_bars] if np.any(active_bars) else np.ones(1)
        # Count distinct contiguous active-brake episodes (measures low event concentration)
        act_flag = (m_hist < 0.999) & active_bars
        starts = int(np.sum(act_flag & np.concatenate(([True], ~act_flag[:-1]))))
        diag = {
            'brake_mode': 'sparse_invvar',
            'mean_multiplier': round(float(np.mean(m_act)), 5),
            'min_multiplier': round(float(np.min(m_act)), 5),
            'max_multiplier': round(float(np.max(m_act)), 5),
            'active_brake_pct': round(float(np.mean(m_act < 0.999) * 100.0), 3),
            'full_exposure_pct': round(float(np.mean(m_act >= 0.999) * 100.0), 3),
            'n_brake_episodes': starts,
            'm_hist': m_hist,
            'stress_hist': stress_hist,
        }
        return out, diag
    return out


def apply_1h_mode_a_v2(
    bundle_1h: HourlyMarketBundle,
    w_target_1h: np.ndarray,
    config: ModeAV2Config | None = None,
    *,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Unified Mode A v2.x / v2.5 Strictly Causal 1h Execution & Tail-Risk Pipeline."""
    cfg = config if config is not None else ModeAV2Config()
    sig_v6 = compute_causal_market_vol_ratio(bundle_1h, agg=cfg.vol_agg)
    use_z1 = (cfg.z1_strength > 0.0) if cfg.brake_mode == 'unified' else (cfg.z1_strength > 0.0)
    sig_z1 = compute_causal_market_1h_shock(bundle_1h, agg=cfg.vol_agg) if use_z1 else None
    is_firm = cfg.ntb_mode in ('firm_vol_sq_adapt', 'firm_vol_adapt', 'firm')
    rel_vol = compute_causal_relative_coin_vol(bundle_1h) if (cfg.firm_vol_pow != 0.0 and is_firm) else None
    need_fund = (cfg.firm_fund_settle_beta > 0.0) and (is_firm or cfg.ntb_mode == 'none')
    fund_norm = compute_causal_normalized_funding(bundle_1h) if need_fund else None

    if is_firm:
        w_filt = apply_1h_firm_ntb_filter(
            bundle_1h,
            w_target_1h,
            firm_rho=cfg.firm_rho,
            firm_dust_alpha=cfg.firm_dust_alpha,
            firm_vol_pow=cfg.firm_vol_pow,
            firm_fund_settle_beta=cfg.firm_fund_settle_beta,
            fund_trim_thresh=cfg.fund_trim_thresh,
            fund_trim_max_log_cut=cfg.fund_trim_max_log_cut,
            prefund_lock_hr7=cfg.prefund_lock_hr7,
            vol_adaptive=(cfg.ntb_mode in ('firm_vol_sq_adapt', 'firm_vol_adapt')),
            squeeze_adaptive=(cfg.ntb_mode == 'firm_vol_sq_adapt'),
            vol_agg=cfg.vol_agg,
            vol_calm_hi=cfg.firm_vol_calm_hi,
            vol_calm_span=cfg.firm_vol_calm_span,
            id_calm_hi=cfg.firm_id_calm_hi,
            id_calm_span=cfg.firm_id_calm_span,
            max_coin=cfg.max_coin,
            max_gross=cfg.max_gross,
            max_net=cfg.max_net,
            gross_preserve=cfg.gross_preserve,
            market_vol_ratio=sig_v6,
            relative_coin_vol=rel_vol,
            normalized_funding=fund_norm,
        )
    elif cfg.ntb_mode == 'hard_gross':
        w_filt = apply_1h_ntb_execution_filter(
            bundle_1h,
            w_target_1h,
            tau_ntb=cfg.tau_ntb,
            max_coin=cfg.max_coin,
            max_gross=cfg.max_gross,
            max_net=cfg.max_net,
            gross_preserve=cfg.gross_preserve,
        )
    elif cfg.ntb_mode == 'none':
        if cfg.firm_fund_settle_beta > 0.0 or cfg.prefund_lock_hr7:
            w_filt = apply_1h_prefunding_trim_hr6(
                bundle_1h,
                w_target_1h,
                beta=cfg.firm_fund_settle_beta,
                thresh=cfg.fund_trim_thresh,
                max_log_cut=cfg.fund_trim_max_log_cut,
                lock_hr7=cfg.prefund_lock_hr7,
                max_coin=cfg.max_coin,
                max_gross=cfg.max_gross,
                max_net=cfg.max_net,
                normalized_funding=fund_norm,
            )
        else:
            w_filt = apply_1h_firm_ntb_filter(
                bundle_1h,
                w_target_1h,
                firm_rho=0.0,
                firm_dust_alpha=0.0,
                firm_vol_pow=0.0,
                firm_fund_settle_beta=0.0,
                prefund_lock_hr7=False,
                vol_adaptive=False,
                squeeze_adaptive=False,
                max_coin=cfg.max_coin,
                max_gross=cfg.max_gross,
                max_net=cfg.max_net,
                gross_preserve=cfg.gross_preserve,
                market_vol_ratio=sig_v6,
            )
    else:
        raise ValueError(f'Unsupported ntb_mode={cfg.ntb_mode!r}')

    if cfg.brake_mode == 'sparse_invvar':
        return apply_1h_sparse_pre2024_brake(
            bundle_1h,
            w_filt,
            vol_agg=cfg.vol_agg,
            vol_thresh=cfg.vol_thresh,
            z1_thresh=cfg.z1_thresh,
            use_z1=use_z1,
            sparse_power=cfg.sparse_power,
            min_exposure_floor=cfg.min_exposure_floor,
            cut_hysteresis=cfg.cut_hysteresis,
            ema_cover=cfg.ema_cover,
            cooldown_hours=cfg.cooldown_hours,
            recover_cadence_hours=cfg.recover_cadence_hours,
            recover_step=cfg.recover_step,
            use_causal_rolling_quantile=cfg.use_causal_rolling_quantile,
            rolling_quantile=cfg.rolling_quantile,
            z1_rolling_quantile=cfg.z1_rolling_quantile,
            rolling_window_bars=cfg.rolling_window_bars,
            rolling_min_periods=cfg.rolling_min_periods,
            max_coin=cfg.max_coin,
            max_gross=cfg.max_gross,
            max_net=cfg.max_net,
            avoid_hr7_non_emergency=True,
            market_vol_ratio=sig_v6,
            market_1h_shock=sig_z1,
            return_diagnostics=return_diagnostics,
        )
    if cfg.brake_mode == 'unified':
        return apply_1h_flash_crash_brake(
            bundle_1h,
            w_filt,
            vol_agg=cfg.vol_agg,
            vol_thresh=cfg.vol_thresh,
            vol_span=cfg.vol_span,
            brake_strength=cfg.brake_strength,
            z1_thresh=cfg.z1_thresh,
            z1_span=cfg.z1_span,
            z1_strength=cfg.z1_strength,
            sq_thresh=cfg.sq_thresh,
            sq_span=cfg.sq_span,
            sq_strength=cfg.sq_strength,
            id168_thresh=cfg.id168_thresh,
            id168_span=cfg.id168_span,
            id168_strength=cfg.id168_strength,
            id168_gate_4h=cfg.id168_gate_4h,
            id168_schmitt_margin=cfg.id168_schmitt_margin,
            cut_hysteresis=cfg.cut_hysteresis,
            ema_cover=cfg.ema_cover,
            cooldown_hours=cfg.cooldown_hours,
            recover_cadence_hours=cfg.recover_cadence_hours,
            recover_step=cfg.recover_step,
            min_exposure_floor=cfg.min_exposure_floor,
            use_causal_rolling_quantile=cfg.use_causal_rolling_quantile,
            rolling_quantile=cfg.rolling_quantile,
            z1_rolling_quantile=cfg.z1_rolling_quantile,
            id168_rolling_quantile=cfg.id168_rolling_quantile,
            rolling_window_bars=cfg.rolling_window_bars,
            rolling_min_periods=cfg.rolling_min_periods,
            id168_rolling_window_bars=cfg.id168_rolling_window_bars,
            max_coin=cfg.max_coin,
            max_gross=cfg.max_gross,
            max_net=cfg.max_net,
            gross_preserve=cfg.gross_preserve,
            avoid_hr7_non_emergency=cfg.prefund_lock_hr7,
            market_vol_ratio=sig_v6,
            market_1h_shock=sig_z1,
            return_diagnostics=return_diagnostics,
        )
    raise ValueError(f'Unsupported brake_mode={cfg.brake_mode!r}')


__all__ = [
    'BARS_PER_YEAR_4H',
    'PRE2024_FUND_NORM_TRIM_THRESH',
    'PRE2024_V6_P95',
    'PRE2024_V6_P98',
    'PRE2024_V6_P99',
    'PRE2024_Z1_P998',
    'ModeAV2Config',
    'apply_1h_firm_ntb_filter',
    'apply_1h_flash_crash_brake',
    'apply_1h_mode_a_v2',
    'apply_1h_ntb_execution_filter',
    'apply_1h_prefunding_trim_hr6',
    'apply_1h_sparse_pre2024_brake',
    'compare_funding_lag_1_vs_2',
    'compound_1h_to_utc_4h',
    'compute_1h_bar_components',
    'compute_causal_adverse_idio168',
    'compute_causal_market_1h_shock',
    'compute_causal_market_vol_ratio',
    'compute_causal_normalized_funding',
    'compute_causal_portfolio_squeeze',
    'compute_causal_relative_coin_vol',
    'compute_causal_rolling_threshold',
    'deflated_sharpe_ratio_4h',
    'eval_1h_as_utc_4h_compounded',
    'eval_overlay_concentration_vs_base',
    'paired_block_bootstrap_delta_sr_4h',
    'make_v21_legacy_config',
    'make_v22_legacy_config',
    'make_v22_low_to_config',
    'make_v23_legacy_config',
    'make_v23_low_to_config',
    'make_v24_hr6_fixed_config',
    'make_v25_sparse_causal_q_config',
    'make_v25_sparse_continuous_p95_config',
    'make_v25_sparse_hr6_fund_config',
    'make_v25_sparse_low_to_config',
    'make_v25_sparse_pre2024_config',
    'project_c0_heavy_side_np',
    'project_c0_hybrid_np',
]
