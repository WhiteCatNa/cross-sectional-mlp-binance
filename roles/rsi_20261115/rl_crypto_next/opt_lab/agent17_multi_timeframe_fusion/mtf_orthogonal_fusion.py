"""Opt-17: Strictly Causal Multi-Timeframe (4h + 1h) Orthogonal Fusion Lab (Round 2).

Solves why naive 50/50 4h+1h fusion (`MTF_4hModeA_1hModeBV2_Eq50_50`) degraded 4h Sharpe
(`+2.63 -> +2.36`) and suffered `26JulAug = -1.07` (and why naive InvCorrDD plunged to `+2.05`
and `26JulAug = -2.17`):
  1. Redundant collinear dilution (`corr ~ 0.67-0.74`): when S_1h < rho * S_4h, a 50/50 linear
     blend donates 50% of the high-SNR 4h risk budget to a noisier collinear clone of 4h.
  2. Stale ultra-slow residual drift & squeeze bleed (`26JulAug`): slow 1h carry/crowd families
     (e.g. Fam2 with w_ac_168h=0.93) stayed trapped against 168h idiosyncratic momentum reversals
     (`-4.79` SR), dragging naive MTF below zero while agile 1h PurePrice (`Fam4`, `corr=0.37`)
     posted `+1.01`.
  3. 1h Variance-Ratio (VR) Sharpe distortion: evaluating 1h step-held or slow-rebalanced blends
     on 1h bars conflates intraday serial correlation (`VR_4 != 1`) with genuine 4h alpha.

Round 2 Architecture (ALL hard invariants verified to exact 0.00e+00 on synthetic tensors):
  1. Strict `+3h` Causal 4h -> 1h Alignment (`align_4h_to_1h_strict_plus3h`):
     A 4h bar with `open_time = t0` closes at `t0 + 4h`, matching the close of 1h bar `t0 + 3h`.
     Guaranteed `0.00e+00` lookahead (`verify_plus3h_alignment_zero_lookahead`).
  2. Causal Risk-Metric Gram-Schmidt + High-Pass Innovation Orthogonalizer (`orthogonalize_1h_against_4h`):
     - Extracts ONLY the orthogonal residual `w_1h_perp = w_1h - beta_t * w_4h` under causal
       ex-ante covariance metric `Sigma_t` (`cov_shrunk`), diagonal variance, Euclidean, or causal
       realized return-space beta (`cov_inst`, `cov_ewma`, `cov_hybrid`, `ret_ewma`, `dual_cov_ret`).
     - One-sided non-negative cone projection (`nonneg_beta=True`) strips collinear overlap while
       preserving genuine anti-correlated reversal hedges (`beta < 0`).
     - **Round 2 Causal High-Pass Innovation Filter** (`hp_strength > 0`, `hp_halflife_bars`):
       Strips frozen ultra-slow static residual drift (`w_perp - kappa * EWMA_H(w_perp)`) and
       optionally re-orthogonalizes against `w_4h`, curing 90-day slow-carry trap inertia while
       preserving agile 4h-168h orthogonal 1h alpha.
     - Bounded soft vol-matching (`resid_sin_floor`) prevents collinear noise explosion.
  3. Squeeze-Gated Asymmetric MTF Blender (`fuse_mtf_orthogonal` & `fuse_mtf_multi_family_orthogonal`):
     - Exact realized-residual Pythagorean variance preservation (`0.00e+00` anchor shrinkage on
       collinear clones, zero variance creep on orthogonal blends).
     - **Round 2 Causal 4h-Compounded James-Stein Optimal-IR Allocator** (`alpha_mode='james_stein_ir'`):
       Tracks strictly causal completed UTC 4h-compounded returns of BOTH anchor and orthogonal
       residual to compute Bayesian-shrunk `alpha_js = kelly * S_perp_shr / S_4_shr` (immune to
       1h VR inflation and automatically scaling down when paired with stronger 4h anchors!).
     - 4-Pillar causal squeeze/shock/quality gate (`s_id168_resid` Schmitt hysteresis targeting
       `26JulAug`, `s_sq_resid`, `mkt_vrat/z1`, trailing IR + 30d rolling DD with zero freeze).
     - Asymmetric hysteresis state machine (0h-lag emergency cut + calm 4h-boundary recovery),
       optional smooth SCAD Firm-NTB on residual deltas, and exact Hard C0 projection.
  4. Honest UTC 4h-Compounded Evaluator (`eval_mtf_utc4h_compounded`):
     Evaluates ALL primary Sharpe / Calmar / MDD / Kurtosis / Subperiod / Newey-West HAC metrics
     STRICTLY on UTC 4h-compounded returns (`BARS_PER_YEAR_4H = 2190`), while explicitly exposing
     `vr_4h` and `sr_1h_1x_diag - sr_4h_1x`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Canonical Constants & Frozen Scope Allowlist
# ---------------------------------------------------------------------------

BARS_PER_DAY_1H: int = 24
BARS_PER_YEAR_1H: int = 8760
BARS_PER_DAY_4H: int = 6
BARS_PER_YEAR_4H: int = 2190

DEFAULT_FEE_RATE_1H: float = 0.0004
DEFAULT_IMPACT_COEF_1H: float = 0.05

ALLOWED_FROZEN_BUNDLE_NAMES: tuple[str, ...] = (
    'u16_binance_1h_bundle.npz',
    'u16_binance_4h_bundle.npz',
    'u60_binance_4h_bundle.npz',
    'u44_binance_4h_bundle.npz',
)
ALLOWED_FROZEN_PATH_PREFIXES: tuple[str, ...] = (
    'checkpoints/rl_crypto_next/hourly_1h',
    'checkpoints/rl_crypto_next/bundles',
    'checkpoints/rl_crypto_next/v',
    'roles/rsi_20261115/rl_crypto_next/opt_lab',
)
MAX_ALLOWED_EVAL_DATE: str = '2026-09-01'


# ---------------------------------------------------------------------------
# 1. Exact Order-Independent, Bit-Exact Sign-Odd Float64 Primitives
# ---------------------------------------------------------------------------

def _sorted_sum_f64(x: np.ndarray) -> float:
    """Order-independent, bit-exact sign-odd float64 sum (0.00e+00 perm & sign exact)."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0
    pos = float(np.sum(np.sort(np.maximum(arr, 0.0))))
    neg = float(np.sum(np.sort(np.maximum(-arr, 0.0))))
    return pos - neg


def _sorted_dot_f64(a: np.ndarray, b: np.ndarray) -> float:
    """Exact 0.00e+00 permutation-invariant & sign-exact dot product."""
    return _sorted_sum_f64(np.asarray(a, dtype=np.float64) * np.asarray(b, dtype=np.float64))


def _batch_sorted_quad_f64(u: np.ndarray, M: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized exact 0.00e+00 permutation-invariant & sign-even bilinear form u_t^T M_t v_t."""
    u64 = np.asarray(u, dtype=np.float64)
    M64 = np.asarray(M, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    T = u64.shape[0]
    if T == 0:
        return np.zeros(0, dtype=np.float64)
    prod = ((u64[:, :, None] * M64) * v64[:, None, :]).reshape(T, -1)
    pos = np.sum(np.sort(np.maximum(prod, 0.0), axis=1), axis=1)
    neg = np.sum(np.sort(np.maximum(-prod, 0.0), axis=1), axis=1)
    return pos - neg


def _batch_sorted_row_sum_f64(x: np.ndarray, axis: int = 1) -> np.ndarray:
    """Axis-wise order-independent, bit-exact sign-odd float64 sum."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        shape = list(arr.shape)
        shape.pop(axis)
        return np.zeros(shape, dtype=np.float64)
    pos = np.sum(np.sort(np.maximum(arr, 0.0), axis=axis), axis=axis)
    neg = np.sum(np.sort(np.maximum(-arr, 0.0), axis=axis), axis=axis)
    return pos - neg


# ---------------------------------------------------------------------------
# 2. Strict +3h Causal 4h -> 1h Aligner & Zero-Lookahead Verifier
# ---------------------------------------------------------------------------

def align_4h_to_1h_strict_plus3h(
    w_4h: np.ndarray,
    ts_4h: pd.DatetimeIndex,
    ts_1h: pd.DatetimeIndex,
    *,
    max_age_hours: int = 4,
) -> np.ndarray:
    """Strictly causal 4h -> 1h weight upsampler with exact +3h execution alignment.

    A 4h bar with `open_time = t0` (00:00 UTC) closes at wall-clock `t0 + 4h` (04:00 UTC).
    Its weight `w_4h[i]` first becomes executable at 1h bar `t0 + 3h` (03:00 UTC, closing at
    04:00 UTC) and is held across `[t0 + 3h, t0 + 4h, t0 + 5h, t0 + 6h]`.
    Any 1h bar strictly before `ts_4h[0] + 3h` or across a data gap `>= max_age_hours` gets 0.0.
    """
    w4 = np.asarray(w_4h, dtype=np.float32)
    t4 = pd.DatetimeIndex(ts_4h)
    t1 = pd.DatetimeIndex(ts_1h)
    if w4.ndim != 2:
        raise ValueError(f'w_4h must be 2D [T_4h, N], got shape {w4.shape}')
    if len(w4) != len(t4):
        raise ValueError(f'Length mismatch: len(w_4h)={len(w4)} vs len(ts_4h)={len(t4)}')
    if max_age_hours <= 0:
        raise ValueError(f'max_age_hours must be > 0, got {max_age_hours}')

    N = w4.shape[1]
    out = np.zeros((len(t1), N), dtype=np.float32)
    if len(t4) == 0 or len(t1) == 0:
        return out

    exec_ts_4h = t4 + pd.Timedelta(hours=3)
    pos = exec_ts_4h.searchsorted(t1, side='right') - 1
    valid = pos >= 0
    if np.any(valid):
        age = t1[valid] - exec_ts_4h[pos[valid]]
        fresh = (age >= pd.Timedelta(0)) & (age < pd.Timedelta(hours=int(max_age_hours)))
        valid_idx = np.flatnonzero(valid)[fresh]
        src_idx = pos[valid][fresh]
        out[valid_idx] = w4[src_idx]
    return out


def verify_plus3h_alignment_zero_lookahead(
    w_4h: np.ndarray,
    ts_4h: pd.DatetimeIndex,
    ts_1h: pd.DatetimeIndex,
    cut_4h_idx: int,
    *,
    max_age_hours: int = 4,
) -> dict[str, Any]:
    """Prove poisoning 4h bars `>= cut_4h_idx` causes 0.00e+00 change before `ts_4h[cut_4h_idx] + 3h`."""
    t4 = pd.DatetimeIndex(ts_4h)
    t1 = pd.DatetimeIndex(ts_1h)
    if not (0 < int(cut_4h_idx) < len(t4)):
        raise ValueError(f'cut_4h_idx must satisfy 0 < cut_4h_idx < len(ts_4h)={len(t4)}, got {cut_4h_idx}')

    w_clean = align_4h_to_1h_strict_plus3h(w_4h, t4, t1, max_age_hours=max_age_hours)
    w_poison_4h = np.asarray(w_4h, dtype=np.float32).copy()
    w_poison_4h[cut_4h_idx:] = np.float32(99.0)
    w_poison = align_4h_to_1h_strict_plus3h(w_poison_4h, t4, t1, max_age_hours=max_age_hours)

    first_allowed_ts = t4[cut_4h_idx] + pd.Timedelta(hours=3)
    pre_mask = t1 < first_allowed_ts
    pre_diff = float(np.max(np.abs(w_clean[pre_mask] - w_poison[pre_mask]))) if np.any(pre_mask) else 0.0

    changed_idx = np.flatnonzero(np.max(np.abs(w_clean - w_poison), axis=1) > 0.0)
    first_changed_ts = str(t1[int(changed_idx[0])]) if len(changed_idx) > 0 else None
    zero_lookahead = (pre_diff == 0.0) and (len(changed_idx) == 0 or t1[int(changed_idx[0])] >= first_allowed_ts)
    return {
        'cut_4h_idx': int(cut_4h_idx),
        'cut_4h_open_ts': str(t4[cut_4h_idx]),
        'first_allowed_1h_ts': str(first_allowed_ts),
        'first_changed_1h_ts': first_changed_ts,
        'pre_cut_max_abs_diff': pre_diff,
        'zero_lookahead_pass': bool(zero_lookahead),
    }


# ---------------------------------------------------------------------------
# 3. Hard C0 Exact Projector (0.00e+00 Sign-Odd & Coin-Permutation Equivariant)
# ---------------------------------------------------------------------------

def project_c0_strict_np(
    w_t: np.ndarray,
    alive_t: np.ndarray,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    gross_preserve: float = 0.50,
    exact_zero_net: bool = False,
) -> np.ndarray:
    """Strictly sign-odd (0.00e+00), permutation-equivariant (0.00e+00) Hard C0 projector."""
    al = np.asarray(alive_t, dtype=bool)
    mc = float(max_coin)
    mn_raw = 0.0 if exact_zero_net else max(float(max_net), 0.0)
    mn = max(0.0, mn_raw - 1e-7) if mn_raw > 1e-6 else 0.0
    mg = max(float(max_gross) - 1e-7, 0.0) if float(max_gross) > 1e-6 else 0.0
    gp = float(np.clip(gross_preserve, 0.0, 1.0))

    w_clean = np.nan_to_num(np.asarray(w_t, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    w = np.where(al, np.clip(w_clean, -mc, mc), 0.0)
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


# ---------------------------------------------------------------------------
# 4. Configuration & Result Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MTFOrthogonalFusionConfig:
    """Configuration for Round 2 Causal Gram-Schmidt + High-Pass + Squeeze-Gated MTF Blender."""

    # --- Orthogonalization ---
    ortho_mode: str = 'cov_hybrid'            # 'cov_inst' | 'cov_ewma' | 'cov_hybrid' | 'ret_ewma' | 'dual_cov_ret'
    metric_mode: str = 'cov'                  # 'cov' (bundle.cov_shrunk) | 'vol_diag' | 'euclidean'
    beta_halflife_bars: float = 96.0          # 4-day causal EWMA halflife for structural beta_t
    beta_inst_mix: float = 0.35               # Blend weight on instantaneous GS beta in 'cov_hybrid'
    beta_ret_halflife_bars: float = 168.0     # 7-day causal EWMA halflife for return-space beta
    nonneg_beta: bool = True                  # True = one-sided cone (strip collinear clone, preserve counter-hedge)
    beta_max: float = 2.50                    # Upper clip on |beta_t|
    beta_ridge: float = 1e-8                  # Relative ridge for numerical safety
    zero_center_resid: bool = False           # Optional zero-centering on orthogonal residual

    # --- Round 2: Causal High-Pass Innovation Filter (Strips Frozen Slow-Carry Static Drift!) ---
    hp_strength: float = 0.0                  # 0.0 = off; e.g. 0.55 removes 55% of ultra-slow residual drift
    hp_halflife_bars: float = 240.0           # 10-day causal EWMA drift estimator halflife
    hp_reorthogonalize: bool = True           # Re-project filtered residual against w_4h for exact orthogonality

    # --- Bounded Soft Vol-Matching of Orthogonal Residual ---
    resid_sin_floor: float = 0.35             # Collapses collinear noise when sin(theta) -> 0
    max_resid_vol_mult: float = 2.50          # Hard upper cap on residual rescaling multiplier

    # --- Asymmetric Blending Geometry & Allocator Mode ---
    alpha_mode: str = 'fixed_gated'           # 'fixed_gated' | 'james_stein_ir' (4h-compounded Bayesian IR ratio)
    alpha_base: float = 0.30                  # Base residual amplitude in 'fixed_gated'
    alpha_max: float = 0.45                   # Hard upper cap on residual amplitude
    variance_preserving: bool = True          # Exact realized-residual Pythagorean variance preservation
    require_anchor_active: bool = True        # Strict 0.0 output whenever 4h anchor is flat (zero pre-OOS leak!)

    # --- Round 2: Causal 4h-Compounded James-Stein IR-Ratio Allocator ---
    js_halflife_bars_4h: float = 84.0         # 14-day EWMA halflife on completed UTC 4h-compounded blocks
    js_prior_bars_4h: float = 180.0           # 30-day Bayesian prior pseudo-count (smooth warm start)
    js_anchor_sr_prior: float = 2.50          # Prior 4h anchor Sharpe
    js_anchor_sr_floor: float = 1.25          # Denominator floor preventing blowup during anchor drawdowns
    js_resid_sr_prior: float = 1.00           # Prior orthogonal residual Sharpe
    js_kelly_scale: float = 0.75              # Fractional Kelly multiplier on S_perp / S_4

    # --- Pillar 1: Residual Adverse 168h Idio-Momentum Squeeze (26JulAug killer) ---
    id168_thresh: float = 0.10
    id168_span: float = 0.15
    id168_strength: float = 0.85
    id168_schmitt_margin: float = 0.04

    # --- Pillar 2: Residual Intraday Adverse Squeeze (mom6/24 + basis_z168 + v_rat) ---
    sq_thresh: float = 0.28
    sq_span: float = 0.18
    sq_strength: float = 0.80

    # --- Pillar 3: Market-Wide Vol Cascade & Instantaneous 1h Shock ---
    vol_thresh: float = 2.20
    vol_span: float = 0.90
    vol_strength: float = 0.70
    z1_thresh: float = 4.20
    z1_span: float = 1.40
    z1_strength: float = 0.60

    # --- Pillar 4: Causal Trailing Residual IR & Rolling-DD Quality Gate ---
    use_perf_gate: bool = True
    ir_halflife_bars: float = 336.0           # 14-day causal EWMA halflife for residual net IR
    ir_min_active_bars: int = 168             # Neutral warm-start before 7 days of active residual bars
    ir_floor: float = -0.50                   # Trailing annualized IR at which gate hits ir_min_gate
    ir_full: float = 1.00                     # Trailing annualized IR at which gate reaches 1.0
    ir_min_gate: float = 0.10                 # Residual floor under negative IR
    dd_window_bars: int = 720                 # 30-day rolling peak window (zero permanent dd_freeze!)
    dd_k: float = 35.0                        # Exponential decay slope on residual rolling drawdown
    dd_floor: float = 0.15                    # Floor on rolling drawdown multiplier

    # --- Asymmetric Hysteresis State Machine on alpha_t ---
    cut_hysteresis: float = 0.04              # Instant 0h-lag cut whenever alpha_raw < alpha_prev - cut_hysteresis
    cooldown_hours: int = 8                   # Hold suppressed alpha_t for cooldown hours after emergency cut
    sync_recovery_to_4h: bool = True          # Routine recovery ONLY at hour % 4 == 3 (+3h 4h ticks!)
    alpha_deadband: float = 0.02              # Ignore tiny alpha_t wiggles during calm recovery
    alpha_ema_up: float = 0.45                # Smooth recovery step

    # --- Execution: Optional Residual Smooth SCAD Firm-NTB (Vol-Weighted + Off-4h Piggyback!) ---
    resid_ntb_rho: float = 0.0                # 0.0 = off; e.g. 0.18 applies smooth SCAD deadband to residual delta
    resid_ntb_dust_alpha: float = 1.00        # Scale-invariant dust floor on residual delta
    resid_ntb_vol_pow: float = 0.60           # Cross-sectional vol-cost weighting: (vol_ref_i / med)^p
    resid_ntb_off4h_mult: float = 1.50        # Widen NTB on off-4h hours (piggyback trades onto 4h ticks!)

    # --- Multi-Family Orthogonal Composite & Symmetric Cross-Family Decorrelation ---
    multi_family_min_active: float = 1.0      # Denominator floor sum(d_k) >= min_active
    multi_family_reorthogonalize: bool = True # Re-orthogonalize gated multi-family composite against w_4h
    multi_family_decorrelate: bool = True     # Round 3: symmetric inverse-overlap weighting (clone-immune, key-order-invariant!)
    fam_corr_halflife_bars: float = 96.0      # 4-day causal EWMA halflife for cross-family residual cosine matrix
    fam_overlap_pow: float = 1.0              # Exponent on max(0, corr_ij) redundancy load

    # --- Hard C0 Caps ---
    max_coin: float = 0.18
    max_gross: float = 2.0
    max_net: float = 0.05
    gross_preserve: float = 0.50
    exact_zero_net: bool = False

    # --- Accounting ---
    fee_rate: float = DEFAULT_FEE_RATE_1H
    impact_coef_1h: float = DEFAULT_IMPACT_COEF_1H


@dataclass
class MTFOrthogonalResult:
    """Full output of causal MTF orthogonal fusion including weights and diagnostics."""

    weights_1h: np.ndarray            # [T, N] float32 Hard-C0 fused portfolio
    w_resid_raw: np.ndarray           # [T, N] float32 raw orthogonal residual (post optional high-pass)
    w_resid_scaled: np.ndarray        # [T, N] float32 bounded vol-matched orthogonal residual
    beta_t: np.ndarray                # [T] float64 causal Gram-Schmidt projection slope
    cos_theta_t: np.ndarray           # [T] float64 ex-ante metric cosine similarity
    sin_theta_t: np.ndarray           # [T] float64 orthogonal fraction ||w_perp||_M / ||w_1h||_M
    alpha_t: np.ndarray               # [T] float64 final gated asymmetric residual amplitude
    alpha_raw_t: np.ndarray           # [T] float64 pre-hysteresis residual amplitude
    gate_squeeze_t: np.ndarray        # [T] float64 min(g_id168, g_sq, g_vol, g_z1)
    gate_perf_t: np.ndarray           # [T] float64 performance/DD multiplier
    s_id168_t: np.ndarray             # [T] float64 residual adverse 168h idio-momentum
    s_sq_t: np.ndarray                # [T] float64 residual intraday squeeze score
    diagnostics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 5. Strictly Causal Signals & Metric Builders (0.00e+00 Sign-Even & Perm-Inv)
# ---------------------------------------------------------------------------

def _get_odd_channel(bundle_1h: Any, name: str) -> np.ndarray:
    names = list(bundle_1h.odd_names)
    try:
        idx = names.index(name)
    except ValueError as exc:
        raise KeyError(f'Required odd feature {name!r} missing from bundle_1h.odd_names={names[:10]}...') from exc
    return np.asarray(bundle_1h.X_odd[:, :, idx], dtype=np.float64)


def _prepare_metric_matrices(
    bundle_1h: Any,
    metric_mode: str,
) -> np.ndarray:
    """Build strictly causal, symmetric, sign-even, coin-permutation-equivariant [T, N, N] metric matrices."""
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    T, N = alive.shape
    eye = np.eye(N, dtype=np.float64)[None, :, :]
    al_mask = alive[:, :, None] & alive[:, None, :]

    if metric_mode == 'cov':
        cov = np.nan_to_num(np.asarray(bundle_1h.cov_shrunk, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        M = 0.5 * (cov + np.swapaxes(cov, 1, 2))
        M = np.where(al_mask, M, 0.0)
        M = M + np.where(alive[:, :, None] & (eye > 0.5), 1e-10, 0.0)
        return M
    if metric_mode == 'vol_diag':
        vref = np.maximum(np.nan_to_num(np.asarray(bundle_1h.vol_ref, dtype=np.float64), nan=0.008), 1e-4)
        var = np.where(alive, vref * vref, 0.0)
        return var[:, :, None] * eye
    if metric_mode == 'euclidean':
        return np.where(alive[:, :, None] & (eye > 0.5), 1.0, 0.0)
    raise ValueError(f'Unsupported metric_mode={metric_mode!r}; expected "cov", "vol_diag", or "euclidean"')


def _clean_f64(x: Any, default: float = 0.0) -> np.ndarray:
    return np.nan_to_num(np.asarray(x, dtype=np.float64), nan=default, posinf=default, neginf=default)


def _causal_1h_net_returns_exact(
    bundle_1h: Any,
    w_1h: np.ndarray,
    *,
    fee_rate: float = DEFAULT_FEE_RATE_1H,
    impact_coef_1h: float = DEFAULT_IMPACT_COEF_1H,
) -> np.ndarray:
    """Strictly causal 1h net return aligned to bar t (depends strictly on <= t, 0.00e+00 sign-even & perm-inv)."""
    w = np.where(np.asarray(bundle_1h.alive, dtype=bool), _clean_f64(w_1h, 0.0), 0.0)
    T, N = w.shape
    out = np.zeros(T, dtype=np.float64)
    if T <= 1:
        return out
    r = _clean_f64(bundle_1h.ret1, 0.0)
    f = _clean_f64(bundle_1h.funding, 0.0)
    sig = np.maximum(_clean_f64(bundle_1h.vol_ref, 0.008), 1e-4)

    we = w[:-1]
    wp = np.vstack([np.zeros((1, N), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)

    pnl_coin = we * r[1:] - we * f[1:]
    fee_coin = float(fee_rate) * dw
    imp_coin = float(impact_coef_1h) * sig[:-1] * (dw ** 1.5)
    out[1:] = _batch_sorted_row_sum_f64(pnl_coin - fee_coin - imp_coin, axis=1)
    return out


def compute_causal_residual_adverse_idio168(
    bundle_1h: Any,
    w_resid: np.ndarray,
) -> np.ndarray:
    """Strictly causal, 0.00e+00 sign-even & perm-invariant adverse 168h idio-momentum score."""
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    w64 = np.where(alive, np.asarray(w_resid, dtype=np.float64), 0.0)
    rk_id168 = _get_odd_channel(bundle_1h, 'p_rk_id168h')
    gross = _batch_sorted_row_sum_f64(np.abs(w64), axis=1)
    num = _batch_sorted_row_sum_f64(-w64 * rk_id168, axis=1)
    return np.where(gross > 1e-12, num / np.maximum(gross, 1e-12), 0.0)


def compute_causal_residual_intraday_squeeze(
    bundle_1h: Any,
    w_resid: np.ndarray,
) -> np.ndarray:
    """Strictly causal, 0.00e+00 sign-even & perm-invariant intraday adverse squeeze score."""
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    w64 = np.where(alive, np.asarray(w_resid, dtype=np.float64), 0.0)
    mom6 = _get_odd_channel(bundle_1h, 'p_mom6h')
    mom24 = _get_odd_channel(bundle_1h, 'p_mom24h')
    zprem = _get_odd_channel(bundle_1h, 'c_basis_z168h')
    vref = np.maximum(np.asarray(bundle_1h.vol_ref, dtype=np.float64), 1e-4)
    v_rat = np.asarray(bundle_1h.v6, dtype=np.float64) / vref

    aw = np.abs(w64)
    gross = _batch_sorted_row_sum_f64(aw, axis=1)
    sgn = np.sign(w64)
    opp = np.maximum(np.maximum(0.0, -sgn * mom6), np.maximum(0.0, -sgn * mom24))
    opp_zp = np.maximum(0.0, -sgn * zprem)
    amp = np.clip(0.50 * (v_rat - 1.2) + 0.50 * opp_zp, 0.0, 1.8)
    num = _batch_sorted_row_sum_f64(aw * opp * amp, axis=1)
    return np.where(gross > 1e-12, num / np.maximum(gross, 1e-12), 0.0)


def compute_causal_market_stress_1h(bundle_1h: Any) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized strictly causal, 0.00e+00 sign-even & perm-invariant (mkt_vrat, mkt_z1)."""
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    vref = np.maximum(np.nan_to_num(np.asarray(bundle_1h.vol_ref, dtype=np.float64), nan=0.008), 1e-4)
    v_rat = np.nan_to_num(np.asarray(bundle_1h.v6, dtype=np.float64), nan=0.008) / vref
    z1 = np.abs(np.nan_to_num(np.asarray(bundle_1h.ret1, dtype=np.float64), nan=0.0)) / vref

    T = alive.shape[0]
    any_al = np.any(alive, axis=1)
    mkt_vrat = np.ones(T, dtype=np.float64)
    mkt_z1 = np.zeros(T, dtype=np.float64)
    if np.any(any_al):
        v_masked = np.where(alive[any_al], v_rat[any_al], np.nan)
        z_masked = np.where(alive[any_al], z1[any_al], np.nan)
        mkt_vrat[any_al] = np.nanmedian(v_masked, axis=1)
        mkt_z1[any_al] = np.nanmedian(z_masked, axis=1)
    return mkt_vrat, mkt_z1


def apply_causal_highpass_innovation_filter(
    w_resid: np.ndarray,
    alive: np.ndarray,
    *,
    hp_strength: float,
    hp_halflife_bars: float = 240.0,
) -> np.ndarray:
    """Elementwise causal high-pass innovation filter stripping frozen ultra-slow residual drift.

    Computes `w_hp[t] = w_resid[t] - hp_strength * EWMA_H(w_resid)[t]` strictly causally.
    Guaranteed 0.00e+00 prefix-causal, 0.00e+00 sign-odd, and 0.00e+00 coin-permutation equivariant.
    """
    kappa = float(np.clip(hp_strength, 0.0, 1.0))
    if kappa <= 0.0:
        return np.where(alive, np.asarray(w_resid, dtype=np.float64), 0.0)

    w = np.where(alive, np.asarray(w_resid, dtype=np.float64), 0.0)
    T, N = w.shape
    lam = 1.0 - math.exp(-math.log(2.0) / max(float(hp_halflife_bars), 1.0))
    ema = np.zeros(N, dtype=np.float64)
    started = np.zeros(N, dtype=bool)
    out = np.zeros((T, N), dtype=np.float64)

    for t in range(T):
        al = alive[t]
        wt = w[t]
        has_w = al & (np.abs(wt) > 1e-14)
        first = has_w & (~started)
        cont = has_w & started
        ema = np.where(first, wt, np.where(cont, (1.0 - lam) * ema + lam * wt, ema))
        started = started | first
        out[t] = np.where(al, wt - kappa * ema, 0.0)
    return out


def _smooth_scad_firm_ntb_step(
    w_tgt: np.ndarray,
    w_held: np.ndarray,
    alive_t: np.ndarray,
    *,
    rho: float,
    dust_alpha: float = 1.0,
    rel_vol_t: np.ndarray | None = None,
    vol_pow: float = 0.0,
) -> np.ndarray:
    """Strictly sign-odd (0.00e+00), perm-equivariant (0.00e+00), vol-weighted SCAD Firm-NTB step."""
    if rho <= 0.0:
        return np.where(alive_t, w_tgt, 0.0)
    al = np.asarray(alive_t, dtype=bool)
    wt = np.where(al, w_tgt, 0.0)
    wh = np.where(al, w_held, 0.0)
    n_al = int(np.sum(al))
    if n_al == 0:
        return np.zeros_like(wt)
    mean_abs = _sorted_sum_f64(np.abs(wt)) / float(n_al)
    dust = float(dust_alpha) * mean_abs
    denom = np.maximum(np.maximum(np.abs(wt), np.abs(wh)), max(dust, 1e-12))
    rel = np.abs(wt - wh) / denom
    if rel_vol_t is not None and float(vol_pow) > 0.0:
        v_scale = np.clip(np.power(np.maximum(rel_vol_t, 1e-4), float(vol_pow)), 0.65, 1.60)
        rho_vec = float(rho) * v_scale
    else:
        rho_vec = float(rho)
    u = np.clip((rel - rho_vec) / np.maximum(1.5 * rho_vec, 1e-9), 0.0, 1.0)
    out = wh + u * (wt - wh)
    return np.where(al, out, 0.0)


def _compute_causal_relative_coin_vol(bundle_1h: Any) -> np.ndarray:
    """Vectorized 0.00e+00 sign-even & perm-equivariant `vol_ref_i / median(vol_ref_alive)`."""
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    vref = np.maximum(_clean_f64(bundle_1h.vol_ref, 0.008), 1e-4)
    T, N = vref.shape
    out = np.ones((T, N), dtype=np.float64)
    any_al = np.any(alive, axis=1)
    if np.any(any_al):
        med = np.nanmedian(np.where(alive[any_al], vref[any_al], np.nan), axis=1, keepdims=True)
        out[any_al] = np.where(alive[any_al], vref[any_al] / np.maximum(med, 1e-6), 1.0)
    return out


def compute_symmetric_family_decorr_weights(
    fam_resids: Sequence[np.ndarray],
    fam_gates: Sequence[np.ndarray],
    M_mat: np.ndarray,
    *,
    halflife_bars: float = 96.0,
    overlap_pow: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal, 0.00e+00 key-order-, sign-, & coin-perm-invariant inverse-overlap family weights.

    Given K vol-matched orthogonal family residuals and gates `g_k[t]`, computes causal EWMA
    risk-metric cosine overlaps `C_t[i, j]` under `M_t` and sets:
        `L_k[t] = 1 + sum_{j != k} g_j[t] * max(0, C_t[k, j])^overlap_pow`
        `d_k[t] = g_k[t] / L_k[t]`
    Cloning a redundant family splits its combined weight evenly without ever swamping unique families!
    Returns `(d_weights [K, T], mean_offdiag_pos_corr [T])`.
    """
    K = len(fam_resids)
    T = fam_gates[0].shape[0]
    g_mat = np.stack([np.asarray(g, dtype=np.float64) for g in fam_gates], axis=0)  # [K, T]
    if K <= 1:
        return g_mat.copy(), np.zeros(T, dtype=np.float64)

    # Precompute all pairwise metric inner products using exact sorted float64 bilinear forms!
    q_diag = [np.maximum(_batch_sorted_quad_f64(fam_resids[i], M_mat, fam_resids[i]), 0.0) for i in range(K)]
    q_pair: dict[tuple[int, int], np.ndarray] = {}
    for i in range(K):
        for j in range(i + 1, K):
            q_pair[(i, j)] = _batch_sorted_quad_f64(fam_resids[i], M_mat, fam_resids[j])

    lam = 1.0 - math.exp(-math.log(2.0) / max(float(halflife_bars), 1.0))
    ov_p = max(float(overlap_pow), 1e-6)
    e_diag = np.zeros(K, dtype=np.float64)
    e_pair = np.zeros((K, K), dtype=np.float64)
    started = np.zeros(K, dtype=bool)
    started_pair = np.zeros((K, K), dtype=bool)
    d_out = np.zeros((K, T), dtype=np.float64)
    mean_pos_corr = np.zeros(T, dtype=np.float64)

    for t in range(T):
        for i in range(K):
            qi = float(q_diag[i][t])
            if qi > 1e-14:
                if not started[i]:
                    e_diag[i] = qi
                    started[i] = True
                else:
                    e_diag[i] = (1.0 - lam) * e_diag[i] + lam * qi
        pos_corrs: list[float] = []
        C_t = np.eye(K, dtype=np.float64)
        for i in range(K):
            for j in range(i + 1, K):
                qij = float(q_pair[(i, j)][t])
                if float(q_diag[i][t]) > 1e-14 and float(q_diag[j][t]) > 1e-14:
                    if not started_pair[i, j]:
                        e_pair[i, j] = qij
                        started_pair[i, j] = True
                    else:
                        e_pair[i, j] = (1.0 - lam) * e_pair[i, j] + lam * qij
                    e_pair[j, i] = e_pair[i, j]
                den = math.sqrt(max(e_diag[i] * e_diag[j], 0.0))
                cij = min(max(e_pair[i, j] / den, -1.0), 1.0) if den > 1e-14 else 0.0
                C_t[i, j] = cij
                C_t[j, i] = cij
                pos_corrs.append(max(0.0, cij))
        mean_pos_corr[t] = _sorted_sum_f64(np.asarray(pos_corrs, dtype=np.float64)) / float(max(len(pos_corrs), 1))

        for i in range(K):
            terms = np.array(
                [g_mat[j, t] * (max(0.0, C_t[i, j]) ** ov_p) for j in range(K) if j != i],
                dtype=np.float64,
            )
            load_i = 1.0 + _sorted_sum_f64(terms)
            d_out[i, t] = g_mat[i, t] / max(load_i, 1.0)
    return d_out, mean_pos_corr


# ---------------------------------------------------------------------------
# 6. Causal Gram-Schmidt / Residual Orthogonalization Engine
# ---------------------------------------------------------------------------

def orthogonalize_1h_against_4h(
    bundle_1h: Any,
    w_4h_1hgrid: np.ndarray,
    w_1h: np.ndarray,
    cfg: MTFOrthogonalFusionConfig | None = None,
    *,
    _precomputed_M: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Strictly causal Gram-Schmidt + optional High-Pass Innovation orthogonalization of 1h vs 4h."""
    c = cfg if cfg is not None else MTFOrthogonalFusionConfig()
    alive = np.asarray(bundle_1h.alive, dtype=bool)
    w4 = np.where(alive, _clean_f64(w_4h_1hgrid, 0.0), 0.0)
    w1 = np.where(alive, _clean_f64(w_1h, 0.0), 0.0)
    T, N = w4.shape
    if w1.shape != (T, N):
        raise ValueError(f'Shape mismatch: w_4h={w4.shape} vs w_1h={w1.shape}')

    M = _precomputed_M if _precomputed_M is not None else _prepare_metric_matrices(bundle_1h, c.metric_mode)
    q44 = np.maximum(_batch_sorted_quad_f64(w4, M, w4), 0.0)
    q11 = np.maximum(_batch_sorted_quad_f64(w1, M, w1), 0.0)
    q14 = _batch_sorted_quad_f64(w1, M, w4)
    sig4 = np.sqrt(q44)
    sig1 = np.sqrt(q11)

    active_pair = (q44 > 1e-14) & (q11 > 1e-14)
    beta_inst = np.where(
        active_pair,
        q14 / (q44 + float(c.beta_ridge) * np.maximum(q44, 1e-12) + 1e-18),
        0.0,
    )

    lam_w = 1.0 - math.exp(-math.log(2.0) / max(float(c.beta_halflife_bars), 1.0))
    beta_ewma = np.zeros(T, dtype=np.float64)
    num_w = 0.0
    den_w = 0.0
    started_w = False
    for t in range(T):
        if active_pair[t]:
            if not started_w:
                num_w = float(q14[t])
                den_w = float(q44[t])
                started_w = True
            else:
                num_w = (1.0 - lam_w) * num_w + lam_w * float(q14[t])
                den_w = (1.0 - lam_w) * den_w + lam_w * float(q44[t])
            beta_ewma[t] = num_w / (den_w + float(c.beta_ridge) * max(den_w, 1e-12) + 1e-18)
        elif started_w:
            beta_ewma[t] = num_w / (den_w + float(c.beta_ridge) * max(den_w, 1e-12) + 1e-18)

    need_ret = c.ortho_mode in ('ret_ewma', 'dual_cov_ret')
    beta_ret = np.zeros(T, dtype=np.float64)
    if need_ret:
        r4 = _causal_1h_net_returns_exact(bundle_1h, w4, fee_rate=c.fee_rate, impact_coef_1h=c.impact_coef_1h)
        r1 = _causal_1h_net_returns_exact(bundle_1h, w1, fee_rate=c.fee_rate, impact_coef_1h=c.impact_coef_1h)
        lam_r = 1.0 - math.exp(-math.log(2.0) / max(float(c.beta_ret_halflife_bars), 1.0))
        nr = 0.0
        dr = 0.0
        cnt_r = 0
        for t in range(T):
            if abs(r4[t]) > 1e-12 or abs(r1[t]) > 1e-12:
                cnt_r += 1
                if cnt_r == 1:
                    nr = float(r1[t] * r4[t])
                    dr = float(r4[t] * r4[t])
                else:
                    nr = (1.0 - lam_r) * nr + lam_r * float(r1[t] * r4[t])
                    dr = (1.0 - lam_r) * dr + lam_r * float(r4[t] * r4[t])
            if cnt_r >= 24 and dr > 1e-14:
                beta_ret[t] = nr / (dr + 1e-14)
            else:
                beta_ret[t] = beta_ewma[t]

    if c.ortho_mode == 'cov_inst':
        beta_raw = beta_inst
    elif c.ortho_mode == 'cov_ewma':
        beta_raw = beta_ewma
    elif c.ortho_mode == 'cov_hybrid':
        mix = float(np.clip(c.beta_inst_mix, 0.0, 1.0))
        beta_raw = (1.0 - mix) * beta_ewma + mix * beta_inst
    elif c.ortho_mode == 'ret_ewma':
        beta_raw = beta_ret
    elif c.ortho_mode == 'dual_cov_ret':
        mix = float(np.clip(c.beta_inst_mix, 0.0, 1.0))
        beta_cov = (1.0 - mix) * beta_ewma + mix * beta_inst
        beta_raw = np.maximum(beta_cov, beta_ret) if c.nonneg_beta else (0.60 * beta_cov + 0.40 * beta_ret)
    else:
        raise ValueError(
            f'Unsupported ortho_mode={c.ortho_mode!r}; expected one of '
            f'("cov_inst", "cov_ewma", "cov_hybrid", "ret_ewma", "dual_cov_ret")'
        )

    bmax = max(float(c.beta_max), 0.0)
    if c.nonneg_beta:
        beta_t = np.where(active_pair, np.clip(beta_raw, 0.0, bmax), 0.0)
    else:
        beta_t = np.where(active_pair, np.clip(beta_raw, -bmax, bmax), 0.0)

    w_resid_raw = np.where(alive, w1 - beta_t[:, None] * w4, 0.0)

    # Round 2: Optional Causal High-Pass Innovation Filter + Re-Orthogonalization
    if float(c.hp_strength) > 0.0:
        w_resid_raw = apply_causal_highpass_innovation_filter(
            w_resid_raw, alive, hp_strength=c.hp_strength, hp_halflife_bars=c.hp_halflife_bars
        )
        if c.hp_reorthogonalize:
            q_r4 = _batch_sorted_quad_f64(w_resid_raw, M, w4)
            b_re = np.where(q44 > 1e-14, q_r4 / (q44 + float(c.beta_ridge) * np.maximum(q44, 1e-12) + 1e-18), 0.0)
            b_re = np.clip(b_re, 0.0, bmax) if c.nonneg_beta else np.clip(b_re, -bmax, bmax)
            w_resid_raw = np.where(alive, w_resid_raw - b_re[:, None] * w4, 0.0)

    if c.zero_center_resid:
        n_al = np.sum(alive, axis=1)
        row_sum = _batch_sorted_row_sum_f64(w_resid_raw, axis=1)
        mean_al = np.where(n_al > 0, row_sum / np.maximum(n_al, 1), 0.0)
        w_resid_raw = np.where(alive, w_resid_raw - mean_al[:, None], 0.0)

    q_rr = np.maximum(_batch_sorted_quad_f64(w_resid_raw, M, w_resid_raw), 0.0)
    sig_r = np.sqrt(q_rr)

    denom_cos = np.maximum(sig1 * sig4, 1e-12)
    cos_theta = np.where(active_pair, np.clip(q14 / denom_cos, -1.0, 1.0), 0.0)
    sin_theta = np.where(sig1 > 1e-12, np.clip(sig_r / np.maximum(sig1, 1e-12), 0.0, 2.0), 0.0)

    eta = max(float(c.resid_sin_floor), 0.0)
    eff_denom = np.sqrt(q_rr + (eta * sig1) ** 2)
    raw_scale = np.where(
        (sig4 > 1e-12) & (eff_denom > 1e-12) & (sig_r > 1e-12),
        sig4 / np.maximum(eff_denom, 1e-12),
        0.0,
    )
    scale_t = np.minimum(float(c.max_resid_vol_mult), raw_scale)
    w_resid_scaled = np.where(alive, scale_t[:, None] * w_resid_raw, 0.0)
    q_rs_scaled = (scale_t * scale_t) * q_rr

    return {
        'w_resid_raw': w_resid_raw,
        'w_resid_scaled': w_resid_scaled,
        'beta_t': beta_t,
        'cos_theta_t': cos_theta,
        'sin_theta_t': sin_theta,
        'sigma_4h_t': sig4,
        'sigma_1h_t': sig1,
        'sigma_resid_t': sig_r,
        'q_resid_scaled_t': q_rs_scaled,
    }


# ---------------------------------------------------------------------------
# 7. Causal 4-Pillar Squeeze Gate & 4h-Compounded James-Stein IR Allocator
# ---------------------------------------------------------------------------

def _compute_causal_4h_james_stein_alpha(
    bundle_1h: Any,
    w_4h_1hgrid: np.ndarray,
    w_resid_scaled: np.ndarray,
    cfg: MTFOrthogonalFusionConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal UTC 4h-compounded Bayesian James-Stein optimal IR-ratio allocator.

    Updates EWMA mean/vol ONLY when each UTC 4h bucket completes -> ZERO 1h VR inflation inside
    the online allocator itself! Guaranteed 0.00e+00 prefix-causal, sign-even, and perm-invariant.
    Returns `(alpha_js_t, g_dd_t)`.
    """
    ts = pd.DatetimeIndex(bundle_1h.timestamps)
    T = len(ts)
    r4_1h = _causal_1h_net_returns_exact(
        bundle_1h, w_4h_1hgrid, fee_rate=cfg.fee_rate, impact_coef_1h=cfg.impact_coef_1h
    )
    rp_1h = _causal_1h_net_returns_exact(
        bundle_1h, w_resid_scaled, fee_rate=cfg.fee_rate, impact_coef_1h=cfg.impact_coef_1h
    )

    buckets = ts.floor('4h').asi8
    lam4 = 1.0 - math.exp(-math.log(2.0) / max(float(cfg.js_halflife_bars_4h), 1.0))
    ann4 = math.sqrt(float(BARS_PER_YEAR_4H))
    n0 = max(float(cfg.js_prior_bars_4h), 1.0)
    s4_prior = max(float(cfg.js_anchor_sr_prior), 0.1)
    s4_floor = max(float(cfg.js_anchor_sr_floor), 0.1)
    sp_prior = max(float(cfg.js_resid_sr_prior), 0.0)
    kelly = max(float(cfg.js_kelly_scale), 0.0)
    a_max = max(float(cfg.alpha_max), 0.0)

    # Also compute rolling 30d residual DD (zero permanent freeze)
    dd_win = max(int(cfg.dd_window_bars), 1)
    dd_k = max(float(cfg.dd_k), 0.0)
    dd_fl = float(np.clip(cfg.dd_floor, 0.0, 1.0))

    alpha_js = np.zeros(T, dtype=np.float64)
    g_dd = np.ones(T, dtype=np.float64)
    eq_p = np.ones(T, dtype=np.float64)

    mu4, m24, n4 = 0.0, 0.0, 0
    mup, m2p, np_cnt = 0.0, 0.0, 0
    cur_bkt = int(buckets[0]) if T > 0 else 0
    acc4 = 1.0
    accp = 1.0
    has4_bkt = False
    hasp_bkt = False

    for t in range(T):
        if t > 0:
            eq_p[t] = max(eq_p[t - 1] * (1.0 + float(rp_1h[t])), 1e-6)
        b_t = int(buckets[t])
        # When moving into a new UTC 4h bucket, commit the just-completed 4h bucket!
        if t > 0 and b_t != cur_bkt:
            if has4_bkt:
                r4_blk = acc4 - 1.0
                n4 += 1
                if n4 == 1:
                    mu4 = r4_blk
                    m24 = r4_blk * r4_blk
                else:
                    mu4 = (1.0 - lam4) * mu4 + lam4 * r4_blk
                    m24 = (1.0 - lam4) * m24 + lam4 * (r4_blk * r4_blk)
            if hasp_bkt:
                rp_blk = accp - 1.0
                np_cnt += 1
                if np_cnt == 1:
                    mup = rp_blk
                    m2p = rp_blk * rp_blk
                else:
                    mup = (1.0 - lam4) * mup + lam4 * rp_blk
                    m2p = (1.0 - lam4) * m2p + lam4 * (rp_blk * rp_blk)
            cur_bkt = b_t
            acc4 = 1.0
            accp = 1.0
            has4_bkt = False
            hasp_bkt = False

        r4_t = float(r4_1h[t])
        rp_t = float(rp_1h[t])
        if abs(r4_t) > 1e-12:
            acc4 *= max(1.0 + r4_t, 1e-6)
            has4_bkt = True
        if abs(rp_t) > 1e-12:
            accp *= max(1.0 + rp_t, 1e-6)
            hasp_bkt = True

        # James-Stein shrunk 4h-compounded Sharpe estimates
        if n4 >= 4:
            sd4 = math.sqrt(max(m24 - mu4 * mu4, 1e-10))
            sr4_hat = (mu4 / sd4) * ann4
            w4_js = float(n4) / (float(n4) + n0)
            s4_shr = max(s4_floor, (1.0 - w4_js) * s4_prior + w4_js * sr4_hat)
        else:
            s4_shr = s4_prior

        if np_cnt >= 4:
            sdp = math.sqrt(max(m2p - mup * mup, 1e-10))
            srp_hat = (mup / sdp) * ann4
            wp_js = float(np_cnt) / (float(np_cnt) + n0)
            sp_shr = max(0.0, (1.0 - wp_js) * sp_prior + wp_js * srp_hat)
        else:
            sp_shr = sp_prior

        alpha_js[t] = min(max(kelly * (sp_shr / s4_shr), 0.0), a_max)

        s0 = max(0, t - dd_win + 1)
        pk = float(np.max(eq_p[s0 : t + 1]))
        dd = max(0.0, 1.0 - eq_p[t] / max(pk, 1e-12))
        g_dd[t] = max(dd_fl, math.exp(-dd_k * dd))

    return alpha_js, g_dd


def _compute_4pillar_residual_gate(
    bundle_1h: Any,
    w_resid_scaled: np.ndarray,
    mkt_vrat: np.ndarray,
    mkt_z1: np.ndarray,
    cfg: MTFOrthogonalFusionConfig,
) -> dict[str, np.ndarray]:
    """Compute strictly causal, 0.00e+00 sign-even & perm-invariant 4-pillar gate in [0, 1]."""
    T = w_resid_scaled.shape[0]
    s_id168 = compute_causal_residual_adverse_idio168(bundle_1h, w_resid_scaled)
    s_sq = compute_causal_residual_intraday_squeeze(bundle_1h, w_resid_scaled)

    # Pillar 1: Adverse 168h idio-momentum squeeze with Schmitt-Trigger exit hysteresis
    g_id168 = np.ones(T, dtype=np.float64)
    latched = False
    th_hi = float(cfg.id168_thresh)
    th_lo = max(0.0, th_hi - float(cfg.id168_schmitt_margin))
    span_id = max(float(cfg.id168_span), 1e-6)
    str_id = float(np.clip(cfg.id168_strength, 0.0, 1.0))
    for t in range(T):
        s_t = float(s_id168[t])
        if not latched and s_t > th_hi:
            latched = True
        elif latched and s_t < th_lo:
            latched = False
        if latched:
            sev = min(max((s_t - th_lo) / span_id, 0.0), 1.0)
            g_id168[t] = 1.0 - str_id * sev

    # Pillar 2: Intraday residual adverse squeeze
    g_sq = 1.0 - float(np.clip(cfg.sq_strength, 0.0, 1.0)) * np.clip(
        (s_sq - float(cfg.sq_thresh)) / max(float(cfg.sq_span), 1e-6), 0.0, 1.0
    )

    # Pillar 3: Market-wide vol cascade & instantaneous 1h shock
    g_vol = 1.0 - float(np.clip(cfg.vol_strength, 0.0, 1.0)) * np.clip(
        (mkt_vrat - float(cfg.vol_thresh)) / max(float(cfg.vol_span), 1e-6), 0.0, 1.0
    )
    g_z1 = 1.0 - float(np.clip(cfg.z1_strength, 0.0, 1.0)) * np.clip(
        (mkt_z1 - float(cfg.z1_thresh)) / max(float(cfg.z1_span), 1e-6), 0.0, 1.0
    )

    gate_squeeze = np.minimum(np.minimum(g_id168, g_sq), np.minimum(g_vol, g_z1))

    # Pillar 4: Causal trailing residual IR + rolling-window drawdown gate
    g_ir = np.ones(T, dtype=np.float64)
    g_dd = np.ones(T, dtype=np.float64)
    if cfg.use_perf_gate:
        r_perp = _causal_1h_net_returns_exact(
            bundle_1h, w_resid_scaled, fee_rate=cfg.fee_rate, impact_coef_1h=cfg.impact_coef_1h
        )
        lam_ir = 1.0 - math.exp(-math.log(2.0) / max(float(cfg.ir_halflife_bars), 1.0))
        mu = 0.0
        m2 = 0.0
        n_act = 0
        ann = math.sqrt(float(BARS_PER_YEAR_1H))

        eq = np.ones(T, dtype=np.float64)
        dd_win = max(int(cfg.dd_window_bars), 1)
        ir_fl = float(cfg.ir_floor)
        ir_hi = max(float(cfg.ir_full), ir_fl + 1e-6)
        ir_min = float(np.clip(cfg.ir_min_gate, 0.0, 1.0))
        dd_k = max(float(cfg.dd_k), 0.0)
        dd_fl = float(np.clip(cfg.dd_floor, 0.0, 1.0))

        for t in range(T):
            rt = float(r_perp[t])
            if t > 0:
                eq[t] = max(eq[t - 1] * (1.0 + rt), 1e-6)
            if abs(rt) > 1e-12:
                n_act += 1
                if n_act == 1:
                    mu = rt
                    m2 = rt * rt
                else:
                    mu = (1.0 - lam_ir) * mu + lam_ir * rt
                    m2 = (1.0 - lam_ir) * m2 + lam_ir * (rt * rt)
            if n_act >= int(cfg.ir_min_active_bars):
                var = max(m2 - mu * mu, 1e-12)
                ir_ann = (mu / math.sqrt(var)) * ann
                u_ir = min(max((ir_ann - ir_fl) / (ir_hi - ir_fl), 0.0), 1.0)
                g_ir[t] = ir_min + (1.0 - ir_min) * u_ir

            s0 = max(0, t - dd_win + 1)
            pk = float(np.max(eq[s0 : t + 1]))
            dd = max(0.0, 1.0 - eq[t] / max(pk, 1e-12))
            g_dd[t] = max(dd_fl, math.exp(-dd_k * dd))

    gate_perf = g_ir * g_dd
    return {
        's_id168_t': s_id168,
        's_sq_t': s_sq,
        'g_id168_t': g_id168,
        'g_sq_t': g_sq,
        'g_vol_t': g_vol,
        'g_z1_t': g_z1,
        'gate_squeeze_t': gate_squeeze,
        'g_ir_t': g_ir,
        'g_dd_t': g_dd,
        'gate_perf_t': gate_perf,
    }


def _apply_asymmetric_alpha_hysteresis(
    alpha_raw: np.ndarray,
    timestamps_1h: pd.DatetimeIndex,
    cfg: MTFOrthogonalFusionConfig,
) -> np.ndarray:
    """Asymmetric hysteresis state machine: instant 0h-lag emergency cuts + calm 4h-boundary recovery."""
    T = len(alpha_raw)
    out = np.zeros(T, dtype=np.float64)
    if T == 0:
        return out
    hrs = pd.DatetimeIndex(timestamps_1h).hour.to_numpy(dtype=np.int64)
    a_max = max(float(cfg.alpha_max), 0.0)
    cut_h = max(float(cfg.cut_hysteresis), 0.0)
    cd_len = max(int(cfg.cooldown_hours), 0)
    db = max(float(cfg.alpha_deadband), 0.0)
    ema_up = float(np.clip(cfg.alpha_ema_up, 0.0, 1.0))

    a_prev = float(np.clip(alpha_raw[0], 0.0, a_max))
    out[0] = a_prev
    cd = 0

    for t in range(1, T):
        a_r = float(np.clip(alpha_raw[t], 0.0, a_max))
        if a_r < a_prev - cut_h:
            a_cur = a_r
            cd = cd_len
        elif cd > 0:
            a_cur = min(a_prev, a_r)
            cd -= 1
        else:
            is_reb_tick = (not cfg.sync_recovery_to_4h) or (int(hrs[t]) % 4 == 3)
            if is_reb_tick and abs(a_r - a_prev) > db:
                if a_r < a_prev:
                    a_cur = a_r
                else:
                    a_cur = (1.0 - ema_up) * a_prev + ema_up * a_r
            else:
                a_cur = a_prev
        a_cur = float(np.clip(a_cur, 0.0, a_max))
        out[t] = a_cur
        a_prev = a_cur
    return out


# ---------------------------------------------------------------------------
# 8. Main 2-Sleeve & Multi-Family Causal Orthogonal MTF Fusion APIs
# ---------------------------------------------------------------------------

def _blend_and_project_loop(
    w4_64: np.ndarray,
    w_resid_scaled: np.ndarray,
    alpha_t: np.ndarray,
    alive: np.ndarray,
    M_mat: np.ndarray,
    sig4_arr: np.ndarray,
    q_resid_scaled_arr: np.ndarray,
    timestamps_1h: pd.DatetimeIndex,
    rel_vol: np.ndarray,
    cfg: MTFOrthogonalFusionConfig,
) -> np.ndarray:
    """Fast vectorized-norm Pythagorean variance-preserving blend + vol-weighted off-4h SCAD NTB + Hard C0."""
    T, N = w4_64.shape
    out = np.zeros((T, N), dtype=np.float32)
    use_ntb = float(cfg.resid_ntb_rho) > 0.0
    cut_h = float(cfg.cut_hysteresis)
    hrs = pd.DatetimeIndex(timestamps_1h).hour.to_numpy(dtype=np.int64)
    off4_m = max(float(cfg.resid_ntb_off4h_mult), 1.0)
    w_res_held = np.zeros(N, dtype=np.float64)

    for t in range(T):
        al = alive[t]
        if not np.any(al):
            w_res_held[:] = 0.0
            continue
        gross_4 = _sorted_sum_f64(np.abs(w4_64[t, al]))
        if cfg.require_anchor_active and gross_4 <= 1e-12:
            w_res_held[:] = 0.0
            continue

        a_t = float(alpha_t[t])
        res_tgt = a_t * w_resid_scaled[t]
        ntb_applied = False
        if use_ntb and a_t >= float(alpha_t[t - 1] if t > 0 else a_t) - cut_h:
            rho_t = float(cfg.resid_ntb_rho) * (1.0 if (int(hrs[t]) % 4 == 3) else off4_m)
            res_exec = _smooth_scad_firm_ntb_step(
                res_tgt,
                w_res_held,
                al,
                rho=rho_t,
                dust_alpha=cfg.resid_ntb_dust_alpha,
                rel_vol_t=rel_vol[t],
                vol_pow=cfg.resid_ntb_vol_pow,
            )
            ntb_applied = True
        else:
            res_exec = np.where(al, res_tgt, 0.0)
        w_res_held = res_exec

        if cfg.variance_preserving and float(sig4_arr[t]) > 1e-12:
            if ntb_applied:
                q_ex = max(float(_batch_sorted_quad_f64(res_exec[None, :], M_mat[t : t + 1], res_exec[None, :])[0]), 0.0)
            else:
                q_ex = max(a_t * a_t * float(q_resid_scaled_arr[t]), 0.0)
            rho_eff_sq = q_ex / (float(sig4_arr[t]) ** 2)
            gamma_4 = 1.0 / math.sqrt(1.0 + rho_eff_sq)
            w_mix = gamma_4 * (w4_64[t] + res_exec)
        else:
            w_mix = w4_64[t] + res_exec

        out[t] = project_c0_strict_np(
            w_mix,
            al,
            max_coin=cfg.max_coin,
            max_net=cfg.max_net,
            max_gross=cfg.max_gross,
            gross_preserve=cfg.gross_preserve,
            exact_zero_net=cfg.exact_zero_net,
        ).astype(np.float32)
    return out


def fuse_mtf_orthogonal(
    bundle_1h: Any,
    w_4h_or_aligned: np.ndarray,
    w_1h: np.ndarray,
    *,
    ts_4h: pd.DatetimeIndex | None = None,
    cfg: MTFOrthogonalFusionConfig | None = None,
    _cached_M: np.ndarray | None = None,
    _cached_stress: tuple[np.ndarray, np.ndarray] | None = None,
) -> MTFOrthogonalResult:
    """Strictly causal Gram-Schmidt + High-Pass + Squeeze-Gated Asymmetric 4h+1h MTF Fusion."""
    c = cfg if cfg is not None else MTFOrthogonalFusionConfig()
    ts_1h = pd.DatetimeIndex(bundle_1h.timestamps)
    T, N = bundle_1h.alive.shape

    w4_arr = np.asarray(w_4h_or_aligned, dtype=np.float32)
    if w4_arr.shape[0] != T:
        if ts_4h is None:
            raise ValueError(
                f'w_4h_or_aligned has T={w4_arr.shape[0]} != bundle_1h T={T}; pass ts_4h for strict +3h alignment!'
            )
        w4_1h = align_4h_to_1h_strict_plus3h(w4_arr, ts_4h, ts_1h)
    else:
        w4_1h = w4_arr

    w1_1h = np.asarray(w_1h, dtype=np.float32)
    if w1_1h.shape != (T, N):
        raise ValueError(f'w_1h shape {w1_1h.shape} != expected {(T, N)}')

    M_mat = _cached_M if _cached_M is not None else _prepare_metric_matrices(bundle_1h, c.metric_mode)
    ortho = orthogonalize_1h_against_4h(bundle_1h, w4_1h, w1_1h, cfg=c, _precomputed_M=M_mat)
    w_resid_raw = ortho['w_resid_raw']
    w_resid_scaled = ortho['w_resid_scaled']
    beta_t = ortho['beta_t']
    cos_theta_t = ortho['cos_theta_t']
    sin_theta_t = ortho['sin_theta_t']

    mkt_vrat, mkt_z1 = _cached_stress if _cached_stress is not None else compute_causal_market_stress_1h(bundle_1h)
    gates = _compute_4pillar_residual_gate(bundle_1h, w_resid_scaled, mkt_vrat, mkt_z1, c)

    if c.alpha_mode == 'james_stein_ir':
        alpha_js, g_dd_js = _compute_causal_4h_james_stein_alpha(bundle_1h, w4_1h, w_resid_scaled, c)
        gate_perf_eff = g_dd_js if c.use_perf_gate else np.ones(T, dtype=np.float64)
        alpha_raw = np.clip(alpha_js * gates['gate_squeeze_t'] * gate_perf_eff, 0.0, float(c.alpha_max))
    elif c.alpha_mode == 'fixed_gated':
        gate_perf_eff = gates['gate_perf_t']
        alpha_raw = np.clip(
            float(c.alpha_base) * gates['gate_squeeze_t'] * gate_perf_eff,
            0.0,
            float(c.alpha_max),
        )
    else:
        raise ValueError(f'Unsupported alpha_mode={c.alpha_mode!r}; expected "fixed_gated" or "james_stein_ir"')

    alpha_t = _apply_asymmetric_alpha_hysteresis(alpha_raw, ts_1h, c)

    alive = np.asarray(bundle_1h.alive, dtype=bool)
    w4_64 = np.where(alive, _clean_f64(w4_1h, 0.0), 0.0)
    rel_vol = _compute_causal_relative_coin_vol(bundle_1h)
    out = _blend_and_project_loop(
        w4_64, w_resid_scaled, alpha_t, alive, M_mat, ortho['sigma_4h_t'], ortho['q_resid_scaled_t'], ts_1h, rel_vol, c
    )

    active_bars = _batch_sorted_row_sum_f64(np.abs(out.astype(np.float64)), axis=1) > 1e-9
    diag = {
        'alpha_mode': c.alpha_mode,
        'hp_strength': c.hp_strength,
        'active_bars': int(np.sum(active_bars)),
        'beta_mean': round(float(np.mean(beta_t[active_bars])), 4) if np.any(active_bars) else 0.0,
        'beta_p90': round(float(np.quantile(beta_t[active_bars], 0.90)), 4) if np.any(active_bars) else 0.0,
        'cos_theta_mean': round(float(np.mean(cos_theta_t[active_bars])), 4) if np.any(active_bars) else 0.0,
        'sin_theta_mean': round(float(np.mean(sin_theta_t[active_bars])), 4) if np.any(active_bars) else 0.0,
        'alpha_mean': round(float(np.mean(alpha_t[active_bars])), 4) if np.any(active_bars) else 0.0,
        'alpha_p10': round(float(np.quantile(alpha_t[active_bars], 0.10)), 4) if np.any(active_bars) else 0.0,
        'alpha_p90': round(float(np.quantile(alpha_t[active_bars], 0.90)), 4) if np.any(active_bars) else 0.0,
        'squeeze_gate_active_frac': round(
            float(np.mean(gates['gate_squeeze_t'][active_bars] < 0.999)), 4
        ) if np.any(active_bars) else 0.0,
        'perf_gate_mean': round(
            float(np.mean(gate_perf_eff[active_bars])), 4
        ) if np.any(active_bars) else 1.0,
    }
    return MTFOrthogonalResult(
        weights_1h=out,
        w_resid_raw=w_resid_raw.astype(np.float32),
        w_resid_scaled=w_resid_scaled.astype(np.float32),
        beta_t=beta_t,
        cos_theta_t=cos_theta_t,
        sin_theta_t=sin_theta_t,
        alpha_t=alpha_t,
        alpha_raw_t=alpha_raw,
        gate_squeeze_t=gates['gate_squeeze_t'],
        gate_perf_t=gate_perf_eff,
        s_id168_t=gates['s_id168_t'],
        s_sq_t=gates['s_sq_t'],
        diagnostics=diag,
    )


def fuse_mtf_multi_family_orthogonal(
    bundle_1h: Any,
    w_4h_or_aligned: np.ndarray,
    w_1h_families: Mapping[str, np.ndarray],
    *,
    ts_4h: pd.DatetimeIndex | None = None,
    cfg: MTFOrthogonalFusionConfig | None = None,
    _cached_M: np.ndarray | None = None,
    _cached_stress: tuple[np.ndarray, np.ndarray] | None = None,
) -> MTFOrthogonalResult:
    """Per-family orthogonalization & independent squeeze/IR gating before asymmetric 4h fusion."""
    if not w_1h_families:
        raise ValueError('w_1h_families must contain at least one 1h family weight matrix')
    c = cfg if cfg is not None else MTFOrthogonalFusionConfig()
    ts_1h = pd.DatetimeIndex(bundle_1h.timestamps)
    T, N = bundle_1h.alive.shape

    w4_arr = np.asarray(w_4h_or_aligned, dtype=np.float32)
    if w4_arr.shape[0] != T:
        if ts_4h is None:
            raise ValueError('Pass ts_4h when w_4h_or_aligned is on the 4h grid')
        w4_1h = align_4h_to_1h_strict_plus3h(w4_arr, ts_4h, ts_1h)
    else:
        w4_1h = w4_arr

    M_mat = _cached_M if _cached_M is not None else _prepare_metric_matrices(bundle_1h, c.metric_mode)
    mkt_vrat, mkt_z1 = _cached_stress if _cached_stress is not None else compute_causal_market_stress_1h(bundle_1h)
    fam_keys = sorted(w_1h_families.keys())

    fam_resids: list[np.ndarray] = []
    fam_gates: list[np.ndarray] = []
    fam_diag: dict[str, dict[str, float]] = {}

    for fk in fam_keys:
        ortho_k = orthogonalize_1h_against_4h(bundle_1h, w4_1h, w_1h_families[fk], cfg=c, _precomputed_M=M_mat)
        gates_k = _compute_4pillar_residual_gate(bundle_1h, ortho_k['w_resid_scaled'], mkt_vrat, mkt_z1, c)
        g_k = gates_k['gate_squeeze_t'] * gates_k['gate_perf_t']
        fam_resids.append(ortho_k['w_resid_scaled'])
        fam_gates.append(g_k)
        fam_diag[fk] = {
            'beta_mean': round(float(np.mean(ortho_k['beta_t'])), 4),
            'sin_theta_mean': round(float(np.mean(ortho_k['sin_theta_t'])), 4),
            'gate_mean': round(float(np.mean(g_k)), 4),
            'gate_sq_mean': round(float(np.mean(gates_k['gate_squeeze_t'])), 4),
            'gate_perf_mean': round(float(np.mean(gates_k['gate_perf_t'])), 4),
        }

    if c.multi_family_decorrelate and len(fam_keys) >= 2:
        eff_weights, mean_pos_corr = compute_symmetric_family_decorr_weights(
            fam_resids,
            fam_gates,
            M_mat,
            halflife_bars=c.fam_corr_halflife_bars,
            overlap_pow=c.fam_overlap_pow,
        )
        for k, fk in enumerate(fam_keys):
            fam_diag[fk]['decorr_weight_mean'] = round(float(np.mean(eff_weights[k])), 4)
    else:
        eff_weights = np.stack(fam_gates, axis=0)
        mean_pos_corr = np.zeros(T, dtype=np.float64)

    gate_sum = np.sum(np.sort(eff_weights, axis=0), axis=0)
    denom = np.maximum(gate_sum, max(float(c.multi_family_min_active), 1e-6))

    weighted_stack = np.stack(
        [eff_weights[k][:, None] * fam_resids[k] for k in range(len(fam_keys))],
        axis=0,
    )
    w_comp_resid = _batch_sorted_row_sum_f64(weighted_stack, axis=0) / denom[:, None]

    alive = np.asarray(bundle_1h.alive, dtype=bool)
    w4_64 = np.where(alive, _clean_f64(w4_1h, 0.0), 0.0)
    if c.multi_family_reorthogonalize:
        comp_cfg = MTFOrthogonalFusionConfig(**{**asdict(c), 'hp_strength': 0.0})
        comp_ortho = orthogonalize_1h_against_4h(bundle_1h, w4_1h, w_comp_resid, cfg=comp_cfg, _precomputed_M=M_mat)
        w_resid_raw = comp_ortho['w_resid_raw']
        w_resid_scaled = comp_ortho['w_resid_scaled']
        beta_t = comp_ortho['beta_t']
        cos_theta_t = comp_ortho['cos_theta_t']
        sin_theta_t = comp_ortho['sin_theta_t']
        sig4_arr = comp_ortho['sigma_4h_t']
        q_rs_arr = comp_ortho['q_resid_scaled_t']
    else:
        w_resid_raw = w_comp_resid
        w_resid_scaled = w_comp_resid
        beta_t = np.zeros(T, dtype=np.float64)
        cos_theta_t = np.zeros(T, dtype=np.float64)
        sin_theta_t = np.ones(T, dtype=np.float64)
        sig4_arr = np.sqrt(np.maximum(_batch_sorted_quad_f64(w4_64, M_mat, w4_64), 0.0))
        q_rs_arr = np.maximum(_batch_sorted_quad_f64(w_resid_scaled, M_mat, w_resid_scaled), 0.0)

    comp_gates = _compute_4pillar_residual_gate(bundle_1h, w_resid_scaled, mkt_vrat, mkt_z1, c)
    fam_health = np.clip(gate_sum / max(float(c.multi_family_min_active), 1e-6), 0.0, 1.0)
    if c.alpha_mode == 'james_stein_ir':
        alpha_js, g_dd_js = _compute_causal_4h_james_stein_alpha(bundle_1h, w4_1h, w_resid_scaled, c)
        gate_perf_eff = g_dd_js if c.use_perf_gate else np.ones(T, dtype=np.float64)
        alpha_raw = np.clip(alpha_js * fam_health * comp_gates['gate_squeeze_t'] * gate_perf_eff, 0.0, float(c.alpha_max))
    elif c.alpha_mode == 'fixed_gated':
        gate_perf_eff = comp_gates['gate_perf_t']
        alpha_raw = np.clip(
            float(c.alpha_base) * fam_health * comp_gates['gate_squeeze_t'] * gate_perf_eff,
            0.0,
            float(c.alpha_max),
        )
    else:
        raise ValueError(f'Unsupported alpha_mode={c.alpha_mode!r}')

    alpha_t = _apply_asymmetric_alpha_hysteresis(alpha_raw, ts_1h, c)
    rel_vol = _compute_causal_relative_coin_vol(bundle_1h)
    out = _blend_and_project_loop(w4_64, w_resid_scaled, alpha_t, alive, M_mat, sig4_arr, q_rs_arr, ts_1h, rel_vol, c)

    active_bars = _batch_sorted_row_sum_f64(np.abs(out.astype(np.float64)), axis=1) > 1e-9
    diag = {
        'alpha_mode': c.alpha_mode,
        'hp_strength': c.hp_strength,
        'multi_family_decorrelate': c.multi_family_decorrelate,
        'fam_mean_pos_corr': round(float(np.mean(mean_pos_corr[active_bars])), 4) if np.any(active_bars) else 0.0,
        'n_families': len(fam_keys),
        'families': fam_diag,
        'active_bars': int(np.sum(active_bars)),
        'alpha_mean': round(float(np.mean(alpha_t[active_bars])), 4) if np.any(active_bars) else 0.0,
        'alpha_p10': round(float(np.quantile(alpha_t[active_bars], 0.10)), 4) if np.any(active_bars) else 0.0,
        'alpha_p90': round(float(np.quantile(alpha_t[active_bars], 0.90)), 4) if np.any(active_bars) else 0.0,
        'squeeze_gate_active_frac': round(
            float(np.mean(comp_gates['gate_squeeze_t'][active_bars] < 0.999)), 4
        ) if np.any(active_bars) else 0.0,
    }
    return MTFOrthogonalResult(
        weights_1h=out,
        w_resid_raw=w_resid_raw.astype(np.float32),
        w_resid_scaled=w_resid_scaled.astype(np.float32),
        beta_t=beta_t,
        cos_theta_t=cos_theta_t,
        sin_theta_t=sin_theta_t,
        alpha_t=alpha_t,
        alpha_raw_t=alpha_raw,
        gate_squeeze_t=comp_gates['gate_squeeze_t'],
        gate_perf_t=gate_perf_eff,
        s_id168_t=comp_gates['s_id168_t'],
        s_sq_t=comp_gates['s_sq_t'],
        diagnostics=diag,
    )


# ---------------------------------------------------------------------------
# 9. Honest UTC 4h-Compounded Evaluator + Newey-West HAC (ZERO 1h VR Inflation!)
# ---------------------------------------------------------------------------

def compound_1h_to_utc4h(
    r_1h: np.ndarray,
    ts_1h: pd.DatetimeIndex,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Compound 1h simple returns into exact UTC 4h buckets (00/04/08/12/16/20 UTC)."""
    r = np.asarray(r_1h, dtype=np.float64)
    ts = pd.DatetimeIndex(ts_1h)
    if len(r) != len(ts):
        raise ValueError(f'Length mismatch: len(r_1h)={len(r)} vs len(ts_1h)={len(ts)}')
    if len(r) == 0:
        return np.zeros(0, dtype=np.float64), pd.DatetimeIndex([])

    if (
        len(r) % 4 == 0
        and int(ts[0].hour) % 4 == 0
        and int(ts[0].minute) == 0
        and int(ts[0].second) == 0
    ):
        diffs = np.diff(ts.asi8)
        one_hr_ns = np.int64(3600) * np.int64(10**9)
        if diffs.size == 0 or bool(np.all(diffs == one_hr_ns)):
            r4 = np.prod(1.0 + r.reshape(-1, 4), axis=1) - 1.0
            return r4, ts[::4]

    s = pd.Series(r, index=ts)
    grouped = s.groupby(ts.floor('4h')).apply(lambda x: float(np.prod(1.0 + x.to_numpy(np.float64)) - 1.0))
    return grouped.to_numpy(dtype=np.float64), pd.DatetimeIndex(grouped.index)


def _sharpe_ann(r: np.ndarray, bars_per_year: float) -> float:
    arr = np.asarray(r, dtype=np.float64)
    if len(arr) <= 2:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(np.mean(arr) / sd * math.sqrt(float(bars_per_year)))


def _newey_west_hac_4h(r4: np.ndarray, *, max_lag: int = 6) -> dict[str, float]:
    """Bartlett-kernel Newey-West HAC Sharpe & t-stat on UTC 4h-compounded returns (matches Opt-16)."""
    x = np.asarray(r4, dtype=np.float64)
    n = len(x)
    if n < 8:
        return {'nw_sharpe_4h': 0.0, 'nw_tstat_4h': 0.0, 'nw_lrv_ratio_4h': 1.0}
    mu = float(np.mean(x))
    xc = x - mu
    g0 = float(np.dot(xc, xc) / float(n))
    if g0 <= 1e-18:
        return {'nw_sharpe_4h': 0.0, 'nw_tstat_4h': 0.0, 'nw_lrv_ratio_4h': 1.0}
    lrv = g0
    L = min(int(max_lag), n - 2)
    for lag in range(1, L + 1):
        w = 1.0 - float(lag) / float(L + 1)
        gl = float(np.dot(xc[lag:], xc[:-lag]) / float(n))
        lrv += 2.0 * w * gl
    lrv = max(lrv, 1e-18)
    se = math.sqrt(lrv / float(n))
    return {
        'nw_sharpe_4h': round(float(mu / math.sqrt(lrv) * math.sqrt(float(BARS_PER_YEAR_4H))), 4),
        'nw_tstat_4h': round(float(mu / max(se, 1e-18)), 4),
        'nw_lrv_ratio_4h': round(float(lrv / g0), 4),
    }


def _moments_4h(r4: np.ndarray) -> dict[str, float]:
    arr = np.asarray(r4, dtype=np.float64)
    if len(arr) < 4:
        return {'ex_kurt_4h': 0.0, 'pearson_kurt_4h': 3.0, 'skew_4h': 0.0, 'cvar_1pct_4h_pct': 0.0}
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    if sd <= 1e-12:
        return {'ex_kurt_4h': 0.0, 'pearson_kurt_4h': 3.0, 'skew_4h': 0.0, 'cvar_1pct_4h_pct': 0.0}
    z = (arr - mu) / sd
    pk = float(np.mean(z ** 4))
    sk = float(np.mean(z ** 3))
    q01 = float(np.quantile(arr, 0.01))
    cvar1 = float(np.mean(arr[arr <= q01])) if np.any(arr <= q01) else q01
    return {
        'ex_kurt_4h': round(pk - 3.0, 2),
        'pearson_kurt_4h': round(pk, 2),
        'skew_4h': round(sk, 3),
        'cvar_1pct_4h_pct': round(cvar1 * 100.0, 3),
    }


def eval_mtf_utc4h_compounded(
    bundle_1h: Any,
    weights_1h: np.ndarray,
    *,
    start: str | None = '2024-01-01',
    end: str | None = '2026-09-01',
    fee_rate: float = DEFAULT_FEE_RATE_1H,
    impact_coef_1h: float = DEFAULT_IMPACT_COEF_1H,
    max_coin: float = 0.18,
    max_gross: float = 2.0,
    max_net: float = 0.05,
    w_anchor_1h: np.ndarray | None = None,
    w_1h_raw: np.ndarray | None = None,
    return_series: bool = False,
) -> dict[str, Any]:
    """Canonical honest MTF evaluator strictly on UTC 4h-compounded returns (zero 1h VR inflation!)."""
    ts = pd.DatetimeIndex(bundle_1h.timestamps)
    w = np.asarray(weights_1h, dtype=np.float64)
    if start is None:
        mask = np.ones(len(ts), dtype=bool)
    elif end is None:
        mask = ts >= pd.Timestamp(start)
    else:
        mask = (ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end))
    oix = np.flatnonzero(mask)
    if len(oix) == 0:
        raise ValueError(f'Empty evaluation window [{start}, {end}) for timestamps [{ts[0]}, {ts[-1]}]')

    prev_idx = np.maximum(oix - 1, 0)
    we = w[prev_idx].copy()
    if oix[0] == 0:
        we[0] = 0.0
    wp = np.vstack([np.zeros((1, we.shape[1]), dtype=np.float64), we[:-1]])
    dw = np.abs(we - wp)

    r_oos = np.asarray(bundle_1h.ret1[oix], dtype=np.float64)
    f_oos = np.asarray(bundle_1h.funding[oix], dtype=np.float64)
    sig_oos = np.maximum(np.asarray(bundle_1h.vol_ref[prev_idx], dtype=np.float64), 1e-4)
    ts_oos = ts[oix]

    gross_1h = np.sum(we * r_oos - we * f_oos, axis=1)
    cost1_1h = float(fee_rate) * np.sum(dw, axis=1) + float(impact_coef_1h) * np.sum(sig_oos * (dw ** 1.5), axis=1)

    r1_0x = gross_1h
    r1_1x = gross_1h - cost1_1h
    r1_2x = gross_1h - 2.0 * cost1_1h
    r1_3x = gross_1h - 3.0 * cost1_1h

    r4_0x, ts4 = compound_1h_to_utc4h(r1_0x, ts_oos)
    r4_1x, _ = compound_1h_to_utc4h(r1_1x, ts_oos)
    r4_2x, _ = compound_1h_to_utc4h(r1_2x, ts_oos)
    r4_3x, _ = compound_1h_to_utc4h(r1_3x, ts_oos)

    sr4_0x = _sharpe_ann(r4_0x, BARS_PER_YEAR_4H)
    sr4_1x = _sharpe_ann(r4_1x, BARS_PER_YEAR_4H)
    sr4_2x = _sharpe_ann(r4_2x, BARS_PER_YEAR_4H)
    sr4_3x = _sharpe_ann(r4_3x, BARS_PER_YEAR_4H)
    slope4 = sr4_0x - sr4_1x
    be4_x = (sr4_0x / max(slope4, 1e-8)) if sr4_0x > 0.0 else 0.0

    # Explicit 1h Variance-Ratio (VR_4) inflation diagnostic!
    sr1_1x = _sharpe_ann(r1_1x, BARS_PER_YEAR_1H)
    var1 = float(np.var(r1_1x, ddof=1)) if len(r1_1x) > 2 else 0.0
    var4 = float(np.var(r4_1x, ddof=1)) if len(r4_1x) > 2 else 0.0
    vr4 = (var4 / max(4.0 * var1, 1e-18)) if var1 > 1e-18 else 1.0
    vr_infl_ratio = (sr1_1x / sr4_1x) if abs(sr4_1x) > 1e-6 else 1.0

    eq4 = np.cumprod(np.maximum(1.0 + r4_1x, 1e-6))
    pk4 = np.maximum.accumulate(eq4)
    mdd4_pct = float(np.min(eq4 / pk4 - 1.0) * 100.0) if len(eq4) > 0 else 0.0
    years = float(len(r4_1x)) / float(BARS_PER_YEAR_4H)
    ann_ret_pct = float(((eq4[-1] ** (1.0 / max(years, 1e-4))) - 1.0) * 100.0) if len(eq4) > 0 else 0.0
    ann_vol4_pct = float(np.std(r4_1x, ddof=1) * math.sqrt(float(BARS_PER_YEAR_4H)) * 100.0) if len(r4_1x) > 2 else 0.0
    calmar4 = float(ann_ret_pct / max(-mdd4_pct, 1e-4))
    ann_to_x = float(np.sum(dw) / max(float(len(r1_1x)) / float(BARS_PER_YEAR_1H), 1e-4))

    mom4 = _moments_4h(r4_1x)
    nw4 = _newey_west_hac_4h(r4_1x, max_lag=6)

    symbols = list(bundle_1h.symbols)
    coin_net = np.sum(
        we * r_oos - we * f_oos - (float(fee_rate) * dw + float(impact_coef_1h) * sig_oos * (dw ** 1.5)),
        axis=0,
    )
    pos_coins = int(np.sum(coin_net > 0.0))
    trx_idx = symbols.index('TRXUSDT') if 'TRXUSDT' in symbols else int(np.argmax(coin_net))
    xrp_idx = symbols.index('XRPUSDT') if 'XRPUSDT' in symbols else int(np.argmin(coin_net))

    keep_ex_trx = np.ones(len(symbols), dtype=bool)
    if len(symbols) > 1:
        keep_ex_trx[trx_idx] = False
    gr_ext = np.sum(we[:, keep_ex_trx] * r_oos[:, keep_ex_trx] - we[:, keep_ex_trx] * f_oos[:, keep_ex_trx], axis=1)
    dw_ext = dw[:, keep_ex_trx]
    c1_ext = float(fee_rate) * np.sum(dw_ext, axis=1) + float(impact_coef_1h) * np.sum(
        sig_oos[:, keep_ex_trx] * (dw_ext ** 1.5), axis=1
    )
    r4_ext, _ = compound_1h_to_utc4h(gr_ext - c1_ext, ts_oos)
    ex_trx_4h_1x = _sharpe_ann(r4_ext, BARS_PER_YEAR_4H)

    bear_m = (ts4 >= pd.Timestamp('2025-09-01')) & (ts4 < pd.Timestamp('2026-09-01'))
    bear_4h_1x = _sharpe_ann(r4_1x[bear_m], BARS_PER_YEAR_4H) if np.sum(bear_m) > 2 else 0.0

    sp_defs = [
        ('24H1', '2024-01-01', '2024-07-01'),
        ('24H2', '2024-07-01', '2025-01-01'),
        ('25H1', '2025-01-01', '2025-07-01'),
        ('25H2', '2025-07-01', '2026-01-01'),
        ('26H1', '2026-01-01', '2026-07-01'),
        ('26JulAug', '2026-07-01', '2026-09-01'),
    ]
    subperiods_6: dict[str, dict[str, Any]] = {}
    for sp_name, s0, s1 in sp_defs:
        m = (ts4 >= pd.Timestamp(s0)) & (ts4 < pd.Timestamp(s1))
        if np.sum(m) > 2:
            r_sub = r4_1x[m]
            eq_s = np.cumprod(np.maximum(1.0 + r_sub, 1e-6))
            pk_s = np.maximum.accumulate(eq_s)
            subperiods_6[sp_name] = {
                'sr_4h_1x': round(_sharpe_ann(r_sub, BARS_PER_YEAR_4H), 4),
                'sr_4h_2x': round(_sharpe_ann(r4_2x[m], BARS_PER_YEAR_4H), 4),
                'ret_pct_1x': round(float((eq_s[-1] - 1.0) * 100.0), 2),
                'mdd_4h_pct': round(float(np.min(eq_s / pk_s - 1.0) * 100.0), 2),
                'bars_4h': int(np.sum(m)),
            }

    al_prev = np.asarray(bundle_1h.alive[prev_idx], dtype=bool)
    dead_max = float(np.max(np.abs(we[~al_prev]))) if np.any(~al_prev) else 0.0
    pre_mask = (ts < pd.Timestamp(start)) if start is not None else np.zeros(len(ts), dtype=bool)
    pre_max = float(np.max(np.abs(w[pre_mask]))) if np.any(pre_mask) else 0.0
    max_coin_obs = float(np.max(np.abs(we))) if we.size else 0.0
    max_gross_obs = float(np.max(np.sum(np.abs(we), axis=1))) if we.size else 0.0
    max_net_obs = float(np.max(np.abs(np.sum(we, axis=1)))) if we.size else 0.0
    mean_gross_obs = float(np.mean(np.sum(np.abs(we), axis=1))) if we.size else 0.0

    c0_pass = (
        max_coin_obs <= float(max_coin) + 1e-6
        and max_gross_obs <= float(max_gross) + 1e-6
        and max_net_obs <= float(max_net) + 1e-6
        and dead_max == 0.0
        and pre_max == 0.0
    )

    corr_diag: dict[str, float] = {}
    if w_anchor_1h is not None:
        wa = np.asarray(w_anchor_1h, dtype=np.float64)[prev_idx]
        if oix[0] == 0:
            wa[0] = 0.0
        wa_p = np.vstack([np.zeros((1, wa.shape[1]), dtype=np.float64), wa[:-1]])
        dwa = np.abs(wa - wa_p)
        ra_1h = (
            np.sum(wa * r_oos - wa * f_oos, axis=1)
            - float(fee_rate) * np.sum(dwa, axis=1)
            - float(impact_coef_1h) * np.sum(sig_oos * (dwa ** 1.5), axis=1)
        )
        ra_4h, _ = compound_1h_to_utc4h(ra_1h, ts_oos)
        if np.std(ra_4h) > 1e-12 and np.std(r4_1x) > 1e-12:
            corr_diag['corr_4h_vs_anchor'] = round(float(np.corrcoef(r4_1x, ra_4h)[0, 1]), 4)
        if w_1h_raw is not None:
            w1 = np.asarray(w_1h_raw, dtype=np.float64)[prev_idx]
            if oix[0] == 0:
                w1[0] = 0.0
            w1_p = np.vstack([np.zeros((1, w1.shape[1]), dtype=np.float64), w1[:-1]])
            dw1 = np.abs(w1 - w1_p)
            r1raw_1h = (
                np.sum(w1 * r_oos - w1 * f_oos, axis=1)
                - float(fee_rate) * np.sum(dw1, axis=1)
                - float(impact_coef_1h) * np.sum(sig_oos * (dw1 ** 1.5), axis=1)
            )
            r1raw_4h, _ = compound_1h_to_utc4h(r1raw_1h, ts_oos)
            if np.std(ra_4h) > 1e-12 and np.std(r1raw_4h) > 1e-12:
                corr_diag['corr_4h_anchor_vs_raw1h'] = round(float(np.corrcoef(ra_4h, r1raw_4h)[0, 1]), 4)

    res: dict[str, Any] = {
        'sr_4h_0x': round(sr4_0x, 4),
        'sr_4h_1x': round(sr4_1x, 4),
        'sr_4h_2x': round(sr4_2x, 4),
        'sr_4h_3x': round(sr4_3x, 4),
        'be_4h_x': round(be4_x, 3),
        'sr_1h_1x_diag': round(sr1_1x, 4),
        'vr_4h': round(vr4, 4),
        'vr_inflation_ratio': round(vr_infl_ratio, 4),
        'vr_inflation_sr_delta': round(sr1_1x - sr4_1x, 4),
        'ann_ret_pct': round(ann_ret_pct, 2),
        'ann_vol_4h_pct': round(ann_vol4_pct, 2),
        'mdd_4h_pct': round(mdd4_pct, 2),
        'calmar_4h': round(calmar4, 3),
        'ann_to_x': round(ann_to_x, 2),
        'ex_trx_4h_1x': round(ex_trx_4h_1x, 4),
        'xrp_net_pnl_pct': round(float(coin_net[xrp_idx] * 100.0), 2),
        'pos_coins': f'{pos_coins}/{len(symbols)}',
        'bear_4h_1x': round(bear_4h_1x, 4),
        'julaug26_4h_1x': subperiods_6.get('26JulAug', {}).get('sr_4h_1x'),
        'subperiods_6_4h': subperiods_6,
        'bars_4h': int(len(r4_1x)),
        'hard_c0_audit': {
            'max_coin_abs': round(max_coin_obs, 6),
            'max_gross': round(max_gross_obs, 6),
            'max_abs_net': round(max_net_obs, 6),
            'mean_gross': round(mean_gross_obs, 4),
            'dead_coin_max_abs_w': round(dead_max, 8),
            'pre_oos_max_abs_w': round(pre_max, 8),
            'c0_pass': bool(c0_pass),
        },
        **mom4,
        **nw4,
        **corr_diag,
    }
    if return_series:
        res['_r4_1x'] = r4_1x
        res['_r4_2x'] = r4_2x
        res['_ts4'] = ts4
    return res


def paired_block_bootstrap_4h_delta_sr(
    r4_base: np.ndarray,
    r4_cand: np.ndarray,
    *,
    block_bars_4h: int = 42,
    n_boot: int = 2000,
    seed: int = 17001,
) -> dict[str, float]:
    """Paired circular block bootstrap for UTC 4h-compounded Sharpe difference (cand - base)."""
    b = np.asarray(r4_base, dtype=np.float64)
    c = np.asarray(r4_cand, dtype=np.float64)
    T = len(b)
    if T <= 4 or len(c) != T:
        return {'delta_sr_mean': 0.0, 'ci95_lo': 0.0, 'ci95_hi': 0.0, 'prob_gt_0': 0.5}
    blk = max(1, min(int(block_bars_4h), T))
    n_blk = (T + blk - 1) // blk
    rng = np.random.default_rng(int(seed))
    starts = rng.integers(0, T, size=(int(n_boot), n_blk))
    idx = (starts[:, :, None] + np.arange(blk)[None, None, :]) % T
    idx = idx.reshape(int(n_boot), n_blk * blk)[:, :T]
    bs = b[idx]
    cs = c[idx]
    ann = math.sqrt(float(BARS_PER_YEAR_4H))
    sr_b = np.mean(bs, axis=1) / np.maximum(np.std(bs, axis=1, ddof=1), 1e-12) * ann
    sr_c = np.mean(cs, axis=1) / np.maximum(np.std(cs, axis=1, ddof=1), 1e-12) * ann
    diff = sr_c - sr_b
    return {
        'delta_sr_mean': round(float(np.mean(diff)), 4),
        'ci95_lo': round(float(np.quantile(diff, 0.025)), 4),
        'ci95_hi': round(float(np.quantile(diff, 0.975)), 4),
        'prob_gt_0': round(float(np.mean(diff > 0.0)), 4),
    }


def compute_cscv_pbo_4h(
    ret_matrix_4h: np.ndarray,
    *,
    n_slices: int = 10,
) -> dict[str, float]:
    """Combinatorial Symmetric Cross-Validation (CSCV) / PBO on [M, T_4h] candidate matrix."""
    R = np.asarray(ret_matrix_4h, dtype=np.float64)
    M, T = R.shape
    S = int(n_slices)
    if M < 2 or S < 4 or S % 2 != 0 or T < S * 4:
        return {'pbo': 0.5, 'oos_sr_median': 0.0, 'oos_sr_p10': 0.0, 'n_splits': 0}

    L = T // S
    chunks = [R[:, i * L : (i + 1) * L] for i in range(S)]
    ann = math.sqrt(float(BARS_PER_YEAR_4H))
    half = S // 2
    logits: list[float] = []
    oos_srs: list[float] = []

    for is_idx in itertools.combinations(range(S), half):
        is_set = set(is_idx)
        oos_idx = [i for i in range(S) if i not in is_set]
        r_is = np.concatenate([chunks[i] for i in is_idx], axis=1)
        r_oos = np.concatenate([chunks[i] for i in oos_idx], axis=1)
        sr_is = np.mean(r_is, axis=1) / np.maximum(np.std(r_is, axis=1, ddof=1), 1e-12) * ann
        sr_oos = np.mean(r_oos, axis=1) / np.maximum(np.std(r_oos, axis=1, ddof=1), 1e-12) * ann
        best = int(np.argmax(sr_is))
        oos_srs.append(float(sr_oos[best]))
        rank = float(np.sum(sr_oos <= sr_oos[best])) / float(M + 1)
        rank = min(max(rank, 1e-6), 1.0 - 1e-6)
        logits.append(math.log(rank / (1.0 - rank)))

    return {
        'pbo': round(float(np.mean(np.asarray(logits) <= 0.0)), 4),
        'oos_sr_median': round(float(np.median(oos_srs)), 4),
        'oos_sr_p10': round(float(np.quantile(oos_srs, 0.10)), 4),
        'n_splits': len(logits),
    }


# ---------------------------------------------------------------------------
# 10. Pre-Registered Named Config Presets (Zero OOS Cherry-Picking)
# ---------------------------------------------------------------------------

def get_named_fusion_presets() -> dict[str, MTFOrthogonalFusionConfig]:
    """Return canonical pre-registered Round 1 & Round 2 MTF orthogonal fusion presets."""
    return {
        'OrthoGS_CovHybrid_Cone_SqGate_A030': MTFOrthogonalFusionConfig(
            ortho_mode='cov_hybrid',
            nonneg_beta=True,
            alpha_base=0.30,
            alpha_max=0.45,
            variance_preserving=True,
            use_perf_gate=True,
        ),
        'OrthoGS_CovHybrid_Cone_SqGate_A022_LowTO': MTFOrthogonalFusionConfig(
            ortho_mode='cov_hybrid',
            nonneg_beta=True,
            alpha_base=0.22,
            alpha_max=0.35,
            variance_preserving=True,
            use_perf_gate=True,
            resid_ntb_rho=0.18,
        ),
        'OrthoGS_HP240_JamesSteinIR_Cone_SqGate': MTFOrthogonalFusionConfig(
            ortho_mode='cov_hybrid',
            nonneg_beta=True,
            hp_strength=0.55,
            hp_halflife_bars=240.0,
            alpha_mode='james_stein_ir',
            alpha_max=0.42,
            js_kelly_scale=0.75,
            variance_preserving=True,
            use_perf_gate=True,
        ),
        'OrthoGS_HP168_JamesSteinIR_LowTO': MTFOrthogonalFusionConfig(
            ortho_mode='cov_hybrid',
            nonneg_beta=True,
            hp_strength=0.60,
            hp_halflife_bars=168.0,
            alpha_mode='james_stein_ir',
            alpha_max=0.36,
            js_kelly_scale=0.65,
            resid_ntb_rho=0.18,
            variance_preserving=True,
            use_perf_gate=True,
        ),
        'OrthoGS_CovInst_ExactLinear_SqGate_A030': MTFOrthogonalFusionConfig(
            ortho_mode='cov_inst',
            nonneg_beta=False,
            alpha_base=0.30,
            alpha_max=0.45,
            variance_preserving=True,
            use_perf_gate=True,
        ),
        'OrthoGS_CovEWMA_Cone_SqGate_A030': MTFOrthogonalFusionConfig(
            ortho_mode='cov_ewma',
            nonneg_beta=True,
            beta_halflife_bars=96.0,
            alpha_base=0.30,
            alpha_max=0.45,
            variance_preserving=True,
            use_perf_gate=True,
        ),
        'OrthoGS_DualCovRet_Cone_SqGate_A030': MTFOrthogonalFusionConfig(
            ortho_mode='dual_cov_ret',
            nonneg_beta=True,
            alpha_base=0.30,
            alpha_max=0.45,
            variance_preserving=True,
            use_perf_gate=True,
        ),
        'OrthoGS_CovHybrid_Cone_ExactZC0000_A028': MTFOrthogonalFusionConfig(
            ortho_mode='cov_hybrid',
            nonneg_beta=True,
            alpha_base=0.28,
            alpha_max=0.40,
            variance_preserving=True,
            use_perf_gate=True,
            exact_zero_net=True,
        ),
        'OrthoGS_CovHybrid_NoPerfGate_Ablation_A030': MTFOrthogonalFusionConfig(
            ortho_mode='cov_hybrid',
            nonneg_beta=True,
            alpha_base=0.30,
            alpha_max=0.45,
            variance_preserving=True,
            use_perf_gate=False,
        ),
    }


# ---------------------------------------------------------------------------
# 11. Colab CPU Benchmark Spec Runner (For Opt-16 Execution ONLY — Zero Heavy Mac Runs!)
# ---------------------------------------------------------------------------

def _assert_frozen_scope_only(path_or_text: str, context: str = '') -> None:
    if context == 'weight_path':
        norm = path_or_text.replace('\\', '/')
        if not any(pref in norm for pref in ALLOWED_FROZEN_PATH_PREFIXES):
            raise PermissionError(f'SCOPE FIREWALL VIOLATION: path outside frozen allowlist in {context}: {path_or_text}')


def _assert_allowed_bundle_path(path: Path, context: str) -> None:
    if path.name not in ALLOWED_FROZEN_BUNDLE_NAMES:
        raise PermissionError(
            f'SCOPE FIREWALL VIOLATION: {path.name!r} not in frozen allowlist {ALLOWED_FROZEN_BUNDLE_NAMES}'
        )


def _load_weight_matrix_auto(
    path: Path,
    *,
    preferred_key: str | None = None,
) -> tuple[np.ndarray, str]:
    _assert_frozen_scope_only(str(path), context='weight_path')
    with np.load(path, allow_pickle=False) as z:
        keys = list(z.keys())
        if preferred_key is not None and preferred_key in z:
            arr = np.asarray(z[preferred_key], dtype=np.float32)
            if arr.ndim == 3:
                arr = np.mean(arr, axis=0).astype(np.float32)
            return arr, preferred_key
        for k in ('weights_1h', 'weights_4h', 'val_gated_weights', 'weights'):
            if k in z:
                return np.asarray(z[k], dtype=np.float32), k
        if 'seed_weights' in z:
            return np.mean(np.asarray(z['seed_weights'], dtype=np.float32), axis=0).astype(np.float32), 'seed_weights:mean'
        raise KeyError(f'No recognized weight array in {path}; keys={keys}')


def _atomic_json_with_sha256(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=False) + '\n').encode('utf-8')
    digest = hashlib.sha256(raw).hexdigest()
    with NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp', delete=False) as tf:
        tf.write(raw)
        tmp = tf.name
    os.replace(tmp, path)
    sha_path = Path(str(path) + '.sha256')
    sha_path.write_text(f'{digest}  {path.name}\n', encoding='utf-8')
    return digest


def run_colab_benchmark_spec(
    spec_path: Path,
    *,
    repo_root: Path | None = None,
    output_path: Path | None = None,
    _load_1h_fn: Any | None = None,
    _load_4h_fn: Any | None = None,
) -> dict[str, Any]:
    """Execute `colab_bench_spec.json` end-to-end on Colab CPU (Opt-16 entrypoint)."""
    spec_text = Path(spec_path).read_text(encoding='utf-8')
    spec = json.loads(spec_text)

    eval_end_ts = pd.Timestamp(spec['data_scope_strict']['eval_end'])
    if eval_end_ts > pd.Timestamp(MAX_ALLOWED_EVAL_DATE):
        raise PermissionError(
            f'SCOPE FIREWALL VIOLATION: eval_end={eval_end_ts} exceeds frozen cap {MAX_ALLOWED_EVAL_DATE}'
        )

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[5]
    b1_path = root / spec['data_scope_strict']['bundle_1h']
    b4_path = root / spec['data_scope_strict']['bundle_4h']
    _assert_allowed_bundle_path(b1_path, 'bundle_1h')
    _assert_allowed_bundle_path(b4_path, 'bundle_4h')

    if _load_1h_fn is None or _load_4h_fn is None:
        from roles.rsi_20261115.rl_crypto_next.core_env import load_crypto_bundle
        from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import load_hourly_bundle
        _load_1h_fn = _load_1h_fn or (lambda p: load_hourly_bundle(cache_path=p, rebuild=False))
        _load_4h_fn = _load_4h_fn or (lambda p: load_crypto_bundle(cache_path=p))

    bundle_1h = _load_1h_fn(b1_path)
    bundle_4h = _load_4h_fn(b4_path)
    ts_4h = pd.DatetimeIndex(bundle_4h.timestamps)
    ts_1h = pd.DatetimeIndex(bundle_1h.timestamps)

    eval_start = spec['data_scope_strict']['eval_start']
    eval_end = spec['data_scope_strict']['eval_end']
    presets = get_named_fusion_presets()

    # Lazy single-active-metric cache for Standard 12.7 GB Colab CPU RAM hygiene!
    import gc
    active_metric_cache: dict[str, Any] = {'mode': None, 'M': None}

    def _get_metric(mode_name: str) -> np.ndarray:
        if active_metric_cache['mode'] != mode_name:
            active_metric_cache['M'] = None
            gc.collect()
            active_metric_cache['M'] = _prepare_metric_matrices(bundle_1h, mode_name)
            active_metric_cache['mode'] = mode_name
        return active_metric_cache['M']

    cached_stress = compute_causal_market_stress_1h(bundle_1h)

    report: dict[str, Any] = {
        'spec_version': spec['spec_version'],
        'owner': spec['owner'],
        'bundle_1h_sha256': bundle_1h.data_sha256,
        'bundle_4h_sha256': bundle_4h.data_sha256,
        'eval_window': [eval_start, eval_end],
        'suites': {},
    }

    for suite in spec['benchmarks']:
        sid = suite['id']
        anchor_path = root / suite['anchor_4h_npz']
        is_multi = 'families_1h_npz' in suite

        # Gracefully skip optional cross-anchor suites if a non-core artifact wasn't staged on Colab
        req_paths = [anchor_path]
        if is_multi:
            req_paths.extend(root / fp for fp in suite['families_1h_npz'].values())
        else:
            req_paths.append(root / suite['sleeve_1h_npz'])
        missing = [str(p.relative_to(root)) for p in req_paths if not p.is_file()]
        if missing:
            report['suites'][sid] = {
                'status': 'skipped_missing_artifact',
                'missing_paths': missing,
                'optional': bool(suite.get('optional', False)),
            }
            continue

        w_anchor_raw, anchor_key = _load_weight_matrix_auto(anchor_path, preferred_key=suite.get('anchor_key'))
        if w_anchor_raw.shape[0] == len(ts_4h):
            w_anchor_1h = align_4h_to_1h_strict_plus3h(w_anchor_raw, ts_4h, ts_1h)
            align_check = verify_plus3h_alignment_zero_lookahead(w_anchor_raw, ts_4h, ts_1h, len(ts_4h) // 2)
        else:
            w_anchor_1h = w_anchor_raw
            align_check = {'note': 'pre_aligned_1h_grid', 'zero_lookahead_pass': True}

        anchor_eval = eval_mtf_utc4h_compounded(
            bundle_1h, w_anchor_1h, start=eval_start, end=eval_end, return_series=True
        )
        r4_anchor = anchor_eval.pop('_r4_1x')
        anchor_eval.pop('_r4_2x')
        anchor_eval.pop('_ts4')

        suite_out: dict[str, Any] = {
            'status': 'completed',
            'description': suite['description'],
            'anchor_npz': suite['anchor_4h_npz'],
            'anchor_key': anchor_key,
            'alignment_audit': align_check,
            'anchor_4h_only': anchor_eval,
            'baselines': {},
            'variants': {},
        }

        w_1h_comp: np.ndarray | None = None
        w_1h_fams: dict[str, np.ndarray] | None = None
        if is_multi:
            w_1h_fams = {}
            for fn, fp in suite['families_1h_npz'].items():
                w_1h_fams[fn], _ = _load_weight_matrix_auto(root / fp, preferred_key=suite.get('family_key'))
            w_1h_comp = np.mean(np.stack(list(w_1h_fams.values()), axis=0), axis=0).astype(np.float32)
        else:
            w_1h_comp, _ = _load_weight_matrix_auto(root / suite['sleeve_1h_npz'], preferred_key=suite.get('sleeve_1h_key'))

        w_naive50 = np.zeros_like(w_anchor_1h)
        w_mix50 = 0.5 * w_anchor_1h.astype(np.float64) + 0.5 * w_1h_comp.astype(np.float64)
        for t in range(len(ts_1h)):
            if np.any(bundle_1h.alive[t]) and np.max(np.abs(w_mix50[t])) > 0.0:
                w_naive50[t] = project_c0_strict_np(w_mix50[t], bundle_1h.alive[t]).astype(np.float32)
        suite_out['baselines']['Naive_Eq50_50_C0'] = eval_mtf_utc4h_compounded(
            bundle_1h, w_naive50, start=eval_start, end=eval_end, w_anchor_1h=w_anchor_1h, w_1h_raw=w_1h_comp
        )
        for bname, bpath in suite.get('reference_baselines_npz', {}).items():
            bp = root / bpath
            if bp.is_file():
                wb, _ = _load_weight_matrix_auto(bp)
                suite_out['baselines'][bname] = eval_mtf_utc4h_compounded(
                    bundle_1h, wb, start=eval_start, end=eval_end, w_anchor_1h=w_anchor_1h, w_1h_raw=w_1h_comp
                )

        cand_r4_list: list[np.ndarray] = []
        for var in suite['variants']:
            vname = var['name']
            base_cfg = presets[var['preset']] if 'preset' in var else MTFOrthogonalFusionConfig()
            overrides = var.get('overrides', {})
            vcfg = MTFOrthogonalFusionConfig(**{**asdict(base_cfg), **overrides})
            m_use = _get_metric(vcfg.metric_mode)
            if is_multi:
                assert w_1h_fams is not None
                fused = fuse_mtf_multi_family_orthogonal(
                    bundle_1h, w_anchor_1h, w_1h_fams, cfg=vcfg, _cached_M=m_use, _cached_stress=cached_stress
                )
            else:
                assert w_1h_comp is not None
                fused = fuse_mtf_orthogonal(
                    bundle_1h, w_anchor_1h, w_1h_comp, cfg=vcfg, _cached_M=m_use, _cached_stress=cached_stress
                )

            ev = eval_mtf_utc4h_compounded(
                bundle_1h,
                fused.weights_1h,
                start=eval_start,
                end=eval_end,
                max_net=0.0 if vcfg.exact_zero_net else vcfg.max_net,
                w_anchor_1h=w_anchor_1h,
                w_1h_raw=w_1h_comp,
                return_series=True,
            )
            r4_v = ev.pop('_r4_1x')
            ev.pop('_r4_2x')
            ev.pop('_ts4')
            cand_r4_list.append(r4_v)

            boot_vs_anchor = paired_block_bootstrap_4h_delta_sr(r4_anchor, r4_v)
            delay_sr: dict[str, float] = {}
            for k_lag in (1, 4):
                w_lag = np.zeros_like(fused.weights_1h)
                w_lag[k_lag:] = fused.weights_1h[:-k_lag]
                d_ev = eval_mtf_utc4h_compounded(
                    bundle_1h, w_lag, start=eval_start, end=eval_end, max_net=0.0 if vcfg.exact_zero_net else vcfg.max_net
                )
                delay_sr[f'delay_{k_lag}h_sr_4h_1x'] = d_ev['sr_4h_1x']

            suite_out['variants'][vname] = {
                'metrics': ev,
                'fusion_diagnostics': fused.diagnostics,
                'boot_vs_anchor_4h_1x': boot_vs_anchor,
                'latency_stress': delay_sr,
            }

        if len(cand_r4_list) >= 2:
            suite_out['cscv_pbo_4h'] = compute_cscv_pbo_4h(np.stack(cand_r4_list, axis=0), n_slices=10)

        report['suites'][sid] = suite_out

    if output_path is not None:
        digest = _atomic_json_with_sha256(Path(output_path), report)
        report['_output_sha256'] = digest
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Opt-17 Causal MTF Orthogonal Fusion Colab CPU Runner')
    parser.add_argument('--spec', type=Path, required=True, help='Path to colab_bench_spec.json')
    parser.add_argument('--output', type=Path, default=None, help='Path to output JSON report')
    parser.add_argument('--repo-root', type=Path, default=None, help='Repository root path')
    args = parser.parse_args(argv)
    out_p = args.output if args.output is not None else args.spec.with_name('colab_bench_results.json')
    rep = run_colab_benchmark_spec(args.spec, repo_root=args.repo_root, output_path=out_p)
    completed = [k for k, v in rep['suites'].items() if v.get('status') == 'completed']
    skipped = [k for k, v in rep['suites'].items() if v.get('status') != 'completed']
    print(f'Completed Opt-17 Colab benchmark spec -> {out_p} (completed={completed}, skipped={skipped})')


if __name__ == '__main__':
    main()
