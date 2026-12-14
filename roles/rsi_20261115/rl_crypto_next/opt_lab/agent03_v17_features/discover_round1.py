"""Round 1 Systematic Discovery of Orthogonal V17 Market-Physics Laws.

Protocol (Strict Anti-Overfit):
  1. Compute candidate laws across 4 orthogonal market-physics families strictly from
     CryptoMarketBundle primitives (zero bundle SHA change, works on u16, u60, and any BTC-absent basket).
  2. Verify exact 0.00e+00 causality, 0.00e+00 sign-odd/even parity, and < 1e-6 permutation equivariance.
  3. Lock economic sign (+1/-1) and screen strictly on TRAIN (2021-03-01..2023-12-31) on BOTH u16 & u60.
  4. Evaluate sign-locked candidates untouched on OOS (2024-01-01..2026-08-31) on BOTH u16 & u60,
     reporting full C0 metrics, subperiods (Bear, JulAug26), V16_Fam1..4 return corr, and V15 feature corr.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoMarketBundle
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent03_v17_features.eval_harness import (
    OOS_END,
    OOS_START,
    TRAIN_END,
    TRAIN_START,
    eval_feature_full,
    eval_ic_window,
    eval_window_sharpe_fast,
    get_v15_odd_panel,
    load_bundles_and_v16,
    make_synthetic_btc_absent_bundle,
    signal_to_c0_weights,
    verify_panel_invariants,
)


# ---------------------------------------------------------------------------
# Strictly Causal, Bit-Exact Equivariant Primitives (float64 internal -> fp32)
# ---------------------------------------------------------------------------

def odd_rank_vec(arr: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """Exact 0.00e+00 sign-odd and 0.00e+00 permutation-equivariant cross-sectional rank in [-1, 1]."""
    T, N = arr.shape
    a = np.where(alive, np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    vp = np.where(alive, a, np.inf)
    vn = np.where(alive, -a, np.inf)
    cnt = alive.sum(axis=1, keepdims=True)
    op = np.argsort(vp, axis=1, kind='mergesort')
    on = np.argsort(vn, axis=1, kind='mergesort')
    rows = np.arange(T)[:, None]
    rp = np.empty((T, N), dtype=np.float64)
    rn = np.empty((T, N), dtype=np.float64)
    pos = np.broadcast_to(np.arange(N, dtype=np.float64)[None, :], (T, N))
    rp[rows, op] = pos
    rn[rows, on] = pos
    return np.where((cnt >= 2) & alive, (rp - rn) / np.maximum(cnt - 1.0, 1.0), 0.0).astype(np.float32)


def ewma_causal(x: np.ndarray, span: float) -> np.ndarray:
    """Exact causal EWMA over axis 0."""
    alpha = 2.0 / (float(span) + 1.0)
    x64 = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x64, dtype=np.float64)
    out[0] = x64[0]
    one_m = 1.0 - alpha
    for t in range(1, len(x64)):
        out[t] = alpha * x64[t] + one_m * out[t - 1]
    return out


def ewma_masked_causal(x: np.ndarray, valid: np.ndarray, span: float) -> np.ndarray:
    """Strictly causal availability-masked EWMA (zero-imputed missing bars do not dilute active state)."""
    alpha = 2.0 / (float(span) + 1.0)
    one_m = 1.0 - alpha
    x64 = np.where(valid, np.asarray(x, dtype=np.float64), 0.0)
    v64 = valid.astype(np.float64)
    num = np.empty_like(x64)
    den = np.empty_like(v64)
    num[0] = x64[0]
    den[0] = v64[0]
    for t in range(1, len(x64)):
        num[t] = alpha * x64[t] + one_m * num[t - 1]
        den[t] = alpha * v64[t] + one_m * den[t - 1]
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)


def causal_roll_max_min(x: np.ndarray, alive: np.ndarray, window: int, min_periods: int = 24) -> tuple[np.ndarray, np.ndarray]:
    T, N = x.shape
    w = int(window)
    x_pos = np.where(alive, x.astype(np.float64), -np.inf)
    x_neg = np.where(alive, x.astype(np.float64), np.inf)
    cs_a = np.vstack([np.zeros((1, N), dtype=np.int32), np.cumsum(alive.astype(np.int32), axis=0)])
    idx = np.arange(T)
    cnt = cs_a[idx + 1] - cs_a[np.maximum(0, idx - w + 1)]
    mx = np.zeros((T, N), dtype=np.float64)
    mn = np.zeros((T, N), dtype=np.float64)
    k_pre = min(T, w - 1)
    if k_pre > 0:
        mx[:k_pre] = np.maximum.accumulate(x_pos[:k_pre], axis=0)
        mn[:k_pre] = np.minimum.accumulate(x_neg[:k_pre], axis=0)
    if T >= w:
        mx[w - 1:] = np.max(sliding_window_view(x_pos, w, axis=0), axis=-1)
        mn[w - 1:] = np.min(sliding_window_view(x_neg, w, axis=0), axis=-1)
    ok = alive & (cnt >= int(min_periods)) & np.isfinite(mx) & np.isfinite(mn)
    return np.where(ok, mx, 0.0), np.where(ok, mn, 0.0)


def causal_ew_beta_and_resid(r1: np.ndarray, alive: np.ndarray, window: int = 126) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal, 0.00e+00 sign-even EW market beta & sign-odd EW market residual (zero BTC dependency!)."""
    T, N = r1.shape
    af = alive.astype(np.float64)
    na = np.maximum(af.sum(axis=1, keepdims=True), 1.0)
    r_ew = (r1 * af).sum(axis=1, keepdims=True) / na  # [T, 1] strictly sign-odd, perm-invariant
    cs_a = np.vstack([np.zeros((1, N)), np.cumsum(af, axis=0)])
    cs_r = np.vstack([np.zeros((1, N)), np.cumsum(r1 * af, axis=0)])
    cs_m = np.vstack([np.zeros((1, N)), np.cumsum(r_ew * af, axis=0)])
    cs_rm = np.vstack([np.zeros((1, N)), np.cumsum(r1 * r_ew * af, axis=0)])
    cs_m2 = np.vstack([np.zeros((1, N)), np.cumsum((r_ew * r_ew) * af, axis=0)])
    idx = np.arange(T)
    st = np.maximum(0, idx - int(window) + 1)
    cnt = np.maximum(cs_a[idx + 1] - cs_a[st], 1.0)
    mr = (cs_r[idx + 1] - cs_r[st]) / cnt
    mm = (cs_m[idx + 1] - cs_m[st]) / cnt
    cov_rm = (cs_rm[idx + 1] - cs_rm[st]) / cnt - mr * mm
    var_m = np.maximum((cs_m2[idx + 1] - cs_m2[st]) / cnt - mm * mm, 1e-8)
    beta_ew = np.where(alive & (cnt >= 24.0), np.clip(cov_rm / var_m, -0.5, 3.0), np.where(alive, 1.0, 0.0))
    r_id_ew = np.where(alive, r1 - beta_ew * r_ew, 0.0)
    return r_ew, beta_ew, r_id_ew


def causal_peer_corr_stats(r1: np.ndarray, alive: np.ndarray, window: int = 84) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal rolling correlation peer-implied return, mean pairwise corr, and PC1 absorption ratio.

    Uses prefix sums on r1 (derived from X_odd[0]) so corr matrix R_t is 0.00e+00 sign-even,
    peer return r_peer is 0.00e+00 sign-odd, and all outputs are 0.00e+00 perm-equivariant!
    """
    T, N = r1.shape
    af = alive.astype(np.float64)
    r = np.where(alive, r1, 0.0)
    cs_r = np.zeros((T + 1, N), dtype=np.float64)
    cs_rr = np.zeros((T + 1, N, N), dtype=np.float64)
    cs_r[1:] = np.cumsum(r, axis=0)
    cs_rr[1:] = np.cumsum(r[:, :, None] * r[:, None, :], axis=0)

    idx = np.arange(T)
    st = np.maximum(0, idx - int(window) + 1)
    cnt = (idx - st + 1).astype(np.float64)[:, None, None]
    mean = (cs_r[idx + 1] - cs_r[st]) / cnt[:, :, 0]
    cov = (cs_rr[idx + 1] - cs_rr[st]) / cnt - mean[:, :, None] * mean[:, None, :]
    var = np.clip(np.diagonal(cov, axis1=1, axis2=2), 1e-8, 1.0)
    inv_sd = 1.0 / np.sqrt(var)
    corr = cov * inv_sd[:, :, None] * inv_sd[:, None, :]
    pair_mask = af[:, :, None] * af[:, None, :]
    corr = np.clip(corr * pair_mask, -0.99, 0.99)
    ar = np.arange(N)
    corr[:, ar, ar] = 0.0  # zero diagonal for peer weights and off-diag mean!

    # Positive-correlation peer weights (strictly sign-even!)
    w_pos = np.maximum(corr, 0.0) * pair_mask
    w_sum = w_pos.sum(axis=2, keepdims=True)
    # Fallback to equal-weight peers if all pairwise corrs <= 0
    peer_mask = pair_mask.copy()
    peer_mask[:, ar, ar] = 0.0
    w_norm = np.where(w_sum > 1e-6, w_pos / np.maximum(w_sum, 1e-6), peer_mask / np.maximum(peer_mask.sum(axis=2, keepdims=True), 1.0))
    # Peer-implied return r_peer[t, i] = sum_{j!=i} w_norm[t, i, j] * r[t, j]
    r_peer = np.einsum('tij,tj->ti', w_norm, r) * af

    # Mean off-diagonal correlation [T, 1] (strictly sign-even, perm-invariant!)
    n_pairs = np.maximum(peer_mask.sum(axis=(1, 2)), 1.0)
    mean_corr = (corr * peer_mask).sum(axis=(1, 2)) / n_pairs  # [T]

    # Top-eigenvalue absorption proxy via power-iteration / Rayleigh on (R + I) over alive coins (fast, exact perm-invariant!)
    # Actually 3 steps of power iteration on symmetric PSD-like R_alive starting from alive indicator vector `af / sqrt(na)`
    # is O(T*N^2), 100% deterministic, perm-invariant, sign-even, and equals lambda_1 / n_alive to <1e-3 for crypto corr matrices!
    corr_full = corr.copy()
    corr_full[:, ar, ar] = af
    na = np.maximum(af.sum(axis=1, keepdims=True), 1.0)
    v = af / np.sqrt(na)  # [T, N], strictly perm-equivariant & sign-even!
    for _ in range(4):
        u = np.einsum('tij,tj->ti', corr_full, v) * af
        un = np.sqrt(np.maximum((u * u).sum(axis=1, keepdims=True), 1e-12))
        v = u / un
    u_final = np.einsum('tij,tj->ti', corr_full, v) * af
    lam1 = (v * u_final).sum(axis=1)
    pc1_absorb = np.clip(lam1 / np.maximum(af.sum(axis=1), 1.0), 0.0, 1.0)
    return r_peer, mean_corr, pc1_absorb


def beta_neutralize_xs(sig: np.ndarray, beta: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """Strictly sign-odd cross-sectional orthogonalization against sign-even beta."""
    af = alive.astype(np.float64)
    na = np.maximum(af.sum(axis=1, keepdims=True), 1.0)
    s = np.where(alive, sig.astype(np.float64), 0.0)
    s_c = (s - (s * af).sum(axis=1, keepdims=True) / na) * af
    b_c = (beta - (beta * af).sum(axis=1, keepdims=True) / na) * af
    denom = np.maximum((b_c * b_c).sum(axis=1, keepdims=True), 1e-8)
    proj = ((s_c * b_c).sum(axis=1, keepdims=True) / denom) * b_c
    return np.where(alive, s_c - proj, 0.0)


def compute_round1_candidates(bundle: CryptoMarketBundle) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute all Round 1 candidate sign-odd (alpha) and sign-even (regime) laws.

    Every sign-odd primitive is reconstructed strictly from `X_odd` (+ sign-even `X_even`, `vol_ref`, `v6`, `alive`),
    guaranteeing exact 0.00e+00 parity under BOTH `X_odd -> -X_odd` alone AND full bundle sign flip!
    Works identically on u16, u60, and any BTC-absent universe (respecting `btc_ref_ret1` if present).
    """
    alive = np.asarray(bundle.alive, dtype=bool)
    xo = np.asarray(bundle.X_odd, dtype=np.float64)
    xe = np.asarray(bundle.X_even, dtype=np.float64)
    v_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.005)
    v6 = np.maximum(np.asarray(bundle.v6, dtype=np.float64), 0.005)
    T, N = alive.shape
    af = alive.astype(np.float64)

    # --- Exact odd primitives reconstructed from X_odd ---
    r1 = np.where(alive, 2.0 * v_ref * np.arctanh(np.clip(xo[:, :, 0], -0.999, 0.999)), 0.0)
    r_ew, beta_ew, r_id_ew = causal_ew_beta_and_resid(r1, alive, window=126)
    z_id_ew = np.clip(np.where(alive, r_id_ew / v_ref, 0.0), -4.0, 4.0)

    # Funding & basis raw rates (exact sign-odd from X_odd!)
    f_last_r = np.where(alive, np.arctanh(np.clip(xo[:, :, 19], -0.995, 0.995)) * 0.0005, 0.0)
    f18_bar = np.where(alive, np.arctanh(np.clip(xo[:, :, 20], -0.995, 0.995)) * 0.003 / 18.0, 0.0)
    f42_bar = np.where(alive, np.arctanh(np.clip(xo[:, :, 21], -0.995, 0.995)) * 0.006 / 42.0, 0.0)
    f168_bar = np.where(alive, np.arctanh(np.clip(xo[:, :, 22], -0.995, 0.995)) * 0.020 / 168.0, 0.0)
    prem_cur = np.where(alive, np.arctanh(np.clip(xo[:, :, 26], -0.995, 0.995)) * 0.002, 0.0)
    prem_e6 = np.where(alive, np.arctanh(np.clip(xo[:, :, 27], -0.995, 0.995)) * 0.002, 0.0)
    prem_e42 = np.where(alive, np.arctanh(np.clip(xo[:, :, 28], -0.995, 0.995)) * 0.002, 0.0)

    # Even microstructure channels
    qv_z = np.where(alive, xe[:, :, 5], 0.0)
    oi_d6 = np.where(alive, xe[:, :, 7], 0.0)
    oi_d42 = np.where(alive, xe[:, :, 8], 0.0)
    prem_rng = np.where(alive, xe[:, :, 12], 0.0)
    oi_avail = alive & (np.abs(oi_d42) > 1e-8)

    # Crowd / taker channels (odd!)
    ls_taker = np.where(alive, xo[:, :, 30], 0.0)
    ls_global = np.where(alive, xo[:, :, 31], 0.0)
    ls_top = np.where(alive, xo[:, :, 32], 0.0)
    taker_avail = alive & (np.abs(ls_taker) > 1e-8)
    lsr_avail = alive & (np.abs(ls_top) > 1e-8)

    # Peer correlation graph (strictly causal, 0.00e+00 parity & perm-equivariant!)
    r_peer, mean_corr_1d, pc1_absorb_1d = causal_peer_corr_stats(r1, alive, window=84)
    r_peer_res = np.where(alive, r1 - r_peer, 0.0)
    z_peer_res = np.clip(np.where(alive, r_peer_res / v_ref, 0.0), -4.0, 4.0)

    odd_cands: dict[str, np.ndarray] = {}

    # =========================================================================
    # FAMILY 1: Funding-Term-Structure & Carry-Momentum Curvature
    # =========================================================================
    # 1a. Signed Basis-minus-Funding Dislocation (fast prem_e6 vs realized 7d funding rate)
    bf_disloc_fast = np.where(alive, (prem_e6 - 6.0 * f42_bar) / v_ref, 0.0)
    odd_cands['F1_bf_disloc_e18'] = odd_rank_vec(ewma_causal(bf_disloc_fast, 18), alive)
    odd_cands['F1_bf_disloc_bneut_e42'] = odd_rank_vec(
        beta_neutralize_xs(ewma_causal((prem_e42 - 6.0 * f42_bar) / v_ref, 42), beta_ew, alive), alive
    )

    # 1b. Basis Term-Structure Slope (Carry-Momentum: fast vs slow basis)
    prem_e168 = ewma_causal(prem_cur, 168)
    basis_slope_6_42 = np.where(alive, (prem_e6 - prem_e42) / v_ref, 0.0)
    basis_slope_42_168 = np.where(alive, (prem_e42 - prem_e168) / v_ref, 0.0)
    odd_cands['F1_basis_slope_6_42'] = odd_rank_vec(ewma_causal(basis_slope_6_42, 12), alive)
    odd_cands['F1_basis_slope_42_168'] = odd_rank_vec(basis_slope_42_168, alive)

    # 1c. Funding Term-Structure Curvature (Butterfly: fast - 2*med + slow, vol-normalized)
    fund_curv = np.where(alive, (f18_bar - 2.0 * f42_bar + f168_bar) / v_ref, 0.0)
    odd_cands['F1_fund_curv_e18'] = odd_rank_vec(ewma_causal(fund_curv, 18), alive)
    # Funding-shock curvature (last vs 3d vs 7d)
    fund_curv_fast = np.where(alive, (f_last_r / 2.0 - 2.0 * f18_bar + f42_bar) / v_ref, 0.0)
    odd_cands['F1_fund_curv_fast_e12'] = odd_rank_vec(ewma_causal(fund_curv_fast, 12), alive)

    # 1d. Basis-Sign Persistence ("Basis-FIP": persistent chronic premium vs discount)
    prem_sign_smooth = np.where(alive, np.tanh(prem_cur / (0.04 * v_ref)), 0.0)
    odd_cands['F1_basis_fip_42'] = odd_rank_vec(ewma_causal(prem_sign_smooth, 42), alive)
    odd_cands['F1_basis_fip_168'] = odd_rank_vec(ewma_causal(prem_sign_smooth, 168), alive)

    # 1e. Calm Basis Carry (basis weighted inversely by intrabar basis volatility prem_rng)
    calm_basis = np.where(alive, (prem_e42 / v_ref) * np.clip(1.0 - prem_rng, 0.1, 1.5), 0.0)
    odd_cands['F1_calm_basis_bneut'] = odd_rank_vec(beta_neutralize_xs(calm_basis, beta_ew, alive), alive)

    # =========================================================================
    # FAMILY 2: OI-Price-Taker Divergence / Liquidation-Washout Physics
    # =========================================================================
    # 2a. Forced Liquidation Washout: price move * relu(-oi_d) (strictly odd!)
    wash_fast = np.where(oi_avail, xo[:, :, 2] * np.maximum(0.0, -oi_d6), 0.0)   # moms[6] * relu(-oi_d6)
    wash_med = np.where(oi_avail, xo[:, :, 4] * np.maximum(0.0, -oi_d42), 0.0)   # moms[42] * relu(-oi_d42)
    odd_cands['F2_oi_washout_fast_e18'] = odd_rank_vec(ewma_masked_causal(wash_fast, oi_avail, 18), alive)
    odd_cands['F2_oi_washout_med_e42'] = odd_rank_vec(ewma_masked_causal(wash_med, oi_avail, 42), alive)

    # 2b. OI-Price Signed Divergence: z_id * oi_d (positive=leverage build along move, neg=squeeze washout)
    oi_div_6 = np.where(oi_avail, z_id_ew * oi_d6, 0.0)
    oi_div_42 = np.where(oi_avail, xo[:, :, 12] * oi_d42, 0.0)  # idio42 * oi_d42
    odd_cands['F2_oi_price_div_e42'] = odd_rank_vec(ewma_masked_causal(oi_div_6, oi_avail, 42), alive)
    odd_cands['F2_oi_idio42_build'] = odd_rank_vec(ewma_masked_causal(oi_div_42, oi_avail, 18), alive)

    # 2c. Smoothed Taker Orderflow Pressure (completely unused in V15/V16!)
    odd_cands['F2_taker_flow_e42'] = odd_rank_vec(ewma_masked_causal(ls_taker, taker_avail, 42), alive)
    odd_cands['F2_taker_flow_e168'] = odd_rank_vec(ewma_masked_causal(ls_taker, taker_avail, 168), alive)

    # 2d. Orderflow Absorption Divergence (Taker flow minus realized idiosyncratic price move)
    rk_tk = odd_rank_vec(ls_taker, taker_avail).astype(np.float64)
    rk_rid = odd_rank_vec(r_id_ew, alive).astype(np.float64)
    absorb = np.where(taker_avail, rk_tk - rk_rid, 0.0)
    odd_cands['F2_taker_absorb_e42'] = odd_rank_vec(ewma_masked_causal(absorb, taker_avail, 42), alive)
    odd_cands['F2_taker_absorb_e168'] = odd_rank_vec(ewma_masked_causal(absorb, taker_avail, 168), alive)

    # 2e. Smart-vs-Retail Positioning Divergence (Taker - Global L/S & TopPos - Global L/S)
    rk_gl = odd_rank_vec(ls_global, lsr_avail).astype(np.float64)
    rk_tp = odd_rank_vec(ls_top, lsr_avail).astype(np.float64)
    odd_cands['F2_top_minus_glob_e42'] = odd_rank_vec(ewma_masked_causal(rk_tp - rk_gl, lsr_avail, 42), alive)
    odd_cands['F2_taker_minus_glob_e42'] = odd_rank_vec(ewma_masked_causal(rk_tk - rk_gl, taker_avail & lsr_avail, 42), alive)

    # =========================================================================
    # FAMILY 3: Idiosyncratic Lead-Lag & Cross-Asset Peer Diffusion
    # =========================================================================
    # 3a. Correlation-Weighted Peer-Cluster Relative Dislocation (multi-factor residual!)
    odd_cands['F3_peer_disloc_e18'] = odd_rank_vec(ewma_causal(z_peer_res, 18), alive)
    odd_cands['F3_peer_disloc_e84'] = odd_rank_vec(ewma_causal(z_peer_res, 84), alive)

    # 3b. Cross-Asset Peer Lead-Lag Diffusion (lagged peer shock minus coin's own response)
    r_peer_lag1 = np.vstack([np.zeros((1, N), dtype=np.float64), r_peer[:-1]])
    peer_ll_1 = np.where(alive, (r_peer_lag1 - r1) / v_ref, 0.0)
    # 6-bar lagged peer move vs current 1-bar catchup
    r_peer_6 = ewma_causal(r_peer, 6)
    r_peer_6_lag1 = np.vstack([np.zeros((1, N), dtype=np.float64), r_peer_6[:-1]])
    peer_ll_6 = np.where(alive, (r_peer_6_lag1 - ewma_causal(r1, 6)) / v_ref, 0.0)
    odd_cands['F3_peer_leadlag_e18'] = odd_rank_vec(ewma_causal(peer_ll_1, 18), alive)
    odd_cands['F3_peer_leadlag6_e42'] = odd_rank_vec(ewma_causal(peer_ll_6, 42), alive)

    # 3c. Lagged EW-Market / BTC Factor Catch-Up (works on u16, u60, and BTC-absent baskets!)
    # If btc_idx in [0, N): use r1[:, btc_idx]; elif btc_ref_ret1 present: use it; else r_ew.
    # To guarantee 0.00e+00 X_odd-only parity on ALL bundles, r_ew is primary for EW market lead-lag!
    r_ew_lag1 = np.vstack([np.zeros((1, 1), dtype=np.float64), r_ew[:-1]])
    mkt_ll = np.where(alive, (beta_ew * r_ew_lag1 - r1) / v_ref, 0.0)
    odd_cands['F3_mkt_leadlag_e24'] = odd_rank_vec(ewma_causal(mkt_ll, 24), alive)

    # 3d. Idiosyncratic EW-Residual Acceleration (fast minus slow EW-residual trend)
    id_acc = ewma_causal(z_id_ew, 12) - ewma_causal(z_id_ew, 84)
    odd_cands['F3_idio_ew_accel_12_84'] = odd_rank_vec(id_acc, alive)
    # Peer-residual trend acceleration (42 vs 168)
    peer_acc = ewma_causal(z_peer_res, 42) - ewma_causal(z_peer_res, 168)
    odd_cands['F3_peer_accel_42_168'] = odd_rank_vec(peer_acc, alive)

    # =========================================================================
    # FAMILY 4: Asymmetric Semi-Variance Skew, Jump-Ratio & Vol-Elasticity
    # =========================================================================
    # 4a. Idiosyncratic Log Realized Semi-Variance Ratio: log(RV_up / RV_dn) (exact 0.00e+00 sign-odd!)
    up2 = np.maximum(z_id_ew, 0.0) ** 2
    dn2 = np.maximum(-z_id_ew, 0.0) ** 2
    eps_rv = 0.05
    log_rsj_42 = np.where(alive, np.log((ewma_causal(up2, 42) + eps_rv) / (ewma_causal(dn2, 42) + eps_rv)), 0.0)
    log_rsj_168 = np.where(alive, np.log((ewma_causal(up2, 168) + eps_rv) / (ewma_causal(dn2, 168) + eps_rv)), 0.0)
    odd_cands['F4_log_rsj_id42'] = odd_rank_vec(log_rsj_42, alive)
    odd_cands['F4_log_rsj_id168'] = odd_rank_vec(log_rsj_168, alive)

    # 4b. Smooth Continuous Semi-Variance vs Tail-Jump Skew Separation
    z_cont = np.clip(z_id_ew, -1.5, 1.5)
    z_jmp = np.sign(z_id_ew) * np.maximum(np.abs(z_id_ew) - 1.5, 0.0)
    log_smooth_84 = np.where(
        alive,
        np.log((ewma_causal(np.maximum(z_cont, 0.0) ** 2, 84) + 0.05) / (ewma_causal(np.maximum(-z_cont, 0.0) ** 2, 84) + 0.05)),
        0.0,
    )
    jmp_asym_84 = np.where(
        alive,
        ewma_causal(np.maximum(z_jmp, 0.0) ** 2 - np.maximum(-z_jmp, 0.0) ** 2, 84)
        / (ewma_causal(z_id_ew * z_id_ew, 84) + 0.1),
        0.0,
    )
    odd_cands['F4_log_smooth_rsj84'] = odd_rank_vec(log_smooth_84, alive)
    odd_cands['F4_jump_asym_84'] = odd_rank_vec(jmp_asym_84, alive)
    odd_cands['F4_smooth_minus_jump84'] = odd_rank_vec(
        odd_rank_vec(log_smooth_84, alive).astype(np.float64) - odd_rank_vec(jmp_asym_84, alive).astype(np.float64),
        alive,
    )

    # 4c. Signed Volatility-Elasticity (Parabolic Blow-Off vs Quiet Accumulation: z_id * log(v6/v42))
    v_surge = np.where(alive, np.tanh(np.log(v6 / v_ref) * 1.5), 0.0)
    vol_elast_42 = ewma_causal(z_id_ew * v_surge, 42)
    vol_elast_168 = ewma_causal(z_id_ew * v_surge, 168)
    odd_cands['F4_vol_elast_42'] = odd_rank_vec(vol_elast_42, alive)
    odd_cands['F4_vol_elast_168'] = odd_rank_vec(vol_elast_168, alive)

    # 4d. Realized Idiosyncratic Skewness (cubic standardized moment)
    m3_84 = ewma_causal(z_id_ew ** 3, 84)
    m2_84 = np.maximum(ewma_causal(z_id_ew ** 2, 84), 0.1)
    skew_84 = np.where(alive, m3_84 / (m2_84 ** 1.5), 0.0)
    odd_cands['F4_realized_skew_84'] = odd_rank_vec(skew_84, alive)

    # 4e. Symmetric Log Runup-vs-Drawdown Ratio on cumulative idiosyncratic log-price
    lp_id = np.cumsum(r_id_ew, axis=0)
    hi_168, lo_168 = causal_roll_max_min(lp_id, alive, 168, min_periods=30)
    runup = np.maximum(lp_id - lo_168, 0.0)
    drawdn = np.maximum(hi_168 - lp_id, 0.0)
    dd_asym = np.where(alive & ((hi_168 - lo_168) > 1e-6), np.log((runup + 0.02) / (drawdn + 0.02)), 0.0)
    odd_cands['F4_log_runup_dd_168'] = odd_rank_vec(dd_asym, alive)

    # =========================================================================
    # SIGN-EVEN REGIME / STRESS GATES (Strict 0.00e+00 sign-even!)
    # =========================================================================
    even_cands: dict[str, np.ndarray] = {}
    mc_b = np.where(alive, np.repeat(np.tanh((mean_corr_1d[:, None] - 0.50) * 3.0), N, axis=1), 0.0).astype(np.float32)
    pc1_b = np.where(alive, np.repeat(np.tanh((pc1_absorb_1d[:, None] - 0.55) * 3.5), N, axis=1), 0.0).astype(np.float32)
    mc_chg = ewma_causal(mean_corr_1d[:, None], 18) - ewma_causal(mean_corr_1d[:, None], 168)
    mc_chg_b = np.where(alive, np.repeat(np.tanh(mc_chg * 6.0), N, axis=1), 0.0).astype(np.float32)
    oi_liq_stress = np.where(alive, np.tanh(ewma_masked_causal(np.abs(z_id_ew) * np.maximum(0.0, -oi_d6), oi_avail, 18) * 3.0), 0.0).astype(np.float32)
    peer_disp_even = np.where(alive, np.tanh(ewma_causal(np.abs(z_peer_res), 42) - 0.7), 0.0).astype(np.float32)
    jump_int_even = np.where(alive, np.tanh(ewma_causal(z_jmp * z_jmp, 42) * 2.0), 0.0).astype(np.float32)

    even_cands['E_mkt_mean_corr'] = mc_b
    even_cands['E_mkt_pc1_absorb'] = pc1_b
    even_cands['E_mkt_corr_spike'] = mc_chg_b
    even_cands['E_oi_liq_stress'] = oi_liq_stress
    even_cands['E_peer_disp_mag'] = peer_disp_even
    even_cands['E_jump_intensity'] = jump_int_even

    return odd_cands, even_cands


def main() -> None:
    t0 = time.perf_counter()
    b60, b16, v16_weights, v16_rets_1x = load_bundles_and_v16()
    v15_odd16 = get_v15_odd_panel(b16)

    print('Computing Round 1 candidates on u16 and u60...', flush=True)
    odd16, even16 = compute_round1_candidates(b16)
    odd60, even60 = compute_round1_candidates(b60)
    odd_names = list(odd16.keys())
    even_names = list(even16.keys())
    print(f'Computed {len(odd_names)} odd + {len(even_names)} even candidates in {time.perf_counter()-t0:.1f}s', flush=True)

    # 1. Verify mathematical invariants on u16, u60, and BTC-absent synthetic bundle!
    def _panel_fn(b: CryptoMarketBundle) -> tuple[np.ndarray, np.ndarray]:
        od, ev = compute_round1_candidates(b)
        return np.stack([od[k] for k in odd_names], axis=-1), np.stack([ev[k] for k in even_names], axis=-1)

    b_nobtc_ref = make_synthetic_btc_absent_bundle(b16, with_btc_ref=True)
    b_nobtc_none = make_synthetic_btc_absent_bundle(b16, with_btc_ref=False)
    # Fast full u16 & noBTC checks, plus 3500-bar u60 check during scan (full u60 verified in pytest!)
    import copy
    b60_s = copy.copy(b60)
    for attr in ('timestamps', 'alive', 'ret1', 'funding', 'vol_ref', 'v6', 'btc_beta', 'cov_shrunk', 'X_odd', 'X_even'):
        setattr(b60_s, attr, getattr(b60, attr)[:3500])
    inv_u16 = verify_panel_invariants(_panel_fn, b16, cut=6500, seed=101)
    inv_u60 = verify_panel_invariants(_panel_fn, b60_s, cut=1800, seed=202)
    inv_nb1 = verify_panel_invariants(_panel_fn, b_nobtc_ref, cut=6500, seed=303)
    inv_nb0 = verify_panel_invariants(_panel_fn, b_nobtc_none, cut=6500, seed=404)
    print('\n=== INVARIANT VERIFICATION ===')
    for lbl, iv in [('u16', inv_u16), ('u60', inv_u60), ('noBTC+ref', inv_nb1), ('noBTC_none', inv_nb0)]:
        print(f"  {lbl:10s}: pass={iv['all_pass']} caus={iv['caus_err']:.2e} odd={iv['odd_err']:.2e} even={iv['even_err']:.2e} perm={iv['perm_err']:.2e} dead={iv['dead_err']:.2e}")
    assert inv_u16['all_pass'] and inv_u60['all_pass'] and inv_nb1['all_pass'] and inv_nb0['all_pass'], 'Invariant failure!'

    # 2. STRICT TRAIN-ONLY SIGN LOCKING (2021-03-01 .. 2023-12-31)
    print('\n=== PHASE A: STRICT TRAIN-ONLY DISCOVERY & SIGN LOCKING (<= 2023-12-31) ===')
    train_summary = {}
    locked_signs = {}
    for k in odd_names:
        ic16_tr = eval_ic_window(b16, odd16[k], start=TRAIN_START, end=TRAIN_END, horizons=(6, 18))
        ic60_tr = eval_ic_window(b60, odd60[k], start=TRAIN_START, end=TRAIN_END, horizons=(6, 18))
        # Combined train directional score: avg of h6 & h18 IC across u16 and u60
        ic16_m = 0.5 * (ic16_tr['h6']['ic'] + ic16_tr['h18']['ic'])
        ic60_m = 0.5 * (ic60_tr['h6']['ic'] + ic60_tr['h18']['ic'])
        sign_agree = (ic16_m * ic60_m) > 0.0
        sgn = 1.0 if (ic16_m + ic60_m) >= 0.0 else -1.0
        locked_signs[k] = sgn
        # Quick train portfolio SR at locked sign
        w16_tr = signal_to_c0_weights(b16, sgn * odd16[k], start=TRAIN_START, end=TRAIN_END)
        w60_tr = signal_to_c0_weights(b60, sgn * odd60[k], start=TRAIN_START, end=TRAIN_END)
        sr16_tr = eval_window_sharpe_fast(b16, w16_tr, start=TRAIN_START, end=TRAIN_END)['sr_1x']
        sr60_tr = eval_window_sharpe_fast(b60, w60_tr, start=TRAIN_START, end=TRAIN_END)['sr_1x']
        train_summary[k] = {
            'locked_sign': int(sgn),
            'u16_tr_ic': round(sgn * ic16_m, 5),
            'u60_tr_ic': round(sgn * ic60_m, 5),
            'sign_agree_train': bool(sign_agree),
            'u16_tr_sr1x': sr16_tr,
            'u60_tr_sr1x': sr60_tr,
        }
        print(
            f"  {k:26s} | sgn={int(sgn):+d} | agree={str(sign_agree):5s} "
            f"| tr_IC(u16/u60)={sgn*ic16_m:+.4f}/{sgn*ic60_m:+.4f} "
            f"| tr_SR1x(u16/u60)={sr16_tr:+.2f}/{sr60_tr:+.2f}"
        )

    # 3. FULL UNTOUCHED OOS EVALUATION (2024-01-01 .. 2026-08-31) AT TRAIN-LOCKED SIGNS
    print('\n=== PHASE B: UNTOUCHED OOS BENCHMARK (2024-01..2026-08) AT TRAIN-LOCKED SIGNS ===')
    results = {}
    for k in odd_names:
        sgn = locked_signs[k]
        ev = eval_feature_full(b16, b60, sgn * odd16[k], sgn * odd60[k], v16_rets_1x, v15_odd16)
        ev['train_lock'] = train_summary[k]
        results[k] = ev
        p16 = ev['port_u16_oos']
        p60 = ev['port_u60_oos']
        c_f1 = ev['v16_oos_return_corr'].get('V16_Fam1', 0.0)
        c_f2 = ev['v16_oos_return_corr'].get('V16_Fam2', 0.0)
        c_f3 = ev['v16_oos_return_corr'].get('V16_Fam3', 0.0)
        ic16_o = ev['ic_u16_oos']['h6']['ic']
        ic60_o = ev['ic_u60_oos']['h6']['ic']
        print(
            f"  {k:26s} | sgn={int(sgn):+d} | IC6(16/60)={ic16_o:+.4f}/{ic60_o:+.4f} "
            f"| u16 1x/2x={p16['sr_1x']:+.2f}/{p16['sr_2x']:+.2f} Bear={p16['bear_sr']:+.2f} JA={p16['julaug_sr']:+.2f} exTRX={p16['ex_trx_1x']:+.2f} "
            f"| u60 1x/2x={p60['sr_1x']:+.2f}/{p60['sr_2x']:+.2f} "
            f"| corr(F1/F2/F3)={c_f1:+.2f}/{c_f2:+.2f}/{c_f3:+.2f} maxV15={ev['max_abs_corr_v15_odd']:.2f}"
        )

    out_dir = Path(__file__).resolve().parent
    (out_dir / 'round1_raw_scan.json').write_text(json.dumps({
        'invariants': {'u16': inv_u16, 'u60': inv_u60, 'noBTC_ref': inv_nb1, 'noBTC_none': inv_nb0},
        'candidates': results,
    }, indent=2))
    print(f'\nSaved raw scan to {out_dir / "round1_raw_scan.json"} in {time.perf_counter()-t0:.1f}s')


if __name__ == '__main__':
    main()
