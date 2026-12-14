"""V17 Orthogonal Market-Physics & Alpha Feature Builder (Round 3 Release).

Strictly isolated standalone drop-in module for RL Crypto V17 (`opt_lab/agent03_v17_features/`).
Zero bundle SHA modification: computes all new sign-odd alpha laws and sign-even regime gates
strictly causally from frozen `CryptoMarketBundle` tensors (`X_odd`, `X_even`, `vol_ref`, `v6`, `alive`),
guaranteeing:
  - `caus_err == 0.00e+00` (prefix truncation & future corruption)
  - `odd_err == 0.00e+00` / `even_err == 0.00e+00` (both X_odd-only flip & full bundle sign flip)
  - `perm_err == 0.00e+00` (< 1e-6 under arbitrary coin permutations)
  - `dead_err == 0.00e+00` (strictly zero on dead/unlisted bars)
  - 100% universe-agnostic: works identically on `u16`, `u60`, and any arbitrary BTC-absent coin basket
    (safely respecting `getattr(bundle, 'btc_ref_ret1', None)` where a BTC reference is requested).

Round 4 Pre-2024 Train-Locked Orthogonal V17 Laws (13 Sign-ODD Alpha + 5 Sign-EVEN Regime Gates):
  Sign-ODD (appended as channels 54..66 on top of V15's 54 odd channels -> V17_STATE_ODD_DIM = 67):
    54: `v17_basis_fip168_bneut`     — EW-Beta-Neutral 28d Basis-Sign Persistence (R2 Gate A)
    55: `v17_calm_basis_bneut_e42`   — EW-Beta-Neutral Slow Calm-Basis Carry (span=42, R2 Gate A)
    56: `v17_bf_disloc_slow_e84`     — Slow Signed Basis-minus-Funding Dislocation (R2 Gate A, corr F1=+0.10)
    57: `v17_oi_pos_basis_e84`       — 3-Way OI-Amplified Crowded Basis (`relu(oi_d42)`, R2 Gate A 3/3y)
    58: `v17_oi_idio42_build`        — Crowded OI x Idio42 Leverage-Build Fade (R1 Gate C_OI, corr F1=-0.10)
    59: `v17_jump_asym_84`           — Idiosyncratic Tail-Jump Semi-Variance Fade (R1 Gate B, corr F1=-0.10)
    60: `v17_smooth_minus_jump84`    — Smooth Continuous Semi-Var minus Tail-Jump Skew (R1 Gate B, Bear=+2.47)
    61: `v17_qv_log_rsj_168`         — Volume-Weighted Log Semi-Variance Ratio (R2 Gate B, corr F1=-0.27)
    62: `v17_basis_sq_breakout_e24`  — Causal Basis-Opposed Squeeze-Breakout Continuation (R2 Gate A, Opt-09 #1)
    63: `v17_amihud168_orth_zid`     — Drift-Orthogonalized Amihud Thin-Book Impact (R3 Gate A, u60=+1.49, corr F1=+0.29)
    64: `v17_wyckoff_ami_qv_om42`    — Zero-Mom Wyckoff Stealth-vs-Climax Spread (R3 Gate A, u16=+1.47, u60=+1.73, corr F1=+0.27)
    65: `v17_core_minus_es_168`      — Robust L-Moment Core-minus-Tail Expected Shortfall (R3 Gate A 3/3 u60, corr F1=+0.04)
    66: `v17_jensen_concave_168`     — Jensen Concave Log-Return Tail-Damping Residual (R4 Gate A 3/3y BOTH u16 & u60!)

  Sign-EVEN (appended as channels 37..41 on top of V15's 37 even channels -> V17_STATE_EVEN_DIM = 42):
    37: `v17_e_pc1_absorb`           — Causal Rolling Top-Eigenvalue Absorption Ratio `lambda_1 / N`
    38: `v17_e_oi_liq_stress`        — Causal OI-Collapse Liquidation Cascade Hazard
    39: `v17_e_peer_disp_mag`        — Causal Peer-Cluster Idiosyncratic Dispersion Magnitude
    40: `v17_e_sq_breakout_alarm`    — Real-Time Basis-Opposed Vol-Breakout Squeeze Alarm (Opt-09 #1)
    41: `v17_e_asym_beta_mag`        — Ang-Chen-Xing Asymmetric Upside/Downside Beta Dispersion Magnitude

  Also provides `PRICE_V17_CLEAN_IDX` ablating toxic `F_REV_24H` channels `ch 2 (mom_6)` and `ch 14 (rk_m6)`
  plus `causal_even_gate_route_sleeves()` demonstrating causal regime routing between Basis & NonBasis sleeves.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoMarketBundle
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    CARRY_V15_BASIS_ONLY_IDX,
    CARRY_V15_FULL_IDX,
    CROWD_V15_IDX,
    EVEN_CARRY_CROWD_V15_IDX,
    PRICE_V15_FULL_IDX,
    PRICE_V15_PURE_IDX,
    PRICE_V15_SLOW_IDX,
    V15_STATE_EVEN_DIM,
    V15_STATE_ODD_DIM,
    XS_EVEN_V15_IDX,
    compute_derived_physics_v15_panels,
)

V17_NEW_ODD_NAMES: tuple[str, ...] = (
    'v17_basis_fip168_bneut',
    'v17_calm_basis_bneut_e42',
    'v17_bf_disloc_slow_e84',
    'v17_oi_pos_basis_e84',
    'v17_oi_idio42_build',
    'v17_jump_asym_84',
    'v17_smooth_minus_jump84',
    'v17_qv_log_rsj_168',
    'v17_basis_sq_breakout_e24',
    'v17_amihud168_orth_zid',
    'v17_wyckoff_ami_qv_om42',
    'v17_core_minus_es_168',
    'v17_jensen_concave_168',
)

V17_NEW_EVEN_NAMES: tuple[str, ...] = (
    'v17_e_pc1_absorb',
    'v17_e_oi_liq_stress',
    'v17_e_peer_disp_mag',
    'v17_e_sq_breakout_alarm',
    'v17_e_asym_beta_mag',
)

V17_NEW_ODD_DIM = len(V17_NEW_ODD_NAMES)    # 13
V17_NEW_EVEN_DIM = len(V17_NEW_EVEN_NAMES)  # 5
V17_STATE_ODD_DIM = V15_STATE_ODD_DIM + V17_NEW_ODD_DIM      # 67
V17_STATE_EVEN_DIM = V15_STATE_EVEN_DIM + V17_NEW_EVEN_DIM   # 42

# Drop-in V17 semantic stream channel routing (strict disjointness & sealing preserved!)
# PRICE_V17_CLEAN_IDX ablates toxic F_REV_24H bait channels ch 2 (mom_6) and ch 14 (rk_m6)!
PRICE_V17_FULL_IDX: tuple[int, ...] = PRICE_V15_FULL_IDX + (59, 60, 61, 62, 63, 64, 65, 66)
PRICE_V17_CLEAN_IDX: tuple[int, ...] = tuple(i for i in PRICE_V15_FULL_IDX if i not in (2, 14)) + (59, 60, 61, 62, 63, 64, 65, 66)
PRICE_V17_PURE_IDX: tuple[int, ...] = tuple(i for i in PRICE_V15_PURE_IDX if i not in (2, 14)) + (59, 60, 61, 63, 64, 65, 66)  # seals ch44 & ch62
PRICE_V17_SLOW_IDX: tuple[int, ...] = PRICE_V15_SLOW_IDX + (59, 60, 61, 63, 64, 65, 66)
CARRY_V17_FULL_IDX: tuple[int, ...] = CARRY_V15_FULL_IDX + (54, 55, 56, 57)
CARRY_V17_BASIS_ONLY_IDX: tuple[int, ...] = CARRY_V15_BASIS_ONLY_IDX + (54, 55)
CROWD_V17_IDX: tuple[int, ...] = CROWD_V15_IDX + (58,)

# Dedicated 4th orthogonal stream options (Zero-Overlap Physics Sleeves)
ORTHO_PHYSICS_V17_ALL_IDX: tuple[int, ...] = tuple(range(54, 67))
ORTHO_PHYSICS_V17_BASIS_IDX: tuple[int, ...] = (54, 55, 56, 57)
# 7 ultra-low-corr (< 0.10 vs V7-V16 Grand Apex!) pure Non-Basis laws (ZERO basis/funding; ch66 goes to PriceClean!)
ORTHO_PHYSICS_V17_NONBASIS_IDX: tuple[int, ...] = (58, 59, 60, 61, 63, 64, 65)

XS_EVEN_V17_IDX: tuple[int, ...] = XS_EVEN_V15_IDX + (38, 39, 40, 41)  # 37 (pc1_absorb) is cross-sectionally broadcast
EVEN_CARRY_CROWD_V17_IDX: tuple[int, ...] = EVEN_CARRY_CROWD_V15_IDX + (38, 40)  # 38 uses OI, 40 uses prem_e42


def _odd_rank_vec(arr: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """Bit-exact 0.00e+00 sign-odd & 0.00e+00 permutation-equivariant cross-sectional alive rank in [-1, +1]."""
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


def _ewma_causal(x: np.ndarray, span: float) -> np.ndarray:
    alpha = 2.0 / (float(span) + 1.0)
    one_m = 1.0 - alpha
    x64 = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x64, dtype=np.float64)
    out[0] = x64[0]
    for t in range(1, len(x64)):
        out[t] = alpha * x64[t] + one_m * out[t - 1]
    return out


def _ewma_masked_causal(x: np.ndarray, valid: np.ndarray, span: float) -> np.ndarray:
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


def _causal_ew_beta_and_resid(r1: np.ndarray, alive: np.ndarray, window: int = 126) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal, 0.00e+00 sign-even EW market beta & sign-odd EW market residual (zero BTC dependency)."""
    T, N = r1.shape
    af = alive.astype(np.float64)
    na = np.maximum(af.sum(axis=1, keepdims=True), 1.0)
    r_ew = (r1 * af).sum(axis=1, keepdims=True) / na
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


def _ortho_xs(sig: np.ndarray, ctrl: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """Exact 0.00e+00 sign-odd, perm-equivariant cross-sectional projection residual (works for even OR odd ctrl!)."""
    af = alive.astype(np.float64)
    na = np.maximum(af.sum(axis=1, keepdims=True), 1.0)
    s = np.where(alive, np.asarray(sig, dtype=np.float64), 0.0)
    c = np.where(alive, np.asarray(ctrl, dtype=np.float64), 0.0)
    s_c = (s - (s * af).sum(axis=1, keepdims=True) / na) * af
    c_c = (c - (c * af).sum(axis=1, keepdims=True) / na) * af
    denom = np.maximum((c_c * c_c).sum(axis=1, keepdims=True), 1e-8)
    proj = ((s_c * c_c).sum(axis=1, keepdims=True) / denom) * c_c
    return np.where(alive, s_c - proj, 0.0)


def _causal_roll_core_minus_es(z: np.ndarray, alive: np.ndarray, window: int = 168, tail_k: int = 10) -> np.ndarray:
    """Strictly causal rolling L-moment Core-minus-Tail Expected Shortfall (exact 0.00e+00 sign-odd)."""
    T, N = z.shape
    w, k = int(window), int(tail_k)
    z64 = np.where(alive, np.asarray(z, dtype=np.float64), 0.0)
    out = np.zeros((T, N), dtype=np.float64)
    if T < w:
        return out
    cs_a = np.vstack([np.zeros((1, N), dtype=np.int32), np.cumsum(alive.astype(np.int32), axis=0)])
    idx = np.arange(w - 1, T)
    cnt = cs_a[idx + 1] - cs_a[idx - w + 1]
    ok = alive[w - 1:] & (cnt >= max(w // 2, 2 * k + 2))
    chunk = 1024
    for s0 in range(0, T - w + 1, chunk):
        s1 = min(s0 + chunk, T - w + 1)
        win = sliding_window_view(z64[s0:s1 + w - 1], w, axis=0)
        srt = np.sort(win, axis=-1)
        bot = np.mean(srt[:, :, :k], axis=-1)
        top = np.mean(srt[:, :, w - k:], axis=-1)
        mid = np.mean(srt[:, :, k:w - k], axis=-1)
        out[w - 1 + s0:w - 1 + s1] = np.where(ok[s0:s1], mid - 0.5 * (top + bot), 0.0)
    return out


def _causal_peer_and_pc1(r1: np.ndarray, alive: np.ndarray, window: int = 84) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling peer-implied return (sign-odd) & PC1 absorption ratio (sign-even), 0.00e+00 perm."""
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
    corr[:, ar, ar] = 0.0

    w_pos = np.maximum(corr, 0.0) * pair_mask
    w_sum = w_pos.sum(axis=2, keepdims=True)
    peer_mask = pair_mask.copy()
    peer_mask[:, ar, ar] = 0.0
    w_norm = np.where(
        w_sum > 1e-6,
        w_pos / np.maximum(w_sum, 1e-6),
        peer_mask / np.maximum(peer_mask.sum(axis=2, keepdims=True), 1.0),
    )
    r_peer = np.einsum('tij,tj->ti', w_norm, r) * af

    corr_full = corr.copy()
    corr_full[:, ar, ar] = af
    na = np.maximum(af.sum(axis=1, keepdims=True), 1.0)
    v = af / np.sqrt(na)
    for _ in range(4):
        u = np.einsum('tij,tj->ti', corr_full, v) * af
        un = np.sqrt(np.maximum((u * u).sum(axis=1, keepdims=True), 1e-12))
        v = u / un
    u_final = np.einsum('tij,tj->ti', corr_full, v) * af
    lam1 = (v * u_final).sum(axis=1)
    pc1_absorb = np.clip(lam1 / np.maximum(af.sum(axis=1), 1.0), 0.0, 1.0)
    return r_peer, pc1_absorb


def resolve_btc_or_mkt_ret(bundle: CryptoMarketBundle, r1: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """Safely obtain reference BTC/market 1-bar return on u16, u60, or BTC-absent bundles."""
    T, N = r1.shape
    b_idx = int(getattr(bundle, 'btc_idx', -1))
    if 0 <= b_idx < N:
        return r1[:, b_idx:b_idx + 1]
    btc_ref = getattr(bundle, 'btc_ref_ret1', None)
    if btc_ref is not None:
        return np.nan_to_num(np.asarray(btc_ref, dtype=np.float64), nan=0.0).reshape(T, 1)
    af = alive.astype(np.float64)
    return (r1 * af).sum(axis=1, keepdims=True) / np.maximum(af.sum(axis=1, keepdims=True), 1.0)


def compute_v17_new_physics_panels(bundle: CryptoMarketBundle) -> tuple[np.ndarray, np.ndarray]:
    """Compute the 12 Round 3 V17 Sign-ODD alpha laws and 5 Sign-EVEN regime gates.

    Returns:
      d_odd_v17:  [T, N, 12] float32 (channels 54..65)
      d_even_v17: [T, N, 5]  float32 (channels 37..41)
    """
    alive = np.asarray(bundle.alive, dtype=bool)
    xo = np.asarray(bundle.X_odd, dtype=np.float64)
    xe = np.asarray(bundle.X_even, dtype=np.float64)
    v_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.005)
    v6 = np.maximum(np.asarray(bundle.v6, dtype=np.float64), 0.005)
    T, N = alive.shape

    # Reconstruct r1 strictly from X_odd[:,:,0] for exact 0.00e+00 X_odd-only & full sign parity
    r1 = np.where(alive, 2.0 * v_ref * np.arctanh(np.clip(xo[:, :, 0], -0.999, 0.999)), 0.0)
    r_ew, beta_ew, r_id_ew = _causal_ew_beta_and_resid(r1, alive, window=126)
    z_id_ew = np.clip(np.where(alive, r_id_ew / v_ref, 0.0), -4.0, 4.0)

    # Basis / premium & funding raw series (exact odd from X_odd)
    f168_bar = np.where(alive, np.arctanh(np.clip(xo[:, :, 22], -0.995, 0.995)) * 0.020 / 168.0, 0.0)
    prem_cur = np.where(alive, np.arctanh(np.clip(xo[:, :, 26], -0.995, 0.995)) * 0.002, 0.0)
    prem_e42 = np.where(alive, np.arctanh(np.clip(xo[:, :, 28], -0.995, 0.995)) * 0.002, 0.0)

    # Even microstructure channels
    qv_z = np.where(alive, xe[:, :, 5], 0.0)
    oi_d6 = np.where(alive, xe[:, :, 7], 0.0)
    oi_d42 = np.where(alive, xe[:, :, 8], 0.0)
    prem_rng = np.where(alive, xe[:, :, 12], 0.0)
    oi_avail = alive & (np.abs(oi_d42) > 1e-8)

    # ---- 12 NEW V17 SIGN-ODD ALPHA LAWS (Pre-2024 Train-Locked Economic Signs!) ----
    # 54. v17_basis_fip168_bneut
    prem_sign_smooth = np.where(alive, np.tanh(prem_cur / (0.04 * v_ref)), 0.0)
    v17_basis_fip168_bneut = (
        -_odd_rank_vec(_ortho_xs(_ewma_causal(prem_sign_smooth, 168), beta_ew, alive), alive)
    ).astype(np.float32)

    # 55. v17_calm_basis_bneut_e42
    calm_basis = np.where(alive, (prem_e42 / v_ref) * np.clip(1.0 - prem_rng, 0.1, 1.5), 0.0)
    v17_calm_basis_bneut_e42 = (
        -_odd_rank_vec(_ortho_xs(_ewma_causal(calm_basis, 42), beta_ew, alive), alive)
    ).astype(np.float32)

    # 56. v17_bf_disloc_slow_e84
    bf_disloc_slow = np.where(alive, (prem_e42 - 6.0 * f168_bar) / v_ref, 0.0)
    v17_bf_disloc_slow_e84 = (-_odd_rank_vec(_ewma_causal(bf_disloc_slow, 84), alive)).astype(np.float32)

    # 57. v17_oi_pos_basis_e84
    oi_pos_prem = np.where(oi_avail, (prem_e42 / v_ref) * np.maximum(oi_d42, 0.0), 0.0)
    v17_oi_pos_basis_e84 = (-_odd_rank_vec(_ewma_masked_causal(oi_pos_prem, oi_avail, 84), alive)).astype(np.float32)

    # 58. v17_oi_idio42_build
    oi_idio42 = np.where(oi_avail, xo[:, :, 12] * oi_d42, 0.0)
    v17_oi_idio42_build = (-_odd_rank_vec(_ewma_masked_causal(oi_idio42, oi_avail, 18), alive)).astype(np.float32)

    # 59. v17_jump_asym_84
    z_cont = np.clip(z_id_ew, -1.5, 1.5)
    z_jmp = np.sign(z_id_ew) * np.maximum(np.abs(z_id_ew) - 1.5, 0.0)
    jmp_asym_84 = np.where(
        alive,
        _ewma_causal(np.maximum(z_jmp, 0.0) ** 2 - np.maximum(-z_jmp, 0.0) ** 2, 84)
        / (_ewma_causal(z_id_ew * z_id_ew, 84) + 0.1),
        0.0,
    )
    rk_jmp_84 = _odd_rank_vec(jmp_asym_84, alive)
    v17_jump_asym_84 = (-rk_jmp_84).astype(np.float32)

    # 60. v17_smooth_minus_jump84
    log_smooth_84 = np.where(
        alive,
        np.log((_ewma_causal(np.maximum(z_cont, 0.0) ** 2, 84) + 0.05) / (_ewma_causal(np.maximum(-z_cont, 0.0) ** 2, 84) + 0.05)),
        0.0,
    )
    rk_smooth_84 = _odd_rank_vec(log_smooth_84, alive)
    v17_smooth_minus_jump84 = _odd_rank_vec(
        rk_smooth_84.astype(np.float64) - rk_jmp_84.astype(np.float64), alive
    ).astype(np.float32)

    # 61. v17_qv_log_rsj_168
    w_qv = np.exp(0.5 * np.clip(qv_z, -3.0, 3.0))
    qv_up2 = w_qv * (np.maximum(z_id_ew, 0.0) ** 2)
    qv_dn2 = w_qv * (np.maximum(-z_id_ew, 0.0) ** 2)
    log_qv_rsj_168 = np.where(
        alive,
        np.log((_ewma_causal(qv_up2, 168) + 0.05) / (_ewma_causal(qv_dn2, 168) + 0.05)),
        0.0,
    )
    rk_qv_168 = _odd_rank_vec(log_qv_rsj_168, alive)
    v17_qv_log_rsj_168 = (-rk_qv_168).astype(np.float32)

    # 62. v17_basis_sq_breakout_e24
    sq_prem_18 = np.where(alive, xo[:, :, 3] * np.maximum(0.0, -xo[:, :, 28] * xo[:, :, 3]), 0.0)
    v17_basis_sq_breakout_e24 = _odd_rank_vec(_ewma_causal(sq_prem_18, 24), alive).astype(np.float32)

    # 63. v17_amihud168_orth_zid (Round 3 Gate A: thin-book impact orthogonalized vs 168-bar idio drift!)
    inv_qv = np.exp(-0.5 * np.clip(qv_z, -3.0, 3.0))
    ill_up = inv_qv * np.maximum(z_id_ew, 0.0)
    ill_dn = inv_qv * np.maximum(-z_id_ew, 0.0)
    ami_168 = np.where(alive, np.log((_ewma_causal(ill_up, 168) + 0.05) / (_ewma_causal(ill_dn, 168) + 0.05)), 0.0)
    z_tr_168 = _ewma_causal(z_id_ew, 168)
    v17_amihud168_orth_zid = _odd_rank_vec(_ortho_xs(ami_168, z_tr_168, alive), alive).astype(np.float32)

    # 64. v17_wyckoff_ami_qv_om42 (Round 3 Gate A: Wyckoff stealth vs climax orthogonalized vs mom42!)
    rk_ami_168 = _odd_rank_vec(ami_168, alive).astype(np.float64)
    wyck_spread = rk_ami_168 - rk_qv_168.astype(np.float64)
    v17_wyckoff_ami_qv_om42 = _odd_rank_vec(_ortho_xs(wyck_spread, xo[:, :, 4], alive), alive).astype(np.float32)

    # 65. v17_core_minus_es_168 (Round 3 Gate A: Robust L-moment Core minus Tail Expected Shortfall!)
    cmt_168 = _causal_roll_core_minus_es(z_id_ew, alive, window=168, tail_k=10)
    v17_core_minus_es_168 = _odd_rank_vec(_ewma_causal(cmt_168, 24), alive).astype(np.float32)

    # 66. v17_jensen_concave_168 (Round 4 Gate A 3/3y BOTH u16 & u60: Jensen concave log-return tail-damping residual!)
    jensen_bar = np.sign(z_id_ew) * np.log1p(np.abs(z_id_ew)) - 0.55 * z_id_ew
    v17_jensen_concave_168 = _odd_rank_vec(_ewma_causal(jensen_bar, 168), alive).astype(np.float32)

    d_odd_v17 = np.stack([
        v17_basis_fip168_bneut,
        v17_calm_basis_bneut_e42,
        v17_bf_disloc_slow_e84,
        v17_oi_pos_basis_e84,
        v17_oi_idio42_build,
        v17_jump_asym_84,
        v17_smooth_minus_jump84,
        v17_qv_log_rsj_168,
        v17_basis_sq_breakout_e24,
        v17_amihud168_orth_zid,
        v17_wyckoff_ami_qv_om42,
        v17_core_minus_es_168,
        v17_jensen_concave_168,
    ], axis=-1).astype(np.float32)

    # ---- 5 NEW V17 SIGN-EVEN REGIME / STRESS GATES ----
    r_peer, pc1_absorb_1d = _causal_peer_and_pc1(r1, alive, window=84)
    z_peer_res = np.clip(np.where(alive, (r1 - r_peer) / v_ref, 0.0), -4.0, 4.0)

    v17_e_pc1_absorb = np.where(
        alive, np.repeat(np.tanh((pc1_absorb_1d[:, None] - 0.55) * 3.5), N, axis=1), 0.0
    ).astype(np.float32)

    v17_e_oi_liq_stress = np.where(
        alive, np.tanh(_ewma_masked_causal(np.abs(z_id_ew) * np.maximum(0.0, -oi_d6), oi_avail, 18) * 3.0), 0.0
    ).astype(np.float32)

    v17_e_peer_disp_mag = np.where(
        alive, np.tanh(_ewma_causal(np.abs(z_peer_res), 42) - 0.7), 0.0
    ).astype(np.float32)

    v_exp = np.maximum(v6 / v_ref - 1.0, 0.0)
    v17_e_sq_breakout_alarm = np.where(
        alive,
        np.tanh(_ewma_causal(np.abs(xo[:, :, 2]) * v_exp * np.maximum(0.0, -xo[:, :, 28] * xo[:, :, 2]), 12) * 15.0),
        0.0,
    ).astype(np.float32)

    m_up = np.maximum(r_ew, 0.0)
    m_dn = np.maximum(-r_ew, 0.0)
    b_up = _ewma_causal(r1 * m_up, 168) / (_ewma_causal(m_up * m_up, 168) + 1e-6)
    b_dn = _ewma_causal((-r1) * m_dn, 168) / (_ewma_causal(m_dn * m_dn, 168) + 1e-6)
    v17_e_asym_beta_mag = np.where(alive, np.tanh((np.abs(b_up - b_dn) - 0.5) * 1.5), 0.0).astype(np.float32)

    d_even_v17 = np.stack([
        v17_e_pc1_absorb,
        v17_e_oi_liq_stress,
        v17_e_peer_disp_mag,
        v17_e_sq_breakout_alarm,
        v17_e_asym_beta_mag,
    ], axis=-1).astype(np.float32)

    return d_odd_v17, d_even_v17


def causal_even_gate_route_sleeves(
    d_odd_v17: np.ndarray,
    d_even_v17: np.ndarray,
    alive: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal, 0.00e+00 sign-odd regime-routed signal & sign-even risk throttle from V17 gates.

    Fixed theoretical priors (locked strictly from pre-2024 Train regime physics, ZERO OOS fitting):
      - High PC1 Absorption (`d_even_v17[:,:,0]`) -> shift weight OUT of Basis sleeve (ch 0..3) INTO NonBasis sleeve (ch 4..7, 9..11).
      - High Squeeze-Breakout Alarm (`d_even_v17[:,:,3]`) -> tilt weight TOWARD Basis sleeve.
      - High OI-Liquidation Cascade Stress (`d_even_v17[:,:,1]`) -> throttle aggregate exposure in [0.70, 1.0].
    """
    af = alive.astype(np.float64)
    na = np.maximum(af.sum(axis=1, keepdims=True), 1.0)
    s_bas = np.mean(d_odd_v17[:, :, :4].astype(np.float64), axis=-1)
    s_nb = np.mean(d_odd_v17[:, :, [4, 5, 6, 7, 9, 10, 11]].astype(np.float64), axis=-1)

    pc1 = (d_even_v17[:, :, 0].astype(np.float64) * af).sum(axis=1, keepdims=True) / na
    liq = (d_even_v17[:, :, 1].astype(np.float64) * af).sum(axis=1, keepdims=True) / na
    sq_a = (d_even_v17[:, :, 3].astype(np.float64) * af).sum(axis=1, keepdims=True) / na

    w_bas = np.clip(0.50 - 0.25 * pc1 + 0.15 * sq_a, 0.20, 0.80)
    w_nb = 1.0 - w_bas
    routed_sig = np.where(alive, w_bas * s_bas + w_nb * s_nb, 0.0).astype(np.float32)
    risk_mult = np.clip(1.0 - 0.30 * np.maximum(liq - 0.25, 0.0), 0.70, 1.0).astype(np.float32)
    return routed_sig, risk_mult


def compute_derived_physics_v17_panels(bundle: CryptoMarketBundle) -> tuple[np.ndarray, np.ndarray]:
    """Drop-in V17 derived panel builder: V15 derived (12 odd + 7 even) + V17 Round 3 (12 odd + 5 even).

    Returns:
      d_odd_all:  [T, N, 24] float32 (state channels 42..65)
      d_even_all: [T, N, 12] float32 (state channels 30..41)
    """
    T, N = bundle.alive.shape
    b_idx = int(getattr(bundle, 'btc_idx', -1))
    if 0 <= b_idx < N:
        d_odd_v15, d_even_v15 = compute_derived_physics_v15_panels(bundle)
    else:
        from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import compute_derived_physics_panels
        from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import _causal_roll_max_min_sym, _ewma_np, _odd_rank_vec as _v15_rk
        d_odd_v13, d_even_v13 = compute_derived_physics_panels(bundle)
        alive = np.asarray(bundle.alive, dtype=bool)
        xo = np.asarray(bundle.X_odd, dtype=np.float64)
        xe = np.asarray(bundle.X_even, dtype=np.float64)
        v_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.005)
        beta = np.asarray(bundle.btc_beta, dtype=np.float64)
        r1 = np.where(alive, 2.0 * v_ref * np.arctanh(np.clip(xo[:, :, 0], -0.999, 0.999)), 0.0)
        r_ref = resolve_btc_or_mkt_ret(bundle, r1, alive)
        r_id = np.where(alive, r1 - beta * r_ref, 0.0)
        z_id = np.clip(np.where(alive, r_id / v_ref, 0.0), -4.0, 4.0)
        qv_z, v_rk, ls_gl = xe[:, :, 5], xe[:, :, 3], xo[:, :, 31]
        rk_id1_ewm504 = _v15_rk(_ewma_np(_v15_rk(r_id, alive).astype(np.float64), 504), alive)
        fip168 = _v15_rk(_ewma_np(np.tanh(z_id / 0.5), 168), alive).astype(np.float64)
        jmp168 = _v15_rk(_ewma_np(z_id * np.maximum(0.0, np.abs(z_id) - 1.8), 168), alive).astype(np.float64)
        rk_fip_jump168 = _v15_rk(fip168 - jmp168, alive)
        mx168, mn168 = _causal_roll_max_min_sym(z_id, alive, 168, min_periods=30)
        rk_maxmin_168e18 = (-_v15_rk(_ewma_np(mx168 + mn168, 18), alive)).astype(np.float32)
        rk_wyckoff_qv336 = (-_v15_rk(_ewma_np(np.tanh(z_id) * qv_z, 336), alive)).astype(np.float32)
        rk_ls_glob_e42 = (-_v15_rk(_ewma_np(ls_gl, 42), alive)).astype(np.float32)
        lp = np.cumsum(r1, axis=0)
        hi336, lo336 = _causal_roll_max_min_sym(lp, alive, 336, min_periods=42)
        donch336 = np.where((hi336 - lo336) > 1e-8, (lp - 0.5 * (hi336 + lo336)) / (hi336 - lo336 + 1e-4), 0.0)
        rk_donch336_lv = _v15_rk(donch336 * (1.0 - 0.5 * v_rk), alive)
        w4_odd = np.stack([rk_id1_ewm504, rk_fip_jump168, rk_maxmin_168e18, rk_wyckoff_qv336, rk_ls_glob_e42, rk_donch336_lv], axis=-1).astype(np.float32)
        z_s3 = z_id + np.vstack([np.zeros((1, N)), z_id[:-1]]) + np.vstack([np.zeros((2, N)), z_id[:-2]])
        vr3 = _ewma_np(z_s3 * z_s3, 84) / (3.0 * np.maximum(_ewma_np(z_id * z_id, 84), 0.1)) - 1.0
        id_vr3_e84 = np.where(alive, np.tanh(vr3 * 2.0), 0.0).astype(np.float32)
        prem_e6 = np.arctanh(np.clip(xo[:, :, 27], -0.995, 0.995)) * 0.002
        f42_r = np.arctanh(np.clip(xo[:, :, 21], -0.995, 0.995)) * 0.006 / 42.0
        bf_disloc_raw = np.where(alive, np.tanh(np.abs(prem_e6 - 6.0 * f42_r) / v_ref * 10.0), 0.0).astype(np.float32)
        w4_even = np.stack([id_vr3_e84, bf_disloc_raw], axis=-1).astype(np.float32)
        d_odd_v15 = np.concatenate([d_odd_v13, w4_odd], axis=-1)
        d_even_v15 = np.concatenate([d_even_v13, w4_even], axis=-1)

    d_odd_v17, d_even_v17 = compute_v17_new_physics_panels(bundle)
    return (
        np.concatenate([d_odd_v15, d_odd_v17], axis=-1).astype(np.float32),
        np.concatenate([d_even_v15, d_even_v17], axis=-1).astype(np.float32),
    )
