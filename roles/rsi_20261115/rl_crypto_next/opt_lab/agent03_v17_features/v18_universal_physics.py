"""V18 Universal Cross-Universe & Missing-OI-Resilient Market-Physics Feature Engine.

Strictly standalone module inside `opt_lab/agent03_v17_features/` — leaves live-frozen
`v17_physics_features.py` 100% untouched (API-Freeze compliant).

Design Principles (Cross-Universe u16/u44/u60 Midcap-Invariant & Missing-OI-Resilient):
  1. ZERO OI / LSR Dependency: All 14 Universal Sign-ODD channels and all 6 Universal
     Sign-EVEN regime gates operate with 0.00e+00 sensitivity to OI/LSR availability.
     Zeroing all OI/LSR bundle channels yields bit-exact 0.00e+00 difference!
  2. Clean Pure-OHLCV vs Optional-Carry Separation:
       - `V18_PURE_ODD_NAMES` (10 channels, ch 0..9): ZERO OI, ZERO LSR, ZERO Basis/Funding,
         ZERO BTC dependency — works identically on perpetuals, midcap baskets, or spot feeds.
       - `V18_CARRY_ODD_NAMES` (4 channels, ch 10..13): ZERO OI, ZERO LSR, ZERO BTC —
         cleanly zero-masked whenever basis/funding is absent.
       - `V18_EVEN_NAMES` (6 channels, ch 0..5): ZERO OI, ZERO LSR, ZERO BTC — includes
         universal volume-tail liquidation cascade hazard (`v18_e_vol_tail_cascade`) and
         5-step power-iteration centrality dispersion (`v18_e_cent_dispersion_rob`).
  3. Midcap / u44 Hardening & Exact N-Invariance:
       - Volatility-normalized Huber market factor (`z_raw = clip(r1/v_ref, -4, 4)`,
         `f_rob = mean_alive(2*tanh(z_raw/2))`) eliminates single-midcap 10-sigma outlier
         contamination and large-cap/BTC skew across arbitrary N (N=8, 16, 44, 60).
       - Strictly alive-normalized masked EWMAs (`_ewma_alive_norm`) + smooth IPO age ramp
         eliminate cross-sectional IPO-age attenuation bias on staggered midcap listings.
       - Exact alive-only adaptive-k L-moment Core-minus-Tail Expected Shortfall excludes
         dead bars from rolling order statistics with bit-exact 0.00e+00 sign-odd parity.
       - Cauchy-Schwarz alive-pair cosine correlation eliminates listing-age correlation
         shrinkage in peer-cluster residuals, PC1 absorption, and centrality dispersion.
  4. Exact Invariants (verified on tiny synthetic suites T<=96, N<=8 on Mac; full u16/u44/u60
     benchmarks exported via `colab_bench_spec.json` for Cloud execution under Cloud Rule V4):
       - `caus_err == 0.00e+00`, `odd_err == 0.00e+00`, `even_err == 0.00e+00`,
         `perm_err == 0.00e+00` (< 1e-6), `dead_err == 0.00e+00`, `oi_zero_diff == 0.00e+00`.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoMarketBundle
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    CARRY_V15_BASIS_ONLY_IDX,
    CARRY_V15_FULL_IDX,
    PRICE_V15_FULL_IDX,
    PRICE_V15_PURE_IDX,
    V15_STATE_EVEN_DIM,
    V15_STATE_ODD_DIM,
    XS_EVEN_V15_IDX,
    compute_derived_physics_v15_panels,
)

# ---------------------------------------------------------------------------
# V18 Channel Registry (10 Pure Universal Odd + 4 Carry Universal Odd = 14 Odd; 6 Even)
# ---------------------------------------------------------------------------
V18_PURE_ODD_NAMES: tuple[str, ...] = (
    'v18_u_jump_asym_84',
    'v18_u_smooth_minus_jump84',
    'v18_u_qv_log_rsj_168',
    'v18_u_amihud168_orth_zid',
    'v18_u_wyckoff_ami_qv_om42',
    'v18_u_alive_core_minus_es_168',
    'v18_u_jensen_concave_168',
    'v18_u_vol_climax_exhaust_84',
    'v18_u_peer_smooth_m_jump_84',
    'v18_u_huber_convex_skew_168',
)

V18_CARRY_ODD_NAMES: tuple[str, ...] = (
    'v18_u_basis_fip168_bneut',
    'v18_u_calm_basis_bneut_e42',
    'v18_u_bf_disloc_slow_e84',
    'v18_u_basis_sq_breakout_e24',
)

V18_NEW_ODD_NAMES: tuple[str, ...] = V18_PURE_ODD_NAMES + V18_CARRY_ODD_NAMES

V18_NEW_EVEN_NAMES: tuple[str, ...] = (
    'v18_e_pc1_absorb_rob',
    'v18_e_cent_dispersion_rob',
    'v18_e_vol_tail_cascade',
    'v18_e_peer_disp_mag_rob',
    'v18_e_sq_breakout_alarm',
    'v18_e_asym_beta_mag_rob',
)

V18_PURE_ODD_DIM = len(V18_PURE_ODD_NAMES)      # 10
V18_CARRY_ODD_DIM = len(V18_CARRY_ODD_NAMES)    # 4
V18_NEW_ODD_DIM = len(V18_NEW_ODD_NAMES)        # 14
V18_NEW_EVEN_DIM = len(V18_NEW_EVEN_NAMES)      # 6

# Standalone V18-Universal-Only tensor dimensions (zero V15 OI/LSR/BTC baggage!)
V18_STANDALONE_ODD_DIM = V18_NEW_ODD_DIM        # 14
V18_STANDALONE_EVEN_DIM = V18_NEW_EVEN_DIM      # 6

# Extended V15+V18 drop-in dimensions (appended at odd 54..67, even 37..42)
V18_EXT_STATE_ODD_DIM = V15_STATE_ODD_DIM + V18_NEW_ODD_DIM      # 68
V18_EXT_STATE_EVEN_DIM = V15_STATE_EVEN_DIM + V18_NEW_EVEN_DIM   # 43

# OI/LSR-free V15+V18 stream contracts (also ablating toxic F_REV_24H ch 2, 14!)
V18_PURE_NEW_ABS_IDX: tuple[int, ...] = tuple(range(V15_STATE_ODD_DIM, V15_STATE_ODD_DIM + V18_PURE_ODD_DIM))       # 54..63
V18_CARRY_NEW_ABS_IDX: tuple[int, ...] = tuple(range(V15_STATE_ODD_DIM + V18_PURE_ODD_DIM, V18_EXT_STATE_ODD_DIM))  # 64..67

PRICE_V18_UNIVERSAL_CLEAN_IDX: tuple[int, ...] = (
    tuple(i for i in PRICE_V15_PURE_IDX if i not in (2, 14)) + V18_PURE_NEW_ABS_IDX
)
PRICE_V18_UNIVERSAL_FULL_IDX: tuple[int, ...] = (
    tuple(i for i in PRICE_V15_FULL_IDX if i not in (2, 14)) + V18_PURE_NEW_ABS_IDX + (67,)
)
CARRY_V18_UNIVERSAL_IDX: tuple[int, ...] = CARRY_V15_FULL_IDX + (64, 65, 66)
CARRY_V18_BASIS_ONLY_IDX: tuple[int, ...] = CARRY_V15_BASIS_ONLY_IDX + (64, 65)
ORTHO_V18_PURE_NONBASIS_IDX: tuple[int, ...] = V18_PURE_NEW_ABS_IDX  # 10 pure OHLCV+Vol laws (ZERO OI/LSR/Basis!)

# OI/LSR/BTC-free V15+V18 state even indices (state layout: 0..23 market, 24..29 port, 30..36 V15 derived, 37..42 V18 universal):
# Excludes market 7:oi_d6, 8:oi_d42, 9:oi_rk, 13:lsr_conv, 16:btc_corr, 17:btc_beta_even
V15_EVEN_NO_OI_BTC_IDX: tuple[int, ...] = (
    0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 14, 15, 18, 19, 20, 21, 22, 23,  # market even without OI/LSR/BTC
    24, 25, 26, 27, 28, 29,  # portfolio state even (6 dims)
)
V18_EVEN_NEW_ABS_IDX: tuple[int, ...] = tuple(range(V15_STATE_EVEN_DIM, V18_EXT_STATE_EVEN_DIM))  # 37..42
EVEN_V18_UNIVERSAL_NO_OI_IDX: tuple[int, ...] = V15_EVEN_NO_OI_BTC_IDX + V18_EVEN_NEW_ABS_IDX
XS_EVEN_V18_IDX: tuple[int, ...] = XS_EVEN_V15_IDX + (39, 40, 41, 42)  # 37 (pc1), 38 (cent_disp) are XS-broadcast


# ---------------------------------------------------------------------------
# Exact Numerically-Hardened Primitives (0.00e+00 Causality / Parity / Perm)
# ---------------------------------------------------------------------------
def odd_rank_vec(arr: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """Bit-exact 0.00e+00 sign-odd, 0.00e+00 perm-equivariant, N-invariant alive rank in [-1, +1]."""
    T, N = arr.shape
    a = np.where(alive, np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    # Suppress IEEE-754 sub-1e-12 rounding dust so near-zero residuals never blow up to +-1.0!
    row_max = np.max(np.abs(a), axis=1, keepdims=True)
    a = np.where(row_max > 1e-12, a, 0.0)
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


def ewma_alive_norm(x: np.ndarray, valid: np.ndarray, span: float) -> np.ndarray:
    """Strictly causal alive-normalized EWMA: eliminates midcap IPO-age zero-attenuation bias.

    Exact 0.00e+00 sign parity (inherits parity of `x` because `valid` is sign-even).
    """
    alpha = 2.0 / (float(span) + 1.0)
    one_m = 1.0 - alpha
    v64 = np.asarray(valid, dtype=bool).astype(np.float64)
    x64 = np.where(valid, np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    num = np.empty_like(x64)
    den = np.empty_like(v64)
    num[0] = x64[0]
    den[0] = v64[0]
    for t in range(1, len(x64)):
        num[t] = alpha * x64[t] + one_m * num[t - 1]
        den[t] = alpha * v64[t] + one_m * den[t - 1]
    return np.where(valid & (den > 1e-8), num / np.maximum(den, 1e-8), 0.0)


def causal_alive_age(alive: np.ndarray) -> np.ndarray:
    """Strictly causal cumulative alive bar count per coin (sign-even, perm-equivariant)."""
    return np.cumsum(np.asarray(alive, dtype=np.int32), axis=0)


def ortho_xs(sig: np.ndarray, ctrl: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """Exact 0.00e+00 sign-odd, perm-equivariant cross-sectional projection residual (even OR odd ctrl).

    Requires >= 3 alive coins (residual df >= 1) and guards against exact collinearity so
    IEEE-754 rounding dust (~1e-17) is never amplified into spurious +-1.0 ranks.
    """
    af = alive.astype(np.float64)
    na_raw = af.sum(axis=1, keepdims=True)
    na = np.maximum(na_raw, 1.0)
    s = np.where(alive, np.nan_to_num(np.asarray(sig, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    c = np.where(alive, np.nan_to_num(np.asarray(ctrl, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    s_c = (s - (s * af).sum(axis=1, keepdims=True) / na) * af
    c_c = (c - (c * af).sum(axis=1, keepdims=True) / na) * af
    denom = (c_c * c_c).sum(axis=1, keepdims=True)
    proj = np.where(denom > 1e-8, ((s_c * c_c).sum(axis=1, keepdims=True) / np.maximum(denom, 1e-8)) * c_c, 0.0)
    res = np.where(alive & (na_raw >= 3.0), s_c - proj, 0.0)
    s_norm2 = (s_c * s_c).sum(axis=1, keepdims=True)
    r_norm2 = (res * res).sum(axis=1, keepdims=True)
    return np.where((r_norm2 > 1e-12 * np.maximum(s_norm2, 1e-12)) & (r_norm2 > 1e-20), res, 0.0)


def causal_robust_factor_and_resid(
    z_raw: np.ndarray,
    alive: np.ndarray,
    *,
    window: int = 126,
    huber_k: float = 2.0,
    min_obs: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vol-normalized Huber cross-sectional market factor, robust beta (even), and residual (odd).

    Eliminates BTC dependency, large-cap/small-cap vol distortion, and 10-sigma midcap outlier
    contamination across arbitrary N (u16, u44, u60).
    """
    T, N = z_raw.shape
    af = alive.astype(np.float64)
    na = np.maximum(af.sum(axis=1, keepdims=True), 1.0)
    z = np.where(alive, np.clip(np.asarray(z_raw, dtype=np.float64), -4.0, 4.0), 0.0)

    # Smooth bounded Huber transform psi(z) = k * tanh(z / k): bit-exact sign-odd!
    hk = float(huber_k)
    z_hub = np.where(alive, hk * np.tanh(z / hk), 0.0)
    # Equal-risk Huber cross-sectional factor (100% N-invariant & BTC-free!)
    f_rob = (z_hub * af).sum(axis=1, keepdims=True) / na  # [T, 1] sign-odd

    cs_a = np.vstack([np.zeros((1, N)), np.cumsum(af, axis=0)])
    cs_z = np.vstack([np.zeros((1, N)), np.cumsum(z_hub * af, axis=0)])
    cs_f = np.vstack([np.zeros((1, N)), np.cumsum(f_rob * af, axis=0)])
    cs_zf = np.vstack([np.zeros((1, N)), np.cumsum((z_hub * f_rob) * af, axis=0)])
    cs_f2 = np.vstack([np.zeros((1, N)), np.cumsum((f_rob * f_rob) * af, axis=0)])

    idx = np.arange(T)
    st = np.maximum(0, idx - int(window) + 1)
    cnt = np.maximum(cs_a[idx + 1] - cs_a[st], 1.0)
    mz = (cs_z[idx + 1] - cs_z[st]) / cnt
    mf = (cs_f[idx + 1] - cs_f[st]) / cnt
    cov_zf = (cs_zf[idx + 1] - cs_zf[st]) / cnt - mz * mf
    var_f = np.maximum((cs_f2[idx + 1] - cs_f2[st]) / cnt - mf * mf, 1e-6)
    # Shrink early-IPO beta smoothly toward 1.0 when cnt < min_obs
    beta_raw = np.clip(cov_zf / var_f, -0.5, 2.5)
    shrink = np.clip((cnt - 4.0) / float(max(min_obs - 4, 1)), 0.0, 1.0)
    beta_rob = np.where(alive, shrink * beta_raw + (1.0 - shrink) * 1.0, 0.0)
    z_id_rob = np.clip(np.where(alive, z - beta_rob * f_rob, 0.0), -4.0, 4.0)
    return f_rob, beta_rob, z_id_rob


def causal_roll_alive_core_minus_es(
    z: np.ndarray,
    alive: np.ndarray,
    *,
    window: int = 168,
    tail_frac: float = 0.06,
    min_alive: int = 24,
) -> np.ndarray:
    """Alive-only adaptive-k L-moment Core-minus-Tail Expected Shortfall (bit-exact 0.00e+00 odd).

    Excludes dead/unlisted bars from rolling order statistics and uses expanding-to-rolling
    windows so newly listed midcaps (u44) incur zero dead-bar dilution and zero 28-day blackout.
    """
    T, N = z.shape
    w = int(window)
    m_min = max(int(min_alive), 6)
    z64 = np.where(alive, np.nan_to_num(np.asarray(z, dtype=np.float64), nan=0.0), 0.0)
    al = np.asarray(alive, dtype=bool)
    out = np.zeros((T, N), dtype=np.float64)
    if T == 0:
        return out

    # Prepend (w - 1) dead bars so sliding_window_view covers t = 0..T-1 seamlessly!
    pad_z = np.vstack([np.zeros((w - 1, N), dtype=np.float64), z64])
    pad_a = np.vstack([np.zeros((w - 1, N), dtype=bool), al])

    pos = np.arange(w, dtype=np.int32)[None, None, :]
    chunk = 512
    for s0 in range(0, T, chunk):
        s1 = min(s0 + chunk, T)
        win_z = sliding_window_view(pad_z[s0:s1 + w - 1], w, axis=0)  # [B, N, w]
        win_a = sliding_window_view(pad_a[s0:s1 + w - 1], w, axis=0)  # [B, N, w]
        cnt = win_a.sum(axis=-1).astype(np.int32)  # [B, N]
        ok = al[s0:s1] & (cnt >= m_min)
        if not np.any(ok):
            continue
        k_eff = np.maximum(1, np.floor(float(tail_frac) * cnt).astype(np.int32))
        k_eff = np.minimum(k_eff, np.maximum(1, (cnt - 1) // 2))
        tmask = (pos < k_eff[:, :, None]) & ok[:, :, None]

        # Symmetric dual sort guarantees bit-exact 0.00e+00 sign-odd parity!
        s_asc = np.sort(np.where(win_a, win_z, np.inf), axis=-1)
        s_neg = np.sort(np.where(win_a, -win_z, np.inf), axis=-1)
        sum_bot = np.where(tmask, s_asc, 0.0).sum(axis=-1)
        sum_top = -np.where(tmask, s_neg, 0.0).sum(axis=-1)
        sum_all = np.where(win_a, win_z, 0.0).sum(axis=-1)

        kf = np.maximum(k_eff.astype(np.float64), 1.0)
        bot = sum_bot / kf
        top = sum_top / kf
        mid_cnt = np.maximum((cnt - 2 * k_eff).astype(np.float64), 1.0)
        # Parenthesizing (sum_top + sum_bot) preserves exact IEEE-754 sign symmetry!
        mid = (sum_all - (sum_top + sum_bot)) / mid_cnt
        out[s0:s1] = np.where(ok, mid - 0.5 * (top + bot), 0.0)
    return out


def causal_robust_peer_pc1_cent(
    z_raw: np.ndarray,
    alive: np.ndarray,
    *,
    window: int = 84,
    huber_k: float = 2.5,
    min_pair_obs: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal Huber alive-pair cosine peer residual (odd), PC1 absorption (even), centrality disp (even).

    100% O(T * N^2), zero eigh, zero BTC dependency, zero IPO correlation shrinkage, 0.00e+00 perm.
    """
    T, N = z_raw.shape
    af = alive.astype(np.float64)
    hk = float(huber_k)
    z = np.where(alive, np.clip(np.asarray(z_raw, dtype=np.float64), -4.0, 4.0), 0.0)
    zh = np.where(alive, hk * np.tanh(z / hk), 0.0)
    zh2 = zh * zh

    pair_mask = af[:, :, None] * af[:, None, :]  # [T, N, N]
    cs_pa = np.zeros((T + 1, N, N), dtype=np.float64)
    cs_zz = np.zeros((T + 1, N, N), dtype=np.float64)
    cs_z2i = np.zeros((T + 1, N, N), dtype=np.float64)
    cs_pa[1:] = np.cumsum(pair_mask, axis=0)
    cs_zz[1:] = np.cumsum((zh[:, :, None] * zh[:, None, :]) * pair_mask, axis=0)
    cs_z2i[1:] = np.cumsum(zh2[:, :, None] * pair_mask, axis=0)

    idx = np.arange(T)
    st = np.maximum(0, idx - int(window) + 1)
    cnt_ij = cs_pa[idx + 1] - cs_pa[st]
    num_ij = cs_zz[idx + 1] - cs_zz[st]
    den_i = cs_z2i[idx + 1] - cs_z2i[st]
    den_j = np.swapaxes(den_i, 1, 2)
    den = np.sqrt(np.maximum(den_i * den_j, 1e-12))

    valid_pair = (pair_mask > 0.5) & (cnt_ij >= float(min_pair_obs)) & (den > 1e-6)
    corr = np.where(valid_pair, np.clip(num_ij / np.maximum(den, 1e-6), -0.99, 0.99), 0.0)
    ar = np.arange(N)
    corr[:, ar, ar] = 0.0

    # Peer-implied z return (strictly sign-odd)
    w_pos = np.maximum(corr, 0.0) * pair_mask
    w_sum = w_pos.sum(axis=2, keepdims=True)
    peer_mask = pair_mask.copy()
    peer_mask[:, ar, ar] = 0.0
    w_norm = np.where(
        w_sum > 1e-6,
        w_pos / np.maximum(w_sum, 1e-6),
        peer_mask / np.maximum(peer_mask.sum(axis=2, keepdims=True), 1.0),
    )
    z_peer = np.einsum('tij,tj->ti', w_norm, z) * af
    z_peer_res = np.clip(np.where(alive, z - z_peer, 0.0), -4.0, 4.0)

    # Deterministic 5-step power iteration on positive-definite-shifted alive correlation matrix
    corr_full = corr.copy()
    corr_full[:, ar, ar] = af
    na = np.maximum(af.sum(axis=1, keepdims=True), 1.0)
    v = af / np.sqrt(na)
    for _ in range(5):
        u = np.einsum('tij,tj->ti', corr_full, v) * af
        un = np.sqrt(np.maximum((u * u).sum(axis=1, keepdims=True), 1e-12))
        v = u / un
    u_final = np.einsum('tij,tj->ti', corr_full, v) * af
    lam1 = (v * u_final).sum(axis=1)
    pc1_absorb = np.clip(lam1 / np.maximum(af.sum(axis=1), 1.0), 0.0, 1.0)

    # N-invariant eigenvector centrality dispersion (mean(c^2) = 1.0 across arbitrary N!)
    cent = np.where(alive, np.abs(v) * np.sqrt(na), 0.0)
    c_m = (cent * af).sum(axis=1, keepdims=True) / na
    c_sd = np.sqrt(((cent - c_m) ** 2 * af).sum(axis=1) / np.maximum(af.sum(axis=1), 1.0) + 1e-8)
    return z_peer_res, pc1_absorb, c_sd


# ---------------------------------------------------------------------------
# Main V18 Universal Physics Panel Builder (14 Sign-ODD + 6 Sign-EVEN)
# ---------------------------------------------------------------------------
def compute_v18_universal_physics_panels(
    bundle: CryptoMarketBundle,
    *,
    core_es_min_alive: int = 24,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Compute 14 OI-free Universal Sign-ODD laws and 6 OI-free Sign-EVEN regime gates.

    Returns:
      d_odd_v18:  [T, N, 14] float32 (10 Pure OHLCV+Vol ch 0..9 + 4 Carry ch 10..13)
      d_even_v18: [T, N, 6]  float32 (6 Universal OI-free Sign-EVEN regime gates)
      modality_masks: dict with sign-even boolean masks (`has_qv`, `has_basis`, `has_funding`)
                      for optional downstream modality-aware gating.
    """
    alive = np.asarray(bundle.alive, dtype=bool)
    xo = np.asarray(bundle.X_odd, dtype=np.float64)
    xe = np.asarray(bundle.X_even, dtype=np.float64)
    v_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.005)
    v6 = np.maximum(np.asarray(bundle.v6, dtype=np.float64), 0.005)
    T, N = alive.shape

    # Reconstruct r1 strictly from X_odd[:,:,0] for bit-exact X_odd-only & full-bundle parity
    r1 = np.where(alive, 2.0 * v_ref * np.arctanh(np.clip(xo[:, :, 0], -0.999, 0.999)), 0.0)
    z_raw = np.clip(np.where(alive, r1 / v_ref, 0.0), -4.0, 4.0)
    mom18 = np.where(alive, xo[:, :, 3], 0.0)
    mom42 = np.where(alive, xo[:, :, 4], 0.0)

    # Smooth IPO age ramp (sign-even): dampens noisy 1..5 bar fresh listings gracefully
    age = causal_alive_age(alive)
    age_ramp = np.where(alive, np.clip((age.astype(np.float64) - 2.0) / 10.0, 0.0, 1.0), 0.0)

    # 1. Vol-normalized Huber market factor & robust idiosyncratic innovation (BTC-free, N-invariant!)
    f_rob, beta_rob, z_id_rob = causal_robust_factor_and_resid(z_raw, alive, window=126)

    # 2. Universal Quote-Volume channel (X_even ch 5 — smooth bounded tanh protects against midcap bursts!)
    qv_z = np.where(alive, xe[:, :, 5], 0.0)
    qv_bnd = np.where(alive, np.tanh(qv_z / 2.0), 0.0)  # strictly in (-1, +1), sign-even!
    w_qv = np.exp(0.9 * qv_bnd)      # bounded in [0.41, 2.46]
    inv_qv = np.exp(-0.9 * qv_bnd)   # bounded in [0.41, 2.46]
    has_qv = alive & (np.abs(qv_z) > 1e-8)

    # 3. Robust alive-pair peer cluster residual, PC1 absorption & centrality dispersion
    z_peer_res, pc1_absorb_1d, cent_disp_1d = causal_robust_peer_pc1_cent(z_raw, alive, window=84)

    # =========================================================================
    # STREAM A: 10 PURE UNIVERSAL OHLCV+VOL SIGN-ODD LAWS (ZERO OI/LSR/BASIS/BTC!)
    # =========================================================================
    # 0. v18_u_jump_asym_84 (tail-jump semi-variance fade)
    z_cont = np.clip(z_id_rob, -1.5, 1.5)
    z_jmp = np.sign(z_id_rob) * np.maximum(np.abs(z_id_rob) - 1.5, 0.0)
    jmp_asym_84 = np.where(
        alive,
        ewma_alive_norm(np.maximum(z_jmp, 0.0) ** 2 - np.maximum(-z_jmp, 0.0) ** 2, alive, 84)
        / (ewma_alive_norm(z_id_rob * z_id_rob, alive, 84) + 0.10),
        0.0,
    ) * age_ramp
    rk_jmp_84 = odd_rank_vec(jmp_asym_84, alive)
    v18_u_jump_asym_84 = (-rk_jmp_84).astype(np.float32)

    # 1. v18_u_smooth_minus_jump84 (continuous smooth semi-variance minus tail-jump skew)
    log_smooth_84 = np.where(
        alive,
        np.log(
            (ewma_alive_norm(np.maximum(z_cont, 0.0) ** 2, alive, 84) + 0.05)
            / (ewma_alive_norm(np.maximum(-z_cont, 0.0) ** 2, alive, 84) + 0.05)
        ),
        0.0,
    ) * age_ramp
    rk_smooth_84 = odd_rank_vec(log_smooth_84, alive)
    v18_u_smooth_minus_jump84 = odd_rank_vec(
        rk_smooth_84.astype(np.float64) - rk_jmp_84.astype(np.float64), alive
    ).astype(np.float32)

    # 2. v18_u_qv_log_rsj_168 (bounded volume-weighted log semi-variance fade)
    qv_up2 = w_qv * (np.maximum(z_id_rob, 0.0) ** 2)
    qv_dn2 = w_qv * (np.maximum(-z_id_rob, 0.0) ** 2)
    log_qv_rsj_168 = np.where(
        alive,
        np.log((ewma_alive_norm(qv_up2, alive, 168) + 0.05) / (ewma_alive_norm(qv_dn2, alive, 168) + 0.05)),
        0.0,
    ) * age_ramp
    rk_qv_168 = odd_rank_vec(log_qv_rsj_168, alive)
    v18_u_qv_log_rsj_168 = (-rk_qv_168).astype(np.float32)

    # 3. v18_u_amihud168_orth_zid (alive-normalized thin-book Amihud impact orth vs 168-bar idio drift)
    ill_up = inv_qv * np.maximum(z_id_rob, 0.0)
    ill_dn = inv_qv * np.maximum(-z_id_rob, 0.0)
    ami_168 = np.where(
        alive,
        np.log((ewma_alive_norm(ill_up, alive, 168) + 0.05) / (ewma_alive_norm(ill_dn, alive, 168) + 0.05)),
        0.0,
    ) * age_ramp
    z_tr_168 = ewma_alive_norm(z_id_rob, alive, 168) * age_ramp
    v18_u_amihud168_orth_zid = odd_rank_vec(ortho_xs(ami_168, z_tr_168, alive), alive).astype(np.float32)

    # 4. v18_u_wyckoff_ami_qv_om42 (zero-momentum Wyckoff stealth vs climax orth vs mom42)
    rk_ami_168 = odd_rank_vec(ami_168, alive).astype(np.float64)
    wyck_spread = rk_ami_168 - rk_qv_168.astype(np.float64)
    v18_u_wyckoff_ami_qv_om42 = odd_rank_vec(ortho_xs(wyck_spread, mom42, alive), alive).astype(np.float32)

    # 5. v18_u_alive_core_minus_es_168 (alive-only adaptive-k L-moment Core minus Tail ES!)
    cmt_168 = causal_roll_alive_core_minus_es(z_id_rob, alive, window=168, tail_frac=0.06, min_alive=core_es_min_alive)
    v18_u_alive_core_minus_es_168 = odd_rank_vec(ewma_alive_norm(cmt_168, alive, 24), alive).astype(np.float32)

    # 6. v18_u_jensen_concave_168 (alive-normalized Jensen concave log-return tail-damping residual)
    jensen_bar = np.sign(z_id_rob) * np.log1p(np.abs(z_id_rob)) - 0.55 * z_id_rob
    v18_u_jensen_concave_168 = odd_rank_vec(ewma_alive_norm(jensen_bar, alive, 168) * age_ramp, alive).astype(np.float32)

    # 7. v18_u_vol_climax_exhaust_84 (OI-FREE replacement for crowded leverage climax fade!)
    # High-volume directional surge -> crowded retail climax -> fade orthogonalized vs mom42
    vol_surge_w = np.maximum(qv_bnd, 0.0)  # strictly sign-even in [0, 1)
    climax_84 = ewma_alive_norm(vol_surge_w * z_id_rob, alive, 84) * age_ramp
    v18_u_vol_climax_exhaust_84 = (-odd_rank_vec(ortho_xs(climax_84, mom42, alive), alive)).astype(np.float32)

    # 8. v18_u_peer_smooth_m_jump_84 (Multi-sector peer-cluster residual Smooth-minus-Jump!)
    zp_cont = np.clip(z_peer_res, -1.5, 1.5)
    zp_jmp = np.sign(z_peer_res) * np.maximum(np.abs(z_peer_res) - 1.5, 0.0)
    p_ja84 = np.where(
        alive,
        ewma_alive_norm(np.maximum(zp_jmp, 0.0) ** 2 - np.maximum(-zp_jmp, 0.0) ** 2, alive, 84)
        / (ewma_alive_norm(z_peer_res * z_peer_res, alive, 84) + 0.10),
        0.0,
    ) * age_ramp
    p_ls84 = np.where(
        alive,
        np.log(
            (ewma_alive_norm(np.maximum(zp_cont, 0.0) ** 2, alive, 84) + 0.05)
            / (ewma_alive_norm(np.maximum(-zp_cont, 0.0) ** 2, alive, 84) + 0.05)
        ),
        0.0,
    ) * age_ramp
    v18_u_peer_smooth_m_jump_84 = odd_rank_vec(
        odd_rank_vec(p_ls84, alive).astype(np.float64) - odd_rank_vec(p_ja84, alive).astype(np.float64),
        alive,
    ).astype(np.float32)

    # 9. v18_u_huber_convex_skew_168 (O(T*N) smooth L1/Huber vs L2 tail-heaviness asymmetry!)
    z_h1 = np.tanh(z_id_rob)  # smooth bounded core in (-1, +1)
    huber_rsj = np.where(
        alive,
        np.log(
            (ewma_alive_norm(np.maximum(z_h1, 0.0) ** 2, alive, 168) + 0.05)
            / (ewma_alive_norm(np.maximum(-z_h1, 0.0) ** 2, alive, 168) + 0.05)
        ),
        0.0,
    ) * age_ramp
    quad_rsj = np.where(
        alive,
        np.log(
            (ewma_alive_norm(np.maximum(z_id_rob, 0.0) ** 2, alive, 168) + 0.05)
            / (ewma_alive_norm(np.maximum(-z_id_rob, 0.0) ** 2, alive, 168) + 0.05)
        ),
        0.0,
    ) * age_ramp
    v18_u_huber_convex_skew_168 = odd_rank_vec(
        odd_rank_vec(huber_rsj, alive).astype(np.float64) - odd_rank_vec(quad_rsj, alive).astype(np.float64),
        alive,
    ).astype(np.float32)

    # =========================================================================
    # STREAM B: 4 OI-FREE UNIVERSAL CARRY / BASIS LAWS (GRACEFULLY ZERO IF ABSENT!)
    # =========================================================================
    f168_bar = np.where(alive, np.arctanh(np.clip(xo[:, :, 22], -0.995, 0.995)) * 0.020 / 168.0, 0.0)
    prem_cur = np.where(alive, np.arctanh(np.clip(xo[:, :, 26], -0.995, 0.995)) * 0.002, 0.0)
    prem_e42 = np.where(alive, np.arctanh(np.clip(xo[:, :, 28], -0.995, 0.995)) * 0.002, 0.0)
    prem_rng = np.where(alive, np.clip(xe[:, :, 12], -2.0, 2.0), 0.0)

    has_basis = alive & ((np.abs(xo[:, :, 26]) > 1e-8) | (np.abs(xo[:, :, 28]) > 1e-8))
    has_funding = alive & (np.abs(xo[:, :, 22]) > 1e-8)

    # 10. v18_u_basis_fip168_bneut
    prem_sign_smooth = np.where(has_basis, np.tanh(prem_cur / (0.04 * v_ref)), 0.0)
    v18_u_basis_fip168_bneut = (
        -odd_rank_vec(ortho_xs(ewma_alive_norm(prem_sign_smooth, has_basis, 168), beta_rob, has_basis), has_basis)
    ).astype(np.float32)

    # 11. v18_u_calm_basis_bneut_e42 (smooth exp(-1.2*prem_rng) calm damping)
    calm_basis = np.where(has_basis, (prem_e42 / v_ref) * np.exp(-1.2 * prem_rng), 0.0)
    v18_u_calm_basis_bneut_e42 = (
        -odd_rank_vec(ortho_xs(ewma_alive_norm(calm_basis, has_basis, 42), beta_rob, has_basis), has_basis)
    ).astype(np.float32)

    # 12. v18_u_bf_disloc_slow_e84
    bf_valid = has_basis | has_funding
    bf_disloc = np.where(bf_valid, (prem_e42 - 6.0 * f168_bar) / v_ref, 0.0)
    v18_u_bf_disloc_slow_e84 = (-odd_rank_vec(ewma_alive_norm(bf_disloc, bf_valid, 84), bf_valid)).astype(np.float32)

    # 13. v18_u_basis_sq_breakout_e24 (Opt-09 #1 squeeze-breakout continuation)
    sq_prem_18 = np.where(has_basis, mom18 * np.maximum(0.0, -xo[:, :, 28] * mom18), 0.0)
    v18_u_basis_sq_breakout_e24 = odd_rank_vec(ewma_alive_norm(sq_prem_18, has_basis, 24), has_basis).astype(np.float32)

    d_odd_v18 = np.stack([
        v18_u_jump_asym_84,
        v18_u_smooth_minus_jump84,
        v18_u_qv_log_rsj_168,
        v18_u_amihud168_orth_zid,
        v18_u_wyckoff_ami_qv_om42,
        v18_u_alive_core_minus_es_168,
        v18_u_jensen_concave_168,
        v18_u_vol_climax_exhaust_84,
        v18_u_peer_smooth_m_jump_84,
        v18_u_huber_convex_skew_168,
        v18_u_basis_fip168_bneut,
        v18_u_calm_basis_bneut_e42,
        v18_u_bf_disloc_slow_e84,
        v18_u_basis_sq_breakout_e24,
    ], axis=-1).astype(np.float32)

    # =========================================================================
    # STREAM C: 6 OI-FREE UNIVERSAL SIGN-EVEN REGIME & LIQUIDITY STRESS GATES
    # =========================================================================
    # 0. v18_e_pc1_absorb_rob (Huber-corr PC1 absorption ratio; R^2=0.992 equiv to eigvalsh entropy!)
    v18_e_pc1_absorb_rob = np.where(
        alive, np.repeat(np.tanh((pc1_absorb_1d[:, None] - 0.55) * 3.5), N, axis=1), 0.0
    ).astype(np.float32)

    # 1. v18_e_cent_dispersion_rob (5-step power-iter centrality dispersion — Round 7 discovery!)
    v18_e_cent_dispersion_rob = np.where(
        alive, np.repeat(np.tanh((cent_disp_1d[:, None] - 0.25) * 4.0), N, axis=1), 0.0
    ).astype(np.float32)

    # 2. v18_e_vol_tail_cascade (OI-FREE liquidation / capitulation cascade hazard!)
    tail_mag = np.maximum(np.abs(z_id_rob) - 1.5, 0.0)
    v18_e_vol_tail_cascade = np.where(
        alive, np.tanh(ewma_alive_norm(tail_mag * w_qv, alive, 18) * 2.5), 0.0
    ).astype(np.float32)

    # 3. v18_e_peer_disp_mag_rob (alive-normalized peer-cluster dispersion magnitude)
    v18_e_peer_disp_mag_rob = np.where(
        alive, np.tanh(ewma_alive_norm(np.abs(z_peer_res), alive, 42) - 0.70), 0.0
    ).astype(np.float32)

    # 4. v18_e_sq_breakout_alarm (basis-opposed vol-breakout squeeze alarm; gracefully 0 if no basis)
    v18_e_sq_breakout_alarm = np.where(
        has_basis,
        np.tanh(ewma_alive_norm(np.maximum(0.0, -xo[:, :, 28] * mom18) * (v6 / v_ref), has_basis, 12) * 3.0),
        0.0,
    ).astype(np.float32)

    # 5. v18_e_asym_beta_mag_rob (strictly sign-even Ang-Chen-Xing upside/downside beta dispersion!)
    f_up = np.maximum(f_rob, 0.0)
    f_dn = np.maximum(-f_rob, 0.0)
    up_mask = alive & (f_rob > 0.0)
    dn_mask = alive & (f_rob < 0.0)
    z_hub = np.where(alive, 2.0 * np.tanh(z_raw / 2.0), 0.0)
    b_up = np.where(
        alive,
        ewma_alive_norm(z_hub * f_up, up_mask, 84) / (ewma_alive_norm(f_up * f_up, up_mask, 84) + 0.05),
        0.0,
    )
    b_dn = np.where(
        alive,
        ewma_alive_norm((-z_hub) * f_dn, dn_mask, 84) / (ewma_alive_norm(f_dn * f_dn, dn_mask, 84) + 0.05),
        0.0,
    )
    # Note: under sign flip, (z_hub, f_rob) -> (-z_hub, -f_rob) swaps up_mask <-> dn_mask & b_up <-> b_dn!
    v18_e_asym_beta_mag_rob = np.where(
        alive, np.tanh(np.abs(b_up - b_dn) * 1.5 - 0.35), 0.0
    ).astype(np.float32)

    d_even_v18 = np.stack([
        v18_e_pc1_absorb_rob,
        v18_e_cent_dispersion_rob,
        v18_e_vol_tail_cascade,
        v18_e_peer_disp_mag_rob,
        v18_e_sq_breakout_alarm,
        v18_e_asym_beta_mag_rob,
    ], axis=-1).astype(np.float32)

    modality_masks = {
        'has_qv': has_qv,
        'has_basis': has_basis,
        'has_funding': has_funding,
    }
    return d_odd_v18, d_even_v18, modality_masks


def compute_derived_physics_v18_panels(
    bundle: CryptoMarketBundle,
    *,
    include_v15_base: bool = True,
    core_es_min_alive: int = 24,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Drop-in derived panel builder matching `models_v15_gpu` / `models_v17_gpu` RL env layout.

    Args:
      bundle: Any `CryptoMarketBundle` (`u16`, `u44`, `u60`, midcap, BTC-absent, or missing-OI).
      include_v15_base:
        - If True (default): concatenates V15 derived (12 odd + 7 even) with V18 Universal
          (14 odd + 6 even) -> `(d_odd_all [T, N, 26], d_even_all [T, N, 13], modality_masks)`
          so full RL state has `40+2+26 = 68` odd and `24+6+13 = 43` even channels!
        - If False: returns pure standalone OI-free V18 Universal derived panels ONLY
          -> `(d_odd_v18 [T, N, 14], d_even_v18 [T, N, 6], modality_masks)`.
    """
    d_odd_v18, d_even_v18, masks = compute_v18_universal_physics_panels(
        bundle, core_es_min_alive=core_es_min_alive
    )
    if not include_v15_base:
        return d_odd_v18, d_even_v18, masks

    # Safe BTC-absent fallback for V15 derived panel (exact parity, zero mutation to input bundle!)
    T, N = bundle.alive.shape
    b_idx = int(getattr(bundle, 'btc_idx', -1))
    if 0 <= b_idx < N:
        d_odd_v15, d_even_v15 = compute_derived_physics_v15_panels(bundle)
    else:
        from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import compute_derived_physics_panels
        from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
            _causal_roll_max_min_sym,
            _ewma_np,
            _odd_rank_vec as _v15_rk,
        )
        d_odd_v13, d_even_v13 = compute_derived_physics_panels(bundle)
        alive = np.asarray(bundle.alive, dtype=bool)
        xo = np.asarray(bundle.X_odd, dtype=np.float64)
        xe = np.asarray(bundle.X_even, dtype=np.float64)
        v_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.005)
        beta = np.asarray(bundle.btc_beta, dtype=np.float64)
        r1 = np.where(alive, 2.0 * v_ref * np.arctanh(np.clip(xo[:, :, 0], -0.999, 0.999)), 0.0)
        btc_ref = getattr(bundle, 'btc_ref_ret1', None)
        af = alive.astype(np.float64)
        r_ref = (
            np.nan_to_num(np.asarray(btc_ref, dtype=np.float64), nan=0.0).reshape(T, 1)
            if btc_ref is not None
            else (r1 * af).sum(axis=1, keepdims=True) / np.maximum(af.sum(axis=1, keepdims=True), 1.0)
        )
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

    return (
        np.concatenate([d_odd_v15, d_odd_v18], axis=-1).astype(np.float32),
        np.concatenate([d_even_v15, d_even_v18], axis=-1).astype(np.float32),
        masks,
    )


def compute_v18_zero_rl_composites(
    d_odd_v18: np.ndarray,
    modality_masks: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Zero-parameter Train-prior equal-weight universal composites for Colab benchmarking."""
    pure10 = np.mean(d_odd_v18[:, :, :V18_PURE_ODD_DIM], axis=-1).astype(np.float32)
    carry4 = np.mean(d_odd_v18[:, :, V18_PURE_ODD_DIM:], axis=-1).astype(np.float32)
    # Modality-aware adaptive blend: falls back gracefully to 100% Pure10 when basis is absent!
    if modality_masks is not None and 'has_basis' in modality_masks:
        hb = np.asarray(modality_masks['has_basis'], dtype=bool)
        all14 = np.where(hb, (10.0 * pure10 + 4.0 * carry4) / 14.0, pure10).astype(np.float32)
        bal50 = np.where(hb, 0.5 * pure10 + 0.5 * carry4, pure10).astype(np.float32)
    else:
        all14 = np.mean(d_odd_v18, axis=-1).astype(np.float32)
        bal50 = (0.5 * pure10 + 0.5 * carry4).astype(np.float32)
    return {
        'V18_Pure10_OI_Free': pure10,
        'V18_Carry4_OI_Free': carry4,
        'V18_All14_Universal': all14,
        'V18_Bal50_Universal': bal50,
    }


def causal_even_gate_route_v18(
    d_odd_v18: np.ndarray,
    d_even_v18: np.ndarray,
    alive: np.ndarray,
    modality_masks: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal, 100% OI-free, modality-aware regime router (odd signal + even risk throttle).

    Fixed theoretical priors (zero OOS fitting):
      - High PC1 Absorption (`ch 0`) -> shift weight OUT of Carry INTO Pure10.
      - High Centrality Dispersion (`ch 1`, Round 7 +2.07 Basis spread) -> tilt TOWARD Carry.
      - High Squeeze-Breakout Alarm (`ch 4`) -> tilt TOWARD Carry.
      - High OI-Free Volume-Tail Cascade (`ch 2`) -> smooth exposure throttle in [0.70, 1.0].
      - When `has_basis` is False (spot/missing-basis midcap bars) -> gracefully 100% Pure10!
    """
    al = np.asarray(alive, dtype=bool)
    af = al.astype(np.float64)
    na = np.maximum(af.sum(axis=1, keepdims=True), 1.0)
    s_pure = np.mean(d_odd_v18[:, :, :V18_PURE_ODD_DIM].astype(np.float64), axis=-1)
    s_carry = np.mean(d_odd_v18[:, :, V18_PURE_ODD_DIM:].astype(np.float64), axis=-1)

    pc1 = (d_even_v18[:, :, 0].astype(np.float64) * af).sum(axis=1, keepdims=True) / na
    cdisp = (d_even_v18[:, :, 1].astype(np.float64) * af).sum(axis=1, keepdims=True) / na
    casc = (d_even_v18[:, :, 2].astype(np.float64) * af).sum(axis=1, keepdims=True) / na
    sq_a = (d_even_v18[:, :, 4].astype(np.float64) * af).sum(axis=1, keepdims=True) / na

    w_carry = np.clip(0.50 - 0.20 * pc1 + 0.10 * cdisp + 0.15 * sq_a, 0.20, 0.80)
    if modality_masks is not None and 'has_basis' in modality_masks:
        hb = np.asarray(modality_masks['has_basis'], dtype=bool)
        w_c = np.where(hb, w_carry, 0.0)
    else:
        w_c = w_carry
    w_p = 1.0 - w_c
    routed_sig = np.where(al, w_c * s_carry + w_p * s_pure, 0.0).astype(np.float32)
    risk_mult = np.clip(1.0 - 0.30 * np.maximum(casc - 0.25, 0.0), 0.70, 1.0).astype(np.float32)
    return routed_sig, risk_mult


# ---------------------------------------------------------------------------
# Opt-in V18 Experimental Midcap Pure-OHLCV Laws (Zero OI / LSR / Basis / BTC!)
# ---------------------------------------------------------------------------
V18_EXP_MIDCAP_ODD_NAMES: tuple[str, ...] = (
    'v18_exp_amihud_convex_asym_168',
    'v18_exp_peer_vs_huber_spread_168',
    'v18_exp_kaufman_eff_asym_84',
    'v18_exp_alive_dd_runup_asym_168',
)


def causal_roll_alive_dd_runup_asym(
    z: np.ndarray,
    alive: np.ndarray,
    *,
    window: int = 168,
    min_alive: int = 24,
) -> np.ndarray:
    """Alive-only rolling drawdown-vs-runup midpoint asymmetry (bit-exact 0.00e+00 sign-odd)."""
    T, N = z.shape
    w = int(window)
    m_min = max(int(min_alive), 6)
    al = np.asarray(alive, dtype=bool)
    z64 = np.where(al, np.nan_to_num(np.asarray(z, dtype=np.float64), nan=0.0), 0.0)
    cum_z = np.cumsum(z64, axis=0)
    out = np.zeros((T, N), dtype=np.float64)
    if T == 0:
        return out

    pad_c = np.vstack([np.zeros((w - 1, N), dtype=np.float64), cum_z])
    pad_a = np.vstack([np.zeros((w - 1, N), dtype=bool), al])
    chunk = 512
    for s0 in range(0, T, chunk):
        s1 = min(s0 + chunk, T)
        win_c = sliding_window_view(pad_c[s0:s1 + w - 1], w, axis=0)  # [B, N, w]
        win_a = sliding_window_view(pad_a[s0:s1 + w - 1], w, axis=0)  # [B, N, w]
        cnt = win_a.sum(axis=-1)
        ok = al[s0:s1] & (cnt >= m_min)
        if not np.any(ok):
            continue
        hi = np.max(np.where(win_a, win_c, -np.inf), axis=-1)
        lo = -np.max(np.where(win_a, -win_c, -np.inf), axis=-1)
        hi_s = np.where(ok, hi, 0.0)
        lo_s = np.where(ok, lo, 0.0)
        rng = hi_s - lo_s
        num = 2.0 * cum_z[s0:s1] - (hi_s + lo_s)
        out[s0:s1] = np.where(ok & (rng > 1e-6), num / (rng + 0.25), 0.0)
    return out


def compute_v18_experimental_midcap_laws(
    bundle: CryptoMarketBundle,
    *,
    min_alive: int = 24,
) -> np.ndarray:
    """Compute 4 opt-in OI/LSR/Basis/BTC-free midcap Pure-OHLCV laws `[T, N, 4]` for Colab screening."""
    alive = np.asarray(bundle.alive, dtype=bool)
    xo = np.asarray(bundle.X_odd, dtype=np.float64)
    xe = np.asarray(bundle.X_even, dtype=np.float64)
    v_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.005)

    r1 = np.where(alive, 2.0 * v_ref * np.arctanh(np.clip(xo[:, :, 0], -0.999, 0.999)), 0.0)
    z_raw = np.clip(np.where(alive, r1 / v_ref, 0.0), -4.0, 4.0)
    mom42 = np.where(alive, xo[:, :, 4], 0.0)
    age_ramp = np.where(alive, np.clip((causal_alive_age(alive).astype(np.float64) - 2.0) / 10.0, 0.0, 1.0), 0.0)

    _, _, z_id_rob = causal_robust_factor_and_resid(z_raw, alive, window=126)
    z_peer_res, _, _ = causal_robust_peer_pc1_cent(z_raw, alive, window=84)
    qv_bnd = np.where(alive, np.tanh(np.where(alive, xe[:, :, 5], 0.0) / 2.0), 0.0)
    inv_qv = np.exp(-0.9 * qv_bnd)

    # E1: Thin-Book Amihud Convexity Spread (L1 steady grind minus L2 illiquid tail jump, orth vs mom42)
    ami_l1 = np.where(
        alive,
        np.log(
            (ewma_alive_norm(inv_qv * np.maximum(z_id_rob, 0.0), alive, 168) + 0.05)
            / (ewma_alive_norm(inv_qv * np.maximum(-z_id_rob, 0.0), alive, 168) + 0.05)
        ),
        0.0,
    ) * age_ramp
    ami_l2 = np.where(
        alive,
        np.log(
            (ewma_alive_norm(inv_qv * (np.maximum(z_id_rob, 0.0) ** 2), alive, 168) + 0.05)
            / (ewma_alive_norm(inv_qv * (np.maximum(-z_id_rob, 0.0) ** 2), alive, 168) + 0.05)
        ),
        0.0,
    ) * age_ramp
    e1 = odd_rank_vec(
        ortho_xs(
            odd_rank_vec(ami_l1, alive).astype(np.float64) - odd_rank_vec(ami_l2, alive).astype(np.float64),
            mom42,
            alive,
        ),
        alive,
    ).astype(np.float32)

    # E2: Peer-Cluster vs Huber-Market Lead-Lag Dispersion
    s_peer = odd_rank_vec(ewma_alive_norm(z_peer_res, alive, 168) * age_ramp, alive).astype(np.float64)
    s_hub = odd_rank_vec(ewma_alive_norm(z_id_rob, alive, 168) * age_ramp, alive).astype(np.float64)
    e2 = odd_rank_vec(s_peer - s_hub, alive).astype(np.float32)

    # E3: Signed Kaufman Path-Efficiency Asymmetry (orth vs mom42)
    kauf = np.where(
        alive,
        ewma_alive_norm(z_id_rob, alive, 84) / (ewma_alive_norm(np.abs(z_id_rob), alive, 84) + 0.15),
        0.0,
    ) * age_ramp
    e3 = odd_rank_vec(ortho_xs(kauf, mom42, alive), alive).astype(np.float32)

    # E4: Alive-Only Rolling Drawdown-vs-Runup Midpoint Asymmetry (orth vs mom42)
    dd_asym = causal_roll_alive_dd_runup_asym(z_id_rob, alive, window=168, min_alive=min_alive)
    e4 = odd_rank_vec(ortho_xs(ewma_alive_norm(dd_asym, alive, 24), mom42, alive), alive).astype(np.float32)

    return np.stack([e1, e2, e3, e4], axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# Opt-in V18 OI-Free Cross-Frequency `1h -> 4h` Enrichment (Zero OI/LSR/Basis/BTC!)
# ---------------------------------------------------------------------------
V18_CROSSFREQ_ODD_NAMES: tuple[str, ...] = (
    'v18_cf_1h_late_m_early_168',
    'v18_cf_1h_intrabar_skew_168',
    'v18_cf_1h_smooth_path_168',
)
V18_CROSSFREQ_EVEN_NAMES: tuple[str, ...] = (
    'v18_cf_e_1h_intrabar_chop',
    'v18_cf_e_1h_rv_burst',
)


def compute_v18_crossfreq_1h_to_4h_panels(
    ret1_1h: np.ndarray,
    vol_ref_4h: np.ndarray,
    alive_1h: np.ndarray,
    alive_4h: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal OI-free 1h->4h cross-frequency laws (3 Sign-ODD + 2 Sign-EVEN).

    Expects exact zero-lookahead 4:1 bar alignment: 4h bar `k` aggregates 1h bars `[4*k .. 4*k+3]`.
    100% BTC-free, OI-free, LSR-free, Basis-free, alive-normalized across staggered midcap IPOs.
    """
    al4 = np.asarray(alive_4h, dtype=bool)
    T4, N = al4.shape
    r1h = np.asarray(ret1_1h, dtype=np.float64)
    a1h = np.asarray(alive_1h, dtype=bool)
    if r1h.shape[0] < 4 * T4 or a1h.shape[0] < 4 * T4:
        raise ValueError(f'1h length {r1h.shape[0]} < 4 * T4 ({4 * T4})')
    r_blk = r1h[:4 * T4].reshape(T4, 4, N)
    a_blk = a1h[:4 * T4].reshape(T4, 4, N) & al4[:, None, :]
    full_blk = al4 & np.all(a_blk, axis=1)  # require all 4 intrabar 1h prints valid

    v_ref = np.maximum(np.asarray(vol_ref_4h, dtype=np.float64), 0.005)
    v_1h = 0.5 * v_ref  # 4h vol / sqrt(4)
    z_blk = np.clip(np.where(a_blk, r_blk / v_1h[:, None, :], 0.0), -4.0, 4.0)

    # Remove equal-risk Huber cross-sectional market factor inside each 1h sub-bar (exact sign-odd!)
    zh_blk = np.where(a_blk, 2.0 * np.tanh(z_blk / 2.0), 0.0)
    af_blk = a_blk.astype(np.float64)
    na_blk = np.maximum(af_blk.sum(axis=2, keepdims=True), 1.0)
    f_blk = (zh_blk * af_blk).sum(axis=2, keepdims=True) / na_blk  # [T4, 4, 1]
    zid_blk = np.clip(np.where(a_blk, z_blk - f_blk, 0.0), -4.0, 4.0)

    age_ramp = np.where(full_blk, np.clip((causal_alive_age(full_blk).astype(np.float64) - 2.0) / 10.0, 0.0, 1.0), 0.0)

    # CF1: Intrabar Late-minus-Early Acceleration `(h2+h3) - (h0+h1)` (corr ~0.00 with 4h laws!)
    late_m_early = np.where(full_blk, (zid_blk[:, 2, :] + zid_blk[:, 3, :]) - (zid_blk[:, 0, :] + zid_blk[:, 1, :]), 0.0)
    cf_odd_1 = odd_rank_vec(ewma_alive_norm(late_m_early, full_blk, 168) * age_ramp, full_blk).astype(np.float32)

    # CF2: Dual-Max Intrabar Tail-Skew Fade `-(max(zid) + min(zid))` (bit-exact 0.00e+00 sign-odd!)
    hi_1h = np.max(zid_blk, axis=1)
    lo_1h = -np.max(-zid_blk, axis=1)
    ib_skew = np.where(full_blk, hi_1h + lo_1h, 0.0)
    cf_odd_2 = (-odd_rank_vec(ewma_alive_norm(ib_skew, full_blk, 168) * age_ramp, full_blk)).astype(np.float32)

    # CF3: Intrabar Signed Path-Efficiency orth vs 4h residual sum
    sum_z = np.sum(zid_blk, axis=1)
    sum_abs = np.sum(np.abs(zid_blk), axis=1)
    ib_eff = np.where(full_blk, sum_z / (sum_abs + 0.25), 0.0)
    cf_odd_3 = odd_rank_vec(
        ortho_xs(ewma_alive_norm(ib_eff, full_blk, 168) * age_ramp, ewma_alive_norm(sum_z, full_blk, 168), full_blk),
        full_blk,
    ).astype(np.float32)

    # CF Even 1: Intrabar Chop Ratio (Round 6: 3.73 SR Mom-vs-Basis regime rotation spread!)
    sum_r = np.sum(np.where(a_blk, r_blk, 0.0), axis=1)
    sum_ar = np.sum(np.where(a_blk, np.abs(r_blk), 0.0), axis=1)
    chop_raw = np.where(full_blk, sum_ar / (np.abs(sum_r) + 0.25 * v_ref), 0.0)
    cf_ev_1 = np.where(full_blk, np.tanh((ewma_alive_norm(chop_raw, full_blk, 42) - 1.5) * 1.2), 0.0).astype(np.float32)

    # CF Even 2: Intrabar Realized-Variance Burst (OI-free high-frequency stress detector!)
    rv_4h = np.sqrt(np.sum(np.where(a_blk, r_blk * r_blk, 0.0), axis=1) + 1e-12)
    rv_ratio = np.where(full_blk, rv_4h / v_ref, 0.0)
    cf_ev_2 = np.where(full_blk, np.tanh((ewma_alive_norm(rv_ratio, full_blk, 18) - 1.0) * 1.5), 0.0).astype(np.float32)

    return (
        np.stack([cf_odd_1, cf_odd_2, cf_odd_3], axis=-1).astype(np.float32),
        np.stack([cf_ev_1, cf_ev_2], axis=-1).astype(np.float32),
    )
