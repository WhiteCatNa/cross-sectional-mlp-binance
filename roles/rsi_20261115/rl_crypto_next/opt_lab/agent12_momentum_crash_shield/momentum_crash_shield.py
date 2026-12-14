"""Opt-12: Strictly Causal, Bit-Exact Sign-Odd Momentum-Crash & Factor-Rotation Shield (Round 2).

Implements a strictly scale-down-only (`<= 1.0`, zero pro-cyclical leverage) Cross-Sectional
Momentum-Crash & Crowding-Unwind Shield that detects factor-reversal hazard strictly
causally from `CryptoMarketBundle` tensors and smoothly rotates exposure away from
vulnerable momentum tilt toward orthogonal Carry / Basis / Non-Basis pillars while
enforcing hard C0 compliance (`max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.05`,
`dead_coin == 0.0`, `pre_oos == 0.0`).

Four strictly sign-even (`0.00e+00` FP32) hazard detectors:
  1. `h_wl_rev`       — Cross-sectional Winner-Loser realized IC breakdown + fast-vs-slow whip
  2. `h_rebound_asym` — Sign-symmetric Daniel-Moskowitz market snapback x momentum downside
                        semi-variance asymmetry + Barroso-Santa-Clara momentum vol expansion
  3. `h_crowding`     — Chunked memory-safe exact joint-alive Lou-Polk continuous Comomentum
                        `u^T (R_idio - I) u` + momentum-crowding alignment + dispersion
  4. `h_squeeze_joint`— Joint funding-momentum squeeze hazard (shifts defensive rotation from
                        vulnerable Funding-Carry toward Basis & Non-Basis + Cash)

Four operating interfaces:
  - Mode A (`apply_momentum_crash_pillar_rotation`): Multi-pillar smooth simplex rotation
    + scale-down-only ceiling + Hard-C0 projection.
  - Mode B (`apply_momentum_crash_shield_single`): Single-portfolio 2D orthogonal Gram-Schmidt
    surgical shield (`Momentum` + `Carry_perp_Mom` + `Basis/NonBasis` residual) with guaranteed
    Pythagorean L2 & explicit L1 non-expansion (`<= 1.0`), optional backup rotation, and Hard-C0.
  - Mode C (`MomentumCrashShieldTorch`): Differentiable PyTorch mirror (`allow_tf32=False`,
    exact `0.00e+00` FP32 forward & gradient sign-odd equivariance across variable `N`).
  - V18 Direct Hook (`apply_momentum_crash_shield_causal` / alias `apply_crash_shield`):
    Drop-in single-array `[T, N] float32` callable auto-discovered by `Opt-11` `models_v18_gpu.py`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from roles.rsi_20261115.rl_crypto_next.core_env import CryptoMarketBundle


# Canonical `CryptoMarketBundle.X_odd` / `X_even` channel indices (core_env.py)
CH_ODD_MOM6 = 2
CH_ODD_MOM18 = 3
CH_ODD_MOM42 = 4
CH_ODD_MOM126 = 5
CH_ODD_IDIO42 = 12
CH_ODD_F42 = 21
CH_ODD_PREM_E42 = 28
CH_ODD_LS_TOP = 32

CH_EVEN_OI_D42 = 8
CH_EVEN_PREM_ABS = 11
CH_EVEN_DISP_M42 = 14
CH_EVEN_DISP_F42 = 15
CH_EVEN_MKT_TURB = 20


@dataclass(frozen=True)
class MomentumCrashShieldConfig:
    """Strictly scale-down-only (`<= 1.0`), hard-C0 (`MaxNet <= 0.05`) configuration."""

    # Detector rolling horizons (4h bars)
    ic_fast_span: float = 10.0
    ic_slow_span: float = 60.0
    rebound_fast_span: float = 6.0
    trend_slow_span: float = 42.0
    mom_vol_fast_span: float = 18.0
    mom_vol_slow_span: float = 96.0
    beta_window: int = 42
    comom_corr_window: int = 36
    comom_chunk_size: int = 512
    tilt_ewma_span: float = 18.0

    # Composite hazard weights (non-negative, normalized internally)
    w_wl_rev: float = 0.34
    w_rebound_asym: float = 0.30
    w_crowding: float = 0.24
    w_squeeze_joint: float = 0.12

    # Asymmetric causal hazard envelope (fast attack, smooth release)
    attack_alpha: float = 0.45
    release_alpha: float = 0.14
    hazard_knee: float = 0.22
    squeeze_knee: float = 0.25
    extra_signal_lag: int = 0

    # Rotation & strictly scale-down-only exposure limits (NEVER > 1.0!)
    max_rotation_frac: float = 0.70
    rotation_reinvest_frac: float = 0.85
    max_single_pillar_weight: float = 0.65
    scale_floor: float = 0.55
    scale_power: float = 1.25
    mom_subspace_floor: float = 0.25
    carry_subspace_floor: float = 0.40
    enable_dual_subspace: bool = True
    squeeze_carry_discount: float = 0.75
    strict_gross_cap_vs_base: bool = True

    # Execution & turnover hygiene (calm bars stay transparent)
    rebalance_bars: int = 1
    ema_alpha: float = 1.0
    deadband: float = 0.0

    # Hard C0 constraints
    max_coin: float = 0.18
    max_gross: float = 2.0
    max_net: float = 0.05
    exact_zero_center: bool = False
    rel_share_cap: float | None = None

    def __post_init__(self) -> None:
        if not (0.0 < self.scale_floor <= 1.0):
            raise ValueError(f'scale_floor must be in (0, 1.0], got {self.scale_floor}')
        if not (0.0 <= self.mom_subspace_floor <= 1.0):
            raise ValueError(f'mom_subspace_floor must be in [0, 1.0], got {self.mom_subspace_floor}')
        if not (0.0 <= self.carry_subspace_floor <= 1.0):
            raise ValueError(f'carry_subspace_floor must be in [0, 1.0], got {self.carry_subspace_floor}')
        if not (0.0 <= self.max_rotation_frac <= 1.0):
            raise ValueError(f'max_rotation_frac must be in [0, 1.0], got {self.max_rotation_frac}')
        if not (0.0 <= self.rotation_reinvest_frac <= 1.0):
            raise ValueError(f'rotation_reinvest_frac must be in [0, 1.0], got {self.rotation_reinvest_frac}')
        if not (0.0 < self.max_single_pillar_weight <= 1.0):
            raise ValueError(f'max_single_pillar_weight must be in (0, 1.0], got {self.max_single_pillar_weight}')
        if not (0.0 <= self.hazard_knee < 0.99):
            raise ValueError(f'hazard_knee must be in [0, 0.99), got {self.hazard_knee}')
        if not (0.0 <= self.squeeze_knee < 0.99):
            raise ValueError(f'squeeze_knee must be in [0, 0.99), got {self.squeeze_knee}')
        if not (0.0 < self.attack_alpha <= 1.0 and 0.0 < self.release_alpha <= 1.0):
            raise ValueError('attack_alpha and release_alpha must be in (0, 1.0]')
        if self.extra_signal_lag < 0:
            raise ValueError(f'extra_signal_lag must be >= 0, got {self.extra_signal_lag}')
        if self.comom_chunk_size < 4:
            raise ValueError(f'comom_chunk_size must be >= 4, got {self.comom_chunk_size}')
        if self.max_net > 0.05 + 1e-12 or self.max_net < 0.0:
            raise ValueError(f'Hard C0 requires max_net in [0.0, 0.05], got {self.max_net}')
        if self.max_coin > 0.18 + 1e-12 or self.max_coin <= 0.0:
            raise ValueError(f'Hard C0 requires max_coin in (0.0, 0.18], got {self.max_coin}')
        if self.max_gross > 2.0 + 1e-12 or self.max_gross <= 0.0:
            raise ValueError(f'Hard C0 requires max_gross in (0.0, 2.0], got {self.max_gross}')
        w_sum = self.w_wl_rev + self.w_rebound_asym + self.w_crowding + self.w_squeeze_joint
        if min(self.w_wl_rev, self.w_rebound_asym, self.w_crowding, self.w_squeeze_joint) < 0.0 or w_sum <= 1e-12:
            raise ValueError('Detector weights must be non-negative with strictly positive sum')

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MomentumCrashHazardPanel:
    """Strictly causal, strictly sign-even (`0.00e+00`) diagnostic & control panel."""

    h_wl_rev: np.ndarray            # [T] float32 in [0, 1]
    h_rebound_asym: np.ndarray      # [T] float32 in [0, 1]
    h_crowding: np.ndarray          # [T] float32 in [0, 1]
    h_squeeze_joint: np.ndarray     # [T] float32 in [0, 1]
    hazard_raw: np.ndarray          # [T] float32 in [0, 1]
    hazard_env: np.ndarray          # [T] float32 in [0, 1] (fast-attack / slow-release)
    squeeze_env: np.ndarray         # [T] float32 in [0, 1] (fast-attack / slow-release)
    ramp: np.ndarray                # [T] float32 in [0, 1] (smoothstep above hazard_knee)
    squeeze_ramp: np.ndarray        # [T] float32 in [0, 1] (smoothstep above squeeze_knee)
    scale_mult: np.ndarray          # [T] float32 in [scale_floor, 1.0] (strictly <= 1.0)
    mom_subspace_mult: np.ndarray   # [T] float32 in [mom_subspace_floor, 1.0] (strictly <= 1.0)
    carry_subspace_mult: np.ndarray # [T] float32 in [carry_subspace_floor, 1.0] (strictly <= 1.0)
    comomentum: np.ndarray          # [T] float32 in [-1, 1] (universe-invariant exact joint-alive Lou-Polk)
    realized_mom_ic: np.ndarray     # [T] float32 in [-1, 1]
    mom_factor_ret: np.ndarray      # [T] float32 (sign-even)
    oi_availability: np.ndarray     # [T] float32 in [0, 1] (sign-even modality health)
    lsr_availability: np.ndarray    # [T] float32 in [0, 1] (sign-even modality health)
    slow_mom_signal: np.ndarray     # [T, N] float32 (sign-odd, dead-masked, demeaned)
    funding_signal: np.ndarray      # [T, N] float32 (sign-odd, dead-masked, demeaned)


# ==============================================================================
# Core Causal & Bit-Exact Sign-Symmetric Math Helpers
# ==============================================================================

def _clean_finite(arr: np.ndarray, alive: np.ndarray | None = None) -> np.ndarray:
    """Sanitize NaN/Inf to 0.0 (strictly sign-preserving) and optionally mask dead entries."""
    out = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if alive is not None:
        out = np.where(alive, out, 0.0)
    return out


def _xs_demean_np(x: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """Bit-exact sign-odd, coin-permutation equivariant cross-sectional demeaning over alive coins."""
    af = alive.astype(np.float64)
    na = np.maximum(np.sum(af, axis=1, keepdims=True), 1.0)
    xm = np.where(alive, np.asarray(x, dtype=np.float64), 0.0)
    mean = np.sum(xm, axis=1, keepdims=True) / na
    return np.where(alive, xm - mean, 0.0)


def _xs_corr_np(a: np.ndarray, b: np.ndarray, alive: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Bit-exact sign-even (for two odd inputs), coin-permutation invariant cross-sectional correlation."""
    ac = _xs_demean_np(a, alive)
    bc = _xs_demean_np(b, alive)
    dot = np.sum(ac * bc, axis=1)
    na2 = np.sum(ac * ac, axis=1)
    nb2 = np.sum(bc * bc, axis=1)
    cnt = np.sum(alive, axis=1)
    denom = np.sqrt(np.maximum(na2, 0.0) * np.maximum(nb2, 0.0)) + float(eps)
    valid = (cnt >= 2) & (na2 > 1e-18) & (nb2 > 1e-18)
    return np.where(valid, np.clip(dot / denom, -1.0, 1.0), 0.0)


def _ewma_1d_causal(x: np.ndarray, span: float) -> np.ndarray:
    """Strictly causal 1D EWMA (zero lookahead, bit-exact sign-preserving)."""
    arr = np.asarray(x, dtype=np.float64)
    T = len(arr)
    out = np.zeros(T, dtype=np.float64)
    if T == 0:
        return out
    alpha = 2.0 / (max(float(span), 1.0) + 1.0)
    one_m = 1.0 - alpha
    out[0] = arr[0]
    for t in range(1, T):
        out[t] = alpha * arr[t] + one_m * out[t - 1]
    return out


def _asymmetric_envelope_causal(x: np.ndarray, attack_alpha: float, release_alpha: float) -> np.ndarray:
    """Strictly causal fast-attack / slow-release envelope on sign-even hazard in [0, 1]."""
    arr = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    T = len(arr)
    out = np.zeros(T, dtype=np.float64)
    if T == 0:
        return out
    a_up = float(attack_alpha)
    a_dn = float(release_alpha)
    out[0] = a_up * arr[0]
    for t in range(1, T):
        prev = out[t - 1]
        cur = arr[t]
        a = a_up if cur > prev else a_dn
        out[t] = a * cur + (1.0 - a) * prev
    return np.clip(out, 0.0, 1.0)


def _smoothstep(u: np.ndarray) -> np.ndarray:
    """C1-smooth Hermite ramp in [0, 1] for u in [0, 1]."""
    c = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def _causal_ew_resid_np(ret1: np.ndarray, alive: np.ndarray, window: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal, BTC-absent-safe, bit-exact sign-odd EW market return and EW-beta residual."""
    T, N = ret1.shape
    af = alive.astype(np.float64)
    r = _clean_finite(ret1, alive)
    na = np.maximum(np.sum(af, axis=1, keepdims=True), 1.0)
    r_ew = np.sum(r, axis=1, keepdims=True) / na  # [T, 1] strictly sign-odd

    cs_a = np.zeros((T + 1, N), dtype=np.float64)
    cs_r = np.zeros((T + 1, N), dtype=np.float64)
    cs_m = np.zeros((T + 1, N), dtype=np.float64)
    cs_rm = np.zeros((T + 1, N), dtype=np.float64)
    cs_m2 = np.zeros((T + 1, N), dtype=np.float64)

    cs_a[1:] = np.cumsum(af, axis=0)
    cs_r[1:] = np.cumsum(r, axis=0)
    cs_m[1:] = np.cumsum(r_ew * af, axis=0)
    cs_rm[1:] = np.cumsum(r * r_ew * af, axis=0)
    cs_m2[1:] = np.cumsum((r_ew * r_ew) * af, axis=0)

    idx = np.arange(T)
    w = max(int(window), 4)
    st = np.maximum(0, idx - w + 1)
    cnt = np.maximum(cs_a[idx + 1] - cs_a[st], 1.0)
    mr = (cs_r[idx + 1] - cs_r[st]) / cnt
    mm = (cs_m[idx + 1] - cs_m[st]) / cnt
    cov_rm = (cs_rm[idx + 1] - cs_rm[st]) / cnt - mr * mm
    var_m = np.maximum((cs_m2[idx + 1] - cs_m2[st]) / cnt - mm * mm, 1e-8)

    # beta_ew is strictly sign-even: (-r)*(-r_ew) == r*r_ew
    min_obs = min(12.0, max(4.0, 0.4 * float(w)))
    beta_ew = np.where(alive & (cnt >= min_obs), np.clip(cov_rm / var_m, -0.5, 3.0), np.where(alive, 1.0, 0.0))
    r_id = np.where(alive, r - beta_ew * r_ew, 0.0)
    return r_ew[:, 0], r_id


def _causal_normalized_comomentum_np(
    r_id: np.ndarray,
    u_mom: np.ndarray,
    alive: np.ndarray,
    window: int = 36,
    chunk_size: int = 512,
) -> np.ndarray:
    """Chunked, memory-safe, exact joint-alive Lou-Polk Comomentum in [-1, +1] (bit-exact sign-even).

    For every bar t >= 1 and pair (i, j) with i != j, computes Pearson correlation strictly over
    bars in [max(0, t-window+1) .. t] where BOTH coin i and coin j are alive (exact even under
    asynchronous listings/delistings), with 22x lower peak RAM on u60 (<= 65 MB vs ~1.4 GB):
        CoMom[t] = (sum_{i != j} u_{t-1,i} u_{t-1,j} R_idio[t, i, j]) / (sum_{i != j} |u_{t-1,i} u_{t-1,j}|)
    Prefix causality is bit-exact (`0.00e+00`) because chunk boundaries are deterministic and
    each chunk's prefix sums depend strictly on indices <= t.
    """
    T, N = r_id.shape
    out = np.zeros(T, dtype=np.float64)
    if T <= 1 or N < 3:
        return out

    w = max(int(window), 4)
    chunk = max(int(chunk_size), 4)
    min_pair = min(6.0, max(3.0, 0.25 * float(w)))
    af = alive.astype(np.float64)
    r = _clean_finite(r_id, alive)
    ar = np.arange(N)

    # Precompute lagged unit-L2 momentum direction masked to joint-alive coins at bar t
    joint_alive = alive[1:] & alive[:-1]
    u_prev = np.where(joint_alive, u_mom[:-1], 0.0)
    u_prev_c = _xs_demean_np(u_prev, joint_alive)
    u_norm = np.sqrt(np.sum(u_prev_c * u_prev_c, axis=1, keepdims=True))
    u_unit_all = np.where(u_norm > 1e-12, u_prev_c / np.maximum(u_norm, 1e-12), 0.0)
    abs_sum_all = np.sum(np.abs(u_unit_all), axis=1)
    sq_sum_all = np.sum(u_unit_all * u_unit_all, axis=1)
    denom_all = np.maximum(abs_sum_all * abs_sum_all - sq_sum_all, 1e-8)
    ok_all = (np.sum(joint_alive, axis=1) >= 3) & (u_norm[:, 0] > 1e-12)

    for s0 in range(1, T, chunk):
        s1 = min(s0 + chunk, T)
        pad0 = max(0, s0 - w + 1)
        L = s1 - pad0

        af_c = af[pad0:s1]                                     # [L, N]
        r_c = r[pad0:s1]                                       # [L, N]
        r2_c = r_c * r_c                                       # [L, N]
        pa_c = af_c[:, :, None] * af_c[:, None, :]             # [L, N, N]

        cs_a = np.zeros((L + 1, N, N), dtype=np.float64)
        cs_rr = np.zeros((L + 1, N, N), dtype=np.float64)
        cs_ri = np.zeros((L + 1, N, N), dtype=np.float64)
        cs_ri2 = np.zeros((L + 1, N, N), dtype=np.float64)

        cs_a[1:] = np.cumsum(pa_c, axis=0)
        cs_rr[1:] = np.cumsum(r_c[:, :, None] * r_c[:, None, :], axis=0)
        # Joint-alive exact marginal sums for coin i conditioned on (i, j) both alive
        cs_ri[1:] = np.cumsum(r_c[:, :, None] * af_c[:, None, :], axis=0)
        cs_ri2[1:] = np.cumsum(r2_c[:, :, None] * af_c[:, None, :], axis=0)

        rel_end = np.arange(s0 - pad0, s1 - pad0)              # length C = s1 - s0
        rel_st = np.maximum(0, rel_end - w + 1)

        cnt_ij = cs_a[rel_end + 1] - cs_a[rel_st]              # [C, N, N]
        cnt_safe = np.maximum(cnt_ij, 1.0)
        e_rr = (cs_rr[rel_end + 1] - cs_rr[rel_st]) / cnt_safe
        m_i = (cs_ri[rel_end + 1] - cs_ri[rel_st]) / cnt_safe  # E[r_i | i,j alive]
        m_j = np.swapaxes(m_i, 1, 2)                           # E[r_j | i,j alive]
        v_i = np.maximum((cs_ri2[rel_end + 1] - cs_ri2[rel_st]) / cnt_safe - m_i * m_i, 1e-8)
        v_j = np.swapaxes(v_i, 1, 2)

        cov_ij = e_rr - m_i * m_j
        corr = np.clip(cov_ij / np.sqrt(v_i * v_j), -0.99, 0.99)
        valid_pair = (pa_c[rel_end] > 0.5) & (cnt_ij >= min_pair)
        corr = np.where(valid_pair, corr, 0.0)
        corr[:, ar, ar] = 0.0

        u_sl = u_unit_all[s0 - 1:s1 - 1]
        num = np.einsum('ti,tij,tj->t', u_sl, corr, u_sl)
        out[s0:s1] = np.where(
            ok_all[s0 - 1:s1 - 1],
            np.clip(num / denom_all[s0 - 1:s1 - 1], -1.0, 1.0),
            0.0,
        )

    return out


def project_c0_heavy_side_shield_np(
    w_t: np.ndarray,
    alive_t: np.ndarray,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    rel_share_cap: float | None = None,
    exact_zero_center: bool = False,
) -> np.ndarray:
    """Strictly sign-odd (`0.00e+00`), permutation-equivariant Heavy-Side Hard-C0 projection.

    Never expands gross exposure (`||w_out||_1 <= ||w_in||_1`), enforces `|w_i| <= max_coin`,
    `sum|w_i| <= max_gross`, `|sum w_i| <= 0.0` (if `exact_zero_center`) else `min(max_net, 0.05)`,
    and exact `0.0` on dead coins.
    """
    al = np.asarray(alive_t, dtype=bool)
    n_a = int(np.sum(al))
    if n_a == 0:
        return np.zeros_like(w_t, dtype=np.float64)

    w = _clean_finite(w_t, al).copy()
    lim_coin = min(float(max_coin), 0.18)
    lim_gross = min(float(max_gross), 2.0)
    lim_net = 0.0 if exact_zero_center else min(max(float(max_net), 0.0), 0.05)
    use_rel = (rel_share_cap is not None) and (float(rel_share_cap) > 0.0)

    for _ in range(4):
        w = np.clip(np.where(al, w, 0.0), -lim_coin, lim_coin)
        if use_rel:
            gc = float(np.sum(np.abs(w)))
            if gc > 1e-12:
                cap_v = min(lim_coin, float(rel_share_cap) * (16.0 / float(n_a)) * gc)
                w = np.clip(w, -cap_v, cap_v)
        pos = al & (w > 0.0)
        neg = al & (w < 0.0)
        sp = float(np.sum(w[pos]))
        sn = float(-np.sum(w[neg]))
        net = sp - sn
        if net > lim_net and sp > 1e-12:
            w[pos] *= max(sn + lim_net, 0.0) / sp
        elif net < -lim_net and sn > 1e-12:
            w[neg] *= max(sp + lim_net, 0.0) / sn

    w = np.clip(np.where(al, w, 0.0), -lim_coin, lim_coin)
    pos = al & (w > 0.0)
    neg = al & (w < 0.0)
    sp = float(np.sum(w[pos]))
    sn = float(-np.sum(w[neg]))
    net = sp - sn
    if net > lim_net and sp > 1e-12:
        w[pos] *= max(sn + lim_net, 0.0) / sp
    elif net < -lim_net and sn > 1e-12:
        w[neg] *= max(sp + lim_net, 0.0) / sn

    gross = float(np.sum(np.abs(w)))
    if gross > lim_gross:
        w *= lim_gross / max(gross, 1e-12)
    return np.where(al, w, 0.0)


def project_c0_heavy_side_shield_torch(
    w: torch.Tensor,
    alive: torch.Tensor,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    exact_zero_center: bool = False,
) -> torch.Tensor:
    """Bit-exact FP32 sign-odd, permutation-equivariant Heavy-Side Hard-C0 projection in PyTorch."""
    al = alive.to(dtype=torch.bool)
    af = al.to(dtype=w.dtype)
    out = torch.where(al, torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(w))
    lim_coin = min(float(max_coin), 0.18)
    lim_gross = min(float(max_gross), 2.0)
    lim_net = 0.0 if exact_zero_center else min(max(float(max_net), 0.0), 0.05)

    for _ in range(4):
        out = torch.clamp(out, -lim_coin, lim_coin) * af
        pos = torch.clamp(out, min=0.0)
        neg = torch.clamp(-out, min=0.0)
        sp = pos.sum(dim=-1, keepdim=True)
        sn = neg.sum(dim=-1, keepdim=True)
        net = sp - sn
        scale_pos = torch.where(
            (net > lim_net) & (sp > 1e-12),
            torch.clamp(sn + lim_net, min=0.0) / torch.clamp(sp, min=1e-12),
            torch.ones_like(sp),
        )
        scale_neg = torch.where(
            (net < -lim_net) & (sn > 1e-12),
            torch.clamp(sp + lim_net, min=0.0) / torch.clamp(sn, min=1e-12),
            torch.ones_like(sn),
        )
        out = pos * scale_pos - neg * scale_neg

    out = torch.clamp(out, -lim_coin, lim_coin) * af
    pos = torch.clamp(out, min=0.0)
    neg = torch.clamp(-out, min=0.0)
    sp = pos.sum(dim=-1, keepdim=True)
    sn = neg.sum(dim=-1, keepdim=True)
    net = sp - sn
    scale_pos = torch.where(
        (net > lim_net) & (sp > 1e-12),
        torch.clamp(sn + lim_net, min=0.0) / torch.clamp(sp, min=1e-12),
        torch.ones_like(sp),
    )
    scale_neg = torch.where(
        (net < -lim_net) & (sn > 1e-12),
        torch.clamp(sp + lim_net, min=0.0) / torch.clamp(sn, min=1e-12),
        torch.ones_like(sn),
    )
    out = pos * scale_pos - neg * scale_neg

    gross = out.abs().sum(dim=-1, keepdim=True)
    g_scale = torch.where(gross > lim_gross, lim_gross / torch.clamp(gross, min=1e-12), torch.ones_like(gross))
    return (out * g_scale) * af


# ==============================================================================
# 1. Strictly Causal Sign-Even Momentum-Crash & Crowding-Unwind Hazard Panel
# ==============================================================================

def compute_momentum_crash_hazard_panel(
    bundle: CryptoMarketBundle,
    cfg: MomentumCrashShieldConfig | None = None,
) -> MomentumCrashHazardPanel:
    """Compute the 4-detector strictly causal, bit-exact sign-even Momentum-Crash Hazard Panel."""
    c = cfg if cfg is not None else MomentumCrashShieldConfig()
    alive = np.asarray(bundle.alive, dtype=bool)
    T, N = alive.shape
    af = alive.astype(np.float64)
    na = np.maximum(np.sum(af, axis=1, keepdims=True), 1.0)

    ret1 = _clean_finite(bundle.ret1, alive)
    vol_ref = np.maximum(_clean_finite(bundle.vol_ref, alive), 0.005)
    v6 = np.maximum(_clean_finite(bundle.v6, alive), 0.005)
    xo = _clean_finite(bundle.X_odd, alive[:, :, None])
    xe = _clean_finite(bundle.X_even, alive[:, :, None])

    # Canonical sign-odd cross-sectional momentum & crowding vectors
    mom_fast = 0.55 * xo[:, :, CH_ODD_MOM6] + 0.45 * xo[:, :, CH_ODD_MOM18]
    mom_slow = 0.45 * xo[:, :, CH_ODD_MOM42] + 0.35 * xo[:, :, CH_ODD_MOM126] + 0.20 * xo[:, :, CH_ODD_IDIO42]
    f42_odd = xo[:, :, CH_ODD_F42]
    prem_e42 = xo[:, :, CH_ODD_PREM_E42]
    ls_top = xo[:, :, CH_ODD_LS_TOP]

    mom_slow_c = _xs_demean_np(mom_slow, alive)
    f42_c = _xs_demean_np(f42_odd, alive)

    # Unit-L1 & unit-L2 cross-sectional momentum portfolio weights (strictly sign-odd)
    l1_m = np.sum(np.abs(mom_slow_c), axis=1, keepdims=True)
    w_mom = np.where(l1_m > 1e-12, mom_slow_c / np.maximum(l1_m, 1e-12), 0.0)
    l2_m = np.sqrt(np.sum(mom_slow_c * mom_slow_c, axis=1, keepdims=True))
    u_mom = np.where(l2_m > 1e-12, mom_slow_c / np.maximum(l2_m, 1e-12), 0.0)

    # Strictly causal 1-bar realized momentum factor return & cross-sectional IC (bit-exact sign-even)
    mom_factor_ret = np.zeros(T, dtype=np.float64)
    realized_ic = np.zeros(T, dtype=np.float64)
    if T > 1:
        joint_alive = alive[1:] & alive[:-1]
        w_prev = np.where(joint_alive, w_mom[:-1], 0.0)
        w_prev_c = _xs_demean_np(w_prev, joint_alive)
        l1_prev = np.sum(np.abs(w_prev_c), axis=1, keepdims=True)
        w_prev_u = np.where(l1_prev > 1e-12, w_prev_c / np.maximum(l1_prev, 1e-12), 0.0)
        mom_factor_ret[1:] = np.sum(w_prev_u * ret1[1:], axis=1)

        z_ret = np.where(joint_alive, ret1[1:] / np.maximum(vol_ref[:-1], 0.005), 0.0)
        realized_ic[1:] = _xs_corr_np(mom_slow_c[:-1], z_ret, joint_alive)

    # ---- Detector 1: Winner-Loser Correlation Breakdown, Fast/Slow Whip & 1-Bar Shock Gap ----
    ic_fast = _ewma_1d_causal(realized_ic, c.ic_fast_span)
    ic_slow = _ewma_1d_causal(realized_ic, c.ic_slow_span)
    align_fs = _xs_corr_np(mom_slow, mom_fast, alive)

    mvol_fast = np.sqrt(np.maximum(_ewma_1d_causal(mom_factor_ret * mom_factor_ret, c.mom_vol_fast_span), 1e-10))
    mvol_slow = np.sqrt(np.maximum(_ewma_1d_causal(mom_factor_ret * mom_factor_ret, c.mom_vol_slow_span), 1e-10))
    mvol_slow_prev = np.concatenate([[max(float(mvol_slow[0]), 0.005) if T > 0 else 0.005], np.maximum(mvol_slow[:-1], 0.002)])
    # Single-bar extreme momentum crash z-score (strictly sign-even, strictly zero on calm bars!)
    z_crash_1b = np.maximum(-mom_factor_ret, 0.0) / np.maximum(mvol_slow_prev, 0.002)
    b_shock_1b = np.maximum(z_crash_1b - 2.2, 0.0) * np.maximum(-realized_ic, 0.0)

    b_ic_neg = np.maximum(-ic_fast, 0.0)
    b_ic_drop = np.maximum(ic_slow - ic_fast - 0.05, 0.0)
    b_whip = np.maximum(-align_fs - 0.05, 0.0)
    h_wl_rev = np.tanh(2.4 * b_ic_neg + 1.6 * b_ic_drop + 1.15 * b_whip + 0.55 * b_shock_1b)

    # ---- Detector 2: Rebound-Vol Asymmetry & Sign-Symmetric Daniel-Moskowitz Snapback ----
    r_ew, r_id = _causal_ew_resid_np(ret1, alive, window=c.beta_window)
    ew_sd = np.sqrt(np.maximum(_ewma_1d_causal(r_ew * r_ew, c.trend_slow_span), 1e-8))
    trend_ew = _ewma_1d_causal(r_ew, c.trend_slow_span) / ew_sd
    trend_prev = np.concatenate([[0.0], trend_ew[:-1]])
    rebound_fast = _ewma_1d_causal(r_ew, c.rebound_fast_span) / ew_sd

    snap_opp = np.maximum(-trend_prev * rebound_fast, 0.0)  # bit-exact sign-even

    f_dn2 = np.minimum(mom_factor_ret, 0.0) ** 2
    f_up2 = np.maximum(mom_factor_ret, 0.0) ** 2
    v_dn = _ewma_1d_causal(f_dn2, c.mom_vol_fast_span)
    v_up = _ewma_1d_causal(f_up2, c.mom_vol_fast_span)
    asym_ratio = (v_dn - v_up) / (v_dn + v_up + 1e-10)
    asym_pos = np.maximum(asym_ratio - 0.08, 0.0)

    mvol_exp = np.maximum(mvol_fast / mvol_slow - 1.15, 0.0)

    v_ratio_xs = np.sum((v6 / vol_ref) * af, axis=1) / na[:, 0]
    v_surge = np.maximum(v_ratio_xs - 1.15, 0.0)

    h_rebound_asym = np.tanh(
        1.5 * asym_pos * (1.0 + 1.2 * mvol_exp + 0.8 * v_surge)
        + 1.6 * snap_opp * (0.45 + asym_pos + 0.7 * v_surge)
        + 0.45 * np.maximum(mvol_exp - 0.20, 0.0) * (0.3 + asym_pos)
    )

    # ---- Detector 3: Chunked Exact Joint-Alive Lou-Polk Comomentum + Availability-Aware Crowding ----
    comom = _causal_normalized_comomentum_np(
        r_id, u_mom, alive, window=c.comom_corr_window, chunk_size=c.comom_chunk_size
    )
    # Strictly causal, bit-exact sign-even modality availability indicators (Opt-13 missing-OI resilience!)
    e_fund = np.sum(np.abs(f42_odd) * af, axis=1) / na[:, 0]
    e_prem = np.sum(np.abs(prem_e42) * af, axis=1) / na[:, 0]
    e_ls = np.sum(np.abs(ls_top) * af, axis=1) / na[:, 0]
    e_oi = np.sum(np.abs(xe[:, :, CH_EVEN_OI_D42]) * af, axis=1) / na[:, 0]

    a_fund = np.clip(_ewma_1d_causal(e_fund, 12.0) / 0.015, 0.0, 1.0)
    a_prem = np.clip(_ewma_1d_causal(e_prem, 12.0) / 0.015, 0.0, 1.0)
    a_ls = np.clip(_ewma_1d_causal(e_ls, 12.0) / 0.015, 0.0, 1.0)
    a_oi = np.clip(_ewma_1d_causal(e_oi, 12.0) / 0.015, 0.0, 1.0)

    wf = 0.50 * a_fund
    wp = 0.30 * a_prem
    wl = 0.20 * a_ls
    w_cr_sum = np.maximum(wf + wp + wl, 1e-8)
    crowd_vec = (
        wf[:, None] * f42_odd + wp[:, None] * prem_e42 + wl[:, None] * ls_top
    ) / w_cr_sum[:, None]
    mom_crowd_align = np.maximum(_xs_corr_np(mom_slow, crowd_vec, alive), 0.0)

    mom_disp = np.sqrt(np.sum((mom_slow_c * mom_slow_c) * af, axis=1) / na[:, 0])
    disp_m_ev = np.sum(xe[:, :, CH_EVEN_DISP_M42] * af, axis=1) / na[:, 0]
    disp_f_ev = np.sum(xe[:, :, CH_EVEN_DISP_F42] * af, axis=1) / na[:, 0]
    oi_build_raw = np.sum(np.maximum(xe[:, :, CH_EVEN_OI_D42], 0.0) * af, axis=1) / na[:, 0]
    prem_abs_xs = np.sum(np.maximum(xe[:, :, CH_EVEN_PREM_ABS], 0.0) * af, axis=1) / na[:, 0]
    # Seamless missing-OI fallback: blend in sign-even vol-surge + basis-extremity when OI is absent
    oi_proxy = np.clip(0.55 * v_surge + 0.45 * prem_abs_xs, 0.0, 1.0)
    oi_eff = a_oi * oi_build_raw + (1.0 - a_oi) * oi_proxy

    crowd_disp = np.maximum(mom_disp - 0.32, 0.0) + 0.5 * np.maximum(disp_m_ev, 0.0) + 0.5 * np.maximum(disp_f_ev, 0.0)
    comom_pos = np.maximum(comom - 0.12, 0.0)
    h_crowding = np.tanh(
        1.85 * comom_pos * (0.70 + 0.80 * mom_crowd_align + 0.60 * oi_eff)
        + 1.05 * mom_crowd_align * (0.35 * crowd_disp + 0.65 * oi_eff)
    )

    # ---- Detector 4: Joint Funding-Momentum Squeeze Hazard (h_squeeze_joint) ----
    fund_ret_opp = np.zeros(T, dtype=np.float64)
    if T > 1:
        joint_alive = alive[1:] & alive[:-1]
        z_ret = np.where(joint_alive, ret1[1:] / np.maximum(vol_ref[:-1], 0.005), 0.0)
        fund_ret_opp[1:] = np.maximum(_xs_corr_np(f42_c[:-1], z_ret, joint_alive), 0.0)
    fund_sq_ewma = _ewma_1d_causal(fund_ret_opp, c.ic_fast_span)
    mkt_turb = np.sum(np.maximum(xe[:, :, CH_EVEN_MKT_TURB], 0.0) * af, axis=1) / na[:, 0]
    h_squeeze_joint = np.tanh(
        2.2 * np.maximum(fund_sq_ewma - 0.06, 0.0) * (0.60 + 0.80 * v_surge + 0.60 * mkt_turb + 0.60 * oi_eff)
    )

    w_tot = c.w_wl_rev + c.w_rebound_asym + c.w_crowding + c.w_squeeze_joint
    hazard_raw = np.clip(
        (
            c.w_wl_rev * h_wl_rev
            + c.w_rebound_asym * h_rebound_asym
            + c.w_crowding * h_crowding
            + c.w_squeeze_joint * h_squeeze_joint
        ) / w_tot,
        0.0,
        1.0,
    )

    if c.extra_signal_lag > 0:
        lag = min(int(c.extra_signal_lag), T)
        h_wl_rev = np.concatenate([np.zeros(lag), h_wl_rev[:-lag]])
        h_rebound_asym = np.concatenate([np.zeros(lag), h_rebound_asym[:-lag]])
        h_crowding = np.concatenate([np.zeros(lag), h_crowding[:-lag]])
        h_squeeze_joint = np.concatenate([np.zeros(lag), h_squeeze_joint[:-lag]])
        hazard_raw = np.concatenate([np.zeros(lag), hazard_raw[:-lag]])

    hazard_env = _asymmetric_envelope_causal(hazard_raw, c.attack_alpha, c.release_alpha)
    squeeze_env = _asymmetric_envelope_causal(h_squeeze_joint, c.attack_alpha, c.release_alpha)

    ramp = _smoothstep((hazard_env - c.hazard_knee) / max(1.0 - c.hazard_knee, 1e-6))
    squeeze_ramp = _smoothstep((squeeze_env - c.squeeze_knee) / max(1.0 - c.squeeze_knee, 1e-6))

    # Strictly scale-down-only multipliers in [floor, 1.0] (ZERO leverage > 1.0!)
    scale_mult = np.clip(1.0 - (1.0 - c.scale_floor) * (ramp ** c.scale_power), c.scale_floor, 1.0)
    mom_subspace_mult = np.clip(1.0 - (1.0 - c.mom_subspace_floor) * ramp, c.mom_subspace_floor, 1.0)
    carry_subspace_mult = np.clip(1.0 - (1.0 - c.carry_subspace_floor) * squeeze_ramp, c.carry_subspace_floor, 1.0)

    return MomentumCrashHazardPanel(
        h_wl_rev=h_wl_rev.astype(np.float32),
        h_rebound_asym=h_rebound_asym.astype(np.float32),
        h_crowding=h_crowding.astype(np.float32),
        h_squeeze_joint=h_squeeze_joint.astype(np.float32),
        hazard_raw=hazard_raw.astype(np.float32),
        hazard_env=hazard_env.astype(np.float32),
        squeeze_env=squeeze_env.astype(np.float32),
        ramp=ramp.astype(np.float32),
        squeeze_ramp=squeeze_ramp.astype(np.float32),
        scale_mult=scale_mult.astype(np.float32),
        mom_subspace_mult=mom_subspace_mult.astype(np.float32),
        carry_subspace_mult=carry_subspace_mult.astype(np.float32),
        comomentum=comom.astype(np.float32),
        realized_mom_ic=realized_ic.astype(np.float32),
        mom_factor_ret=mom_factor_ret.astype(np.float32),
        oi_availability=a_oi.astype(np.float32),
        lsr_availability=a_ls.astype(np.float32),
        slow_mom_signal=mom_slow_c.astype(np.float32),
        funding_signal=f42_c.astype(np.float32),
    )


# ==============================================================================
# 2. Mode A: Multi-Pillar Smooth Factor-Rotation Shield (Scale-Down-Only + C0)
# ==============================================================================

def apply_momentum_crash_pillar_rotation(
    bundle: CryptoMarketBundle,
    pillars: dict[str, np.ndarray],
    *,
    base_pillar_weights: dict[str, float] | None = None,
    pillar_roles: dict[str, str] | None = None,
    cfg: MomentumCrashShieldConfig | None = None,
    hazard_panel: MomentumCrashHazardPanel | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Rotate weight smoothly away from vulnerable momentum pillars toward orthogonal Carry/Basis/Non-Basis."""
    if not pillars:
        raise ValueError('pillars must be a non-empty dict of [T, N] weight matrices')

    c = cfg if cfg is not None else MomentumCrashShieldConfig()
    panel = hazard_panel if hazard_panel is not None else compute_momentum_crash_hazard_panel(bundle, c)

    names = sorted(pillars.keys())
    P = len(names)
    alive = np.asarray(bundle.alive, dtype=bool)
    T, N = alive.shape

    mats = np.stack([_clean_finite(pillars[k], alive) for k in names], axis=0)
    if mats.shape != (P, T, N):
        raise ValueError(f'All pillar matrices must have shape ({T}, {N}), got {mats.shape}')

    if base_pillar_weights is None:
        pi = np.full(P, 1.0 / float(P), dtype=np.float64)
    else:
        raw_pi = np.array([max(float(base_pillar_weights.get(k, 0.0)), 0.0) for k in names], dtype=np.float64)
        s_pi = float(np.sum(raw_pi))
        if s_pi <= 1e-12:
            raise ValueError('base_pillar_weights must have positive sum')
        pi = raw_pi / max(s_pi, 1.0)

    roles = [str((pillar_roles or {}).get(k, 'auto')).lower() for k in names]
    valid_roles = {'momentum', 'carry', 'basis', 'nonbasis', 'auto'}
    for k, r in zip(names, roles):
        if r not in valid_roles:
            raise ValueError(f'Invalid role {r!r} for pillar {k!r}; expected one of {sorted(valid_roles)}')

    slow_mom = panel.slow_mom_signal.astype(np.float64)
    fund_sig = panel.funding_signal.astype(np.float64)
    tau_mom = np.zeros((P, T), dtype=np.float64)
    tau_fund = np.zeros((P, T), dtype=np.float64)
    for p_i in range(P):
        c_m = np.maximum(_xs_corr_np(mats[p_i], slow_mom, alive), 0.0)
        c_f = np.maximum(-_xs_corr_np(mats[p_i], fund_sig, alive), 0.0)
        tau_mom[p_i] = _ewma_1d_causal(c_m, c.tilt_ewma_span)
        tau_fund[p_i] = _ewma_1d_causal(c_f, c.tilt_ewma_span)

    ramp = panel.ramp.astype(np.float64)
    scale_mult = panel.scale_mult.astype(np.float64)
    h_sq = panel.squeeze_env.astype(np.float64)

    vuln = np.zeros((P, T), dtype=np.float64)
    safe = np.zeros((P, T), dtype=np.float64)
    for p_i, role in enumerate(roles):
        tm = tau_mom[p_i]
        tf = tau_fund[p_i]
        if role == 'momentum':
            vuln[p_i] = np.clip(0.55 + 0.45 * tm, 0.55, 1.0)
            safe[p_i] = 0.0
        elif role == 'carry':
            vuln[p_i] = np.clip(0.30 * tm + 0.70 * h_sq * (0.4 + 0.6 * tf), 0.0, 0.90)
            safe[p_i] = np.clip((1.0 - tm) * (1.0 - c.squeeze_carry_discount * h_sq), 0.0, 1.0)
        elif role in ('basis', 'nonbasis'):
            vuln[p_i] = np.clip(0.20 * tm, 0.0, 0.25)
            safe[p_i] = np.clip(1.0 - 0.5 * tm, 0.25, 1.0)
        else:
            vuln[p_i] = np.clip(tm + 0.55 * h_sq * tf, 0.0, 1.0)
            safe[p_i] = np.clip((1.0 - tm) * (1.0 - c.squeeze_carry_discount * h_sq * tf), 0.0, 1.0)

    alloc_rot = np.zeros((P, T), dtype=np.float64)
    alloc_final = np.zeros((P, T), dtype=np.float64)
    pi_sum = float(np.sum(pi))

    for t in range(T):
        rt = ramp[t]
        if rt <= 1e-12:
            alloc_rot[:, t] = pi
            alloc_final[:, t] = pi * scale_mult[t]
            continue

        shed = pi * c.max_rotation_frac * rt * vuln[:, t]
        rem = pi - shed
        total_shed = float(np.sum(shed))

        cap_raw = pi * (1.0 - vuln[:, t]) * safe[:, t]
        headroom = np.maximum(c.max_single_pillar_weight - rem, 0.0)
        cap = np.where(headroom > 1e-12, cap_raw, 0.0)
        cap_sum = float(np.sum(cap))

        if cap_sum > 1e-12 and total_shed > 1e-12:
            absorb = min(1.0, cap_sum / max(0.15 * pi_sum, 1e-8))
            reinvest_budget = c.rotation_reinvest_frac * absorb * total_shed
            add = np.minimum(reinvest_budget * (cap / cap_sum), headroom)
        else:
            add = np.zeros(P, dtype=np.float64)

        w_rot = rem + add
        s_rot = float(np.sum(w_rot))
        if s_rot > pi_sum + 1e-12:
            w_rot *= pi_sum / s_rot

        alloc_rot[:, t] = w_rot
        alloc_final[:, t] = w_rot * scale_mult[t]

    raw_blend = np.einsum('pt,ptn->tn', alloc_final, mats)
    any_input_active = np.any(np.abs(mats) > 1e-12, axis=(0, 2))
    pillar_gross = np.sum(np.abs(mats), axis=2)
    base_avg_gross = np.einsum('p,pt->t', pi, pillar_gross)

    out = np.zeros((T, N), dtype=np.float32)
    w_prev = np.zeros(N, dtype=np.float64)
    reb = max(int(c.rebalance_bars), 1)
    alpha = float(c.ema_alpha)
    db = float(c.deadband)
    t_anchor: int | None = None
    gross_cap_ratio = np.ones(T, dtype=np.float64)

    for t in range(T):
        al_t = alive[t]
        if (not np.any(al_t)) or (not any_input_active[t]):
            w_prev[:] = 0.0
            continue

        if t_anchor is None:
            t_anchor = t
        is_reb = ((t - t_anchor) % reb) == 0

        w_tgt = np.where(al_t, raw_blend[t], 0.0)
        if c.strict_gross_cap_vs_base:
            g_cur = float(np.sum(np.abs(w_tgt)))
            g_lim = float(base_avg_gross[t] * scale_mult[t])
            if g_cur > g_lim + 1e-12 and g_cur > 1e-12:
                ratio = g_lim / g_cur
                gross_cap_ratio[t] = ratio
                w_tgt = w_tgt * ratio

        if not is_reb:
            if ramp[t] > 0.15:
                w_cand = 0.5 * w_tgt + 0.5 * np.where(al_t, w_prev, 0.0)
                w_prev = project_c0_heavy_side_shield_np(
                    w_cand,
                    al_t,
                    max_coin=c.max_coin,
                    max_net=c.max_net,
                    max_gross=c.max_gross,
                    rel_share_cap=c.rel_share_cap,
                    exact_zero_center=c.exact_zero_center,
                )
            else:
                w_prev = np.where(al_t, w_prev, 0.0)
                lim_net = 0.0 if c.exact_zero_center else min(max(float(c.max_net), 0.0), 0.05)
                if abs(float(np.sum(w_prev))) > lim_net + 1e-12:
                    # A coin halted/delisted off-rebalance and pushed |net| > lim_net -> restore Hard C0!
                    w_prev = project_c0_heavy_side_shield_np(
                        w_prev,
                        al_t,
                        max_coin=c.max_coin,
                        max_net=c.max_net,
                        max_gross=c.max_gross,
                        rel_share_cap=None,
                        exact_zero_center=c.exact_zero_center,
                    )
            out[t] = w_prev.astype(np.float32)
            continue

        if db > 0.0:
            bypass = (ramp[t] > 0.05) & (np.abs(w_tgt) < np.abs(w_prev))
            w_cand = np.where((np.abs(w_tgt - w_prev) < db) & (~bypass), w_prev, w_tgt)
        else:
            w_cand = w_tgt

        w_mix = w_cand if alpha >= 1.0 - 1e-12 else (alpha * w_cand + (1.0 - alpha) * np.where(al_t, w_prev, 0.0))
        w_prev = project_c0_heavy_side_shield_np(
            w_mix,
            al_t,
            max_coin=c.max_coin,
            max_net=c.max_net,
            max_gross=c.max_gross,
            rel_share_cap=c.rel_share_cap,
            exact_zero_center=c.exact_zero_center,
        )
        out[t] = w_prev.astype(np.float32)

    diagnostics: dict[str, Any] = {
        'pillar_names': names,
        'pillar_roles': roles,
        'base_pillar_weights': pi.astype(np.float32),
        'alloc_rot': alloc_rot.astype(np.float32),
        'alloc_final': alloc_final.astype(np.float32),
        'total_alloc': np.sum(alloc_final, axis=0).astype(np.float32),
        'tau_mom': tau_mom.astype(np.float32),
        'tau_fund': tau_fund.astype(np.float32),
        'vuln': vuln.astype(np.float32),
        'safe': safe.astype(np.float32),
        'gross_cap_ratio': gross_cap_ratio.astype(np.float32),
        'hazard_panel': panel,
    }
    return out, diagnostics


# ==============================================================================
# 3. Mode B: 2D Gram-Schmidt Orthogonal Surgical Shield (Single Portfolio)
# ==============================================================================

def apply_momentum_crash_shield_single(
    bundle: CryptoMarketBundle,
    weights_in: np.ndarray,
    *,
    ortho_backup_weights: np.ndarray | None = None,
    cfg: MomentumCrashShieldConfig | None = None,
    hazard_panel: MomentumCrashHazardPanel | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Surgically damp vulnerable positive-momentum (& squeeze-vulnerable carry) subspaces (<= 1.0).

    Performs strictly sign-odd 2D Gram-Schmidt decomposition over alive coins:
        e1 = normalize(m_slow_t)                                 [Momentum axis, sign-odd]
        e2 = normalize((-f42_t) - <-f42_t, e1> * e1)             [Carry_perp_Mom axis, sign-odd]
        W_t = W_mom + W_carry_perp + W_basis_nonbasis
    - During pure momentum crashes (`ramp > 0, squeeze_ramp == 0`): damps ONLY positive W_mom,
      leaving orthogonal Carry AND Basis/Non-Basis completely intact!
    - During funding-carry squeezes (`squeeze_ramp > 0`): ALSO damps positive W_carry_perp,
      preserving pure Basis/Non-Basis residual!
    - Guarantees exact Pythagorean L2 non-expansion (`||W_surg||_2 <= ||W_in||_2`), explicit
      L1 gross non-expansion (`||W_out||_1 <= ||W_in||_1`), exact `0.00e+00` FP32 sign-oddness,
      and Hard-C0 (`MaxNet <= 0.05` / `ExactZC 0.0000`).
    """
    c = cfg if cfg is not None else MomentumCrashShieldConfig()
    panel = hazard_panel if hazard_panel is not None else compute_momentum_crash_hazard_panel(bundle, c)

    alive = np.asarray(bundle.alive, dtype=bool)
    T, N = alive.shape
    w_in = _clean_finite(weights_in, alive)
    if w_in.shape != (T, N):
        raise ValueError(f'weights_in must have shape ({T}, {N}), got {w_in.shape}')

    w_bk = _clean_finite(ortho_backup_weights, alive) if ortho_backup_weights is not None else None
    if w_bk is not None and w_bk.shape != (T, N):
        raise ValueError(f'ortho_backup_weights must have shape ({T}, {N}), got {w_bk.shape}')

    m_sig = panel.slow_mom_signal.astype(np.float64)
    f_sig = panel.funding_signal.astype(np.float64)
    ramp = panel.ramp.astype(np.float64)
    sq_ramp = panel.squeeze_ramp.astype(np.float64)
    scale_mult = panel.scale_mult.astype(np.float64)
    d_mom = panel.mom_subspace_mult.astype(np.float64)
    d_carry = panel.carry_subspace_mult.astype(np.float64)

    out = np.zeros((T, N), dtype=np.float32)
    beta_mom_arr = np.zeros(T, dtype=np.float64)
    beta_carry_arr = np.zeros(T, dtype=np.float64)
    mom_share_arr = np.zeros(T, dtype=np.float64)
    carry_share_arr = np.zeros(T, dtype=np.float64)
    eff_gross_mult = np.ones(T, dtype=np.float64)

    for t in range(T):
        al_t = alive[t]
        wt = w_in[t]
        g_in = float(np.sum(np.abs(wt)))
        if (not np.any(al_t)) or (g_in <= 1e-12):
            continue

        af_t = al_t.astype(np.float64)
        n_a = max(float(np.sum(af_t)), 1.0)
        w_c = np.where(al_t, wt - float(np.sum(wt)) / n_a, 0.0)
        w2 = float(np.sum(w_c * w_c))

        # Axis 1: Unit Momentum direction e1 (sign-odd)
        mt = m_sig[t]
        m2 = float(np.sum(mt * mt))
        if m2 > 1e-12 and w2 > 1e-12:
            e1 = np.where(al_t, mt / np.sqrt(m2), 0.0)
            c1 = float(np.sum(w_c * e1))  # bit-exact sign-even!
            beta_m = c1 / np.sqrt(m2)
            w_par1 = c1 * e1
            mom_share = (c1 * c1) / w2
        else:
            e1 = np.zeros(N, dtype=np.float64)
            c1 = 0.0
            beta_m = 0.0
            w_par1 = np.zeros(N, dtype=np.float64)
            mom_share = 0.0

        # Axis 2: Orthogonalized Short-Funding Carry direction e2 perp e1 (sign-odd)
        c2 = 0.0
        w_par2 = np.zeros(N, dtype=np.float64)
        carry_share = 0.0
        if c.enable_dual_subspace and w2 > 1e-12:
            f_carry = np.where(al_t, -f_sig[t], 0.0)
            q2 = np.where(al_t, f_carry - float(np.sum(f_carry * e1)) * e1, 0.0)
            q2_norm2 = float(np.sum(q2 * q2))
            if q2_norm2 > 1e-12:
                e2 = q2 / np.sqrt(q2_norm2)
                c2 = float(np.sum(w_c * e2))  # bit-exact sign-even!
                w_par2 = c2 * e2
                carry_share = (c2 * c2) / w2

        beta_mom_arr[t] = beta_m
        beta_carry_arr[t] = c2
        mom_share_arr[t] = min(max(mom_share, 0.0), 1.0)
        carry_share_arr[t] = min(max(carry_share, 0.0), 1.0)

        w_surg = wt.copy()
        if c1 > 0.0 and ramp[t] > 1e-12:
            w_surg = w_surg - (1.0 - d_mom[t]) * w_par1
        if c.enable_dual_subspace and c2 > 0.0 and sq_ramp[t] > 1e-12:
            w_surg = w_surg - (1.0 - d_carry[t]) * w_par2

        # Optional smooth rotation into orthogonal backup sleeve (strictly convex <= 1.0)
        if w_bk is not None and ramp[t] > 1e-12:
            bk_t = w_bk[t]
            g_bk = float(np.sum(np.abs(bk_t)))
            if g_bk > 1e-12:
                bk_matched = bk_t * (g_in / g_bk)
                rot_w = c.max_rotation_frac * c.rotation_reinvest_frac * ramp[t] * (0.35 + 0.65 * mom_share_arr[t])
                rot_w = min(max(rot_w, 0.0), c.max_rotation_frac)
                w_surg = (1.0 - rot_w) * w_surg + rot_w * bk_matched

        # Aggregate scale-down-only ceiling <= 1.0
        w_scaled = w_surg * scale_mult[t]

        # Enforce strict L1 gross non-expansion (`<= g_in * scale_mult[t] <= g_in`)
        g_cur = float(np.sum(np.abs(w_scaled)))
        g_ceil = g_in * scale_mult[t] if c.strict_gross_cap_vs_base else g_in
        if g_cur > g_ceil + 1e-12 and g_cur > 1e-12:
            w_scaled = w_scaled * (g_ceil / g_cur)

        w_proj = project_c0_heavy_side_shield_np(
            w_scaled,
            al_t,
            max_coin=c.max_coin,
            max_net=c.max_net,
            max_gross=c.max_gross,
            rel_share_cap=c.rel_share_cap,
            exact_zero_center=c.exact_zero_center,
        )
        g_out = float(np.sum(np.abs(w_proj)))
        eff_gross_mult[t] = g_out / max(g_in, 1e-12)
        out[t] = w_proj.astype(np.float32)

    diagnostics: dict[str, Any] = {
        'beta_mom': beta_mom_arr.astype(np.float32),
        'beta_carry_perp': beta_carry_arr.astype(np.float32),
        'mom_energy_share': mom_share_arr.astype(np.float32),
        'carry_energy_share': carry_share_arr.astype(np.float32),
        'eff_gross_mult': eff_gross_mult.astype(np.float32),
        'hazard_panel': panel,
    }
    return out, diagnostics


def apply_momentum_crash_shield_causal(
    bundle: CryptoMarketBundle,
    weights_4h: np.ndarray,
    *,
    cfg: MomentumCrashShieldConfig | None = None,
    ortho_backup_weights: np.ndarray | None = None,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    exact_zero_center: bool = False,
    **_: Any,
) -> np.ndarray:
    """Direct V18 drop-in hook (auto-discovered by `Opt-11` `models_v18_gpu.py`) returning `[T, N] float32`."""
    base_cfg = cfg if cfg is not None else DEFAULT_BENCH_PRESETS['MCS_Surgical_Single_C0']
    eff_cfg = replace(
        base_cfg,
        max_coin=min(float(max_coin), 0.18),
        max_net=0.0 if exact_zero_center else min(max(float(max_net), 0.0), 0.05),
        max_gross=min(float(max_gross), 2.0),
        exact_zero_center=bool(exact_zero_center),
    )
    w_out, _ = apply_momentum_crash_shield_single(
        bundle,
        weights_4h,
        ortho_backup_weights=ortho_backup_weights,
        cfg=eff_cfg,
    )
    return w_out


# Alias matching Opt-11 secondary discovery name
apply_crash_shield = apply_momentum_crash_shield_causal


def summarize_shield_attribution(
    diag: dict[str, Any],
    *,
    oos_start_idx: int = 0,
    w_base: np.ndarray | None = None,
    w_shield: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize detector activation shares, calm-bar transparency, rotation deltas, and turnover impact."""
    hp: MomentumCrashHazardPanel = diag['hazard_panel']
    sl = slice(int(oos_start_idx), None)
    ramp = hp.ramp[sl]
    scale = hp.scale_mult[sl]

    dets = {
        'wl_rev': hp.h_wl_rev[sl],
        'rebound_asym': hp.h_rebound_asym[sl],
        'crowding': hp.h_crowding[sl],
        'squeeze_joint': hp.h_squeeze_joint[sl],
    }
    det_sum = np.maximum(sum(dets.values()), 1e-8)
    active = ramp > 0.05
    if np.any(active):
        det_share = {k: round(float(np.mean(v[active] / det_sum[active])), 4) for k, v in dets.items()}
    else:
        det_share = {k: 0.0 for k in dets}

    out: dict[str, Any] = {
        'calm_bar_frac': round(float(np.mean(ramp <= 1e-6)), 4),
        'active_bar_frac': round(float(np.mean(active)), 4),
        'mean_hazard_env': round(float(np.mean(hp.hazard_env[sl])), 4),
        'p95_hazard_env': round(float(np.percentile(hp.hazard_env[sl], 95)) if len(ramp) > 0 else 0.0, 4),
        'mean_scale_mult': round(float(np.mean(scale)), 4),
        'min_scale_mult': round(float(np.min(scale)) if len(scale) > 0 else 1.0, 4),
        'max_scale_mult': round(float(np.max(scale)) if len(scale) > 0 else 1.0, 4),
        'mean_oi_availability': round(float(np.mean(hp.oi_availability[sl])) if len(ramp) > 0 else 0.0, 4),
        'mean_lsr_availability': round(float(np.mean(hp.lsr_availability[sl])) if len(ramp) > 0 else 0.0, 4),
        'detector_share_on_active_bars': det_share,
    }
    if 'pillar_names' in diag and 'alloc_final' in diag:
        names = diag['pillar_names']
        alloc = diag['alloc_final'][:, sl]
        base_pi = diag['base_pillar_weights']
        out['pillar_mean_alloc'] = {names[i]: round(float(np.mean(alloc[i])), 4) for i in range(len(names))}
        out['pillar_min_alloc'] = {names[i]: round(float(np.min(alloc[i])), 4) for i in range(len(names))}
        out['pillar_max_rotation_delta'] = {
            names[i]: round(float(np.max(np.abs(alloc[i] - base_pi[i]))), 4) for i in range(len(names))
        }
    if w_base is not None and w_shield is not None and len(w_base) > oos_start_idx + 1:
        wb = np.asarray(w_base[sl], dtype=np.float64)
        ws = np.asarray(w_shield[sl], dtype=np.float64)
        to_b = float(np.mean(np.sum(np.abs(np.diff(wb, axis=0)), axis=1)))
        to_s = float(np.mean(np.sum(np.abs(np.diff(ws, axis=0)), axis=1)))
        out['mean_bar_to_base'] = round(to_b, 6)
        out['mean_bar_to_shield'] = round(to_s, 6)
        out['to_ratio_shield_vs_base'] = round(to_s / max(to_b, 1e-12), 4)
    return out


# ==============================================================================
# 4. Mode C: Differentiable Bit-Exact FP32 PyTorch Shield Module (V17/V18 Ready)
# ==============================================================================

class MomentumCrashShieldTorch(nn.Module):
    """Differentiable, bit-exact FP32 (`allow_tf32=False`) sign-odd Momentum-Crash Shield.

    Supports both Mode B (2D Gram-Schmidt surgical shield) and Mode A (multi-pillar rotation)
    with exact `0.00e+00` FP32 forward AND backward gradient sign-oddness across variable `N`.
    """

    def __init__(self, cfg: MomentumCrashShieldConfig | None = None) -> None:
        super().__init__()
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.cfg = cfg if cfg is not None else MomentumCrashShieldConfig()

    @staticmethod
    def _xs_demean_torch(x: torch.Tensor, alive: torch.Tensor) -> torch.Tensor:
        af = alive.to(dtype=x.dtype)
        xm = torch.where(alive, x, torch.zeros_like(x))
        na = torch.clamp(af.sum(dim=-1, keepdim=True), min=1.0)
        return (xm - xm.sum(dim=-1, keepdim=True) / na) * af

    @classmethod
    def _xs_corr_torch(cls, a: torch.Tensor, b: torch.Tensor, alive: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        ac = cls._xs_demean_torch(a, alive)
        bc = cls._xs_demean_torch(b, alive)
        dot = (ac * bc).sum(dim=-1)
        na2 = (ac * ac).sum(dim=-1)
        nb2 = (bc * bc).sum(dim=-1)
        cnt = alive.sum(dim=-1)
        denom = torch.sqrt(torch.clamp(na2, min=0.0) * torch.clamp(nb2, min=0.0)) + float(eps)
        valid = (cnt >= 2) & (na2 > 1e-12) & (nb2 > 1e-12)
        return torch.where(valid, torch.clamp(dot / denom, -1.0, 1.0), torch.zeros_like(dot))

    @staticmethod
    def _ewma_time_torch(x: torch.Tensor, span: float) -> torch.Tensor:
        """Strictly causal EWMA along dim=-1 for `[..., T]` tensor (bit-exact sign-preserving)."""
        T = x.shape[-1]
        if T == 0:
            return x
        alpha = 2.0 / (max(float(span), 1.0) + 1.0)
        one_m = 1.0 - alpha
        outs: list[torch.Tensor] = [x[..., 0]]
        prev = x[..., 0]
        for t in range(1, T):
            prev = alpha * x[..., t] + one_m * prev
            outs.append(prev)
        return torch.stack(outs, dim=-1)

    @staticmethod
    def _asym_envelope_time_torch(x: torch.Tensor, attack_alpha: float, release_alpha: float) -> torch.Tensor:
        """Strictly causal fast-attack / slow-release envelope along dim=-1 for `[..., T]`."""
        xc = torch.clamp(x, 0.0, 1.0)
        T = xc.shape[-1]
        if T == 0:
            return xc
        a_up = float(attack_alpha)
        a_dn = float(release_alpha)
        prev = a_up * xc[..., 0]
        outs: list[torch.Tensor] = [prev]
        for t in range(1, T):
            cur = xc[..., t]
            a = torch.where(cur > prev, torch.full_like(cur, a_up), torch.full_like(cur, a_dn))
            prev = a * cur + (1.0 - a) * prev
            outs.append(prev)
        return torch.clamp(torch.stack(outs, dim=-1), 0.0, 1.0)

    def compute_fast_crash_gates_torch(
        self,
        ret1: torch.Tensor,
        vol_ref: torch.Tensor,
        v6: torch.Tensor,
        x_odd: torch.Tensor,
        x_even: torch.Tensor,
        alive: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """GPU-native strictly causal, bit-exact `0.00e+00` FP32 sign-even hazard gates (`[..., T, N]`).

        Computes winner-loser IC breakdown + 1-bar shock gap, sign-symmetric Daniel-Moskowitz
        snapback x momentum semi-variance asymmetry, availability-aware crowding alignment, and
        joint funding-momentum squeeze hazard directly in PyTorch with zero CPU-GPU roundtrip.
        """
        c = self.cfg
        al = alive.to(dtype=torch.bool)
        af = al.to(dtype=ret1.dtype)
        na = torch.clamp(af.sum(dim=-1), min=1.0)
        T = ret1.shape[-2]

        r = torch.where(al, torch.nan_to_num(ret1, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(ret1))
        vref = torch.clamp(torch.where(al, torch.nan_to_num(vol_ref, nan=0.015, posinf=0.015, neginf=0.015), torch.full_like(vol_ref, 0.015)), min=0.005)
        v6_c = torch.clamp(torch.where(al, torch.nan_to_num(v6, nan=0.015, posinf=0.015, neginf=0.015), torch.full_like(v6, 0.015)), min=0.005)
        xo = torch.where(al.unsqueeze(-1), torch.nan_to_num(x_odd, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(x_odd))
        xe = torch.where(al.unsqueeze(-1), torch.nan_to_num(x_even, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(x_even))

        mom_fast = 0.55 * xo[..., CH_ODD_MOM6] + 0.45 * xo[..., CH_ODD_MOM18]
        mom_slow = 0.45 * xo[..., CH_ODD_MOM42] + 0.35 * xo[..., CH_ODD_MOM126] + 0.20 * xo[..., CH_ODD_IDIO42]
        f42_odd = xo[..., CH_ODD_F42]
        prem_e42 = xo[..., CH_ODD_PREM_E42]
        ls_top = xo[..., CH_ODD_LS_TOP]

        mom_slow_c = self._xs_demean_torch(mom_slow, al)
        f42_c = self._xs_demean_torch(f42_odd, al)

        l1_m = mom_slow_c.abs().sum(dim=-1, keepdim=True)
        w_mom = torch.where(l1_m > 1e-12, mom_slow_c / torch.clamp(l1_m, min=1e-12), torch.zeros_like(mom_slow_c))

        zeros_t = torch.zeros(ret1.shape[:-1], dtype=ret1.dtype, device=ret1.device)
        if T > 1:
            joint = al[..., 1:, :] & al[..., :-1, :]
            w_prev = torch.where(joint, w_mom[..., :-1, :], torch.zeros_like(w_mom[..., :-1, :]))
            w_prev_c = self._xs_demean_torch(w_prev, joint)
            l1_p = w_prev_c.abs().sum(dim=-1, keepdim=True)
            w_prev_u = torch.where(l1_p > 1e-12, w_prev_c / torch.clamp(l1_p, min=1e-12), torch.zeros_like(w_prev_c))
            f_mom_tail = (w_prev_u * r[..., 1:, :]).sum(dim=-1)
            z_ret = torch.where(joint, r[..., 1:, :] / torch.clamp(vref[..., :-1, :], min=0.005), torch.zeros_like(r[..., 1:, :]))
            ic_tail = self._xs_corr_torch(mom_slow_c[..., :-1, :], z_ret, joint)
            fund_opp_tail = torch.clamp(self._xs_corr_torch(f42_c[..., :-1, :], z_ret, joint), min=0.0)
            mom_factor_ret = torch.cat([zeros_t[..., :1], f_mom_tail], dim=-1)
            realized_ic = torch.cat([zeros_t[..., :1], ic_tail], dim=-1)
            fund_ret_opp = torch.cat([zeros_t[..., :1], fund_opp_tail], dim=-1)
        else:
            mom_factor_ret = zeros_t
            realized_ic = zeros_t
            fund_ret_opp = zeros_t

        ic_fast = self._ewma_time_torch(realized_ic, c.ic_fast_span)
        ic_slow = self._ewma_time_torch(realized_ic, c.ic_slow_span)
        align_fs = self._xs_corr_torch(mom_slow, mom_fast, al)

        mvol_fast = torch.sqrt(torch.clamp(self._ewma_time_torch(mom_factor_ret * mom_factor_ret, c.mom_vol_fast_span), min=1e-10))
        mvol_slow = torch.sqrt(torch.clamp(self._ewma_time_torch(mom_factor_ret * mom_factor_ret, c.mom_vol_slow_span), min=1e-10))
        mvol_slow_prev = torch.cat([torch.clamp(mvol_slow[..., :1], min=0.005), torch.clamp(mvol_slow[..., :-1], min=0.002)], dim=-1)
        z_crash_1b = torch.clamp(-mom_factor_ret, min=0.0) / torch.clamp(mvol_slow_prev, min=0.002)
        b_shock_1b = torch.clamp(z_crash_1b - 2.2, min=0.0) * torch.clamp(-realized_ic, min=0.0)

        h_wl_rev = torch.tanh(
            2.4 * torch.clamp(-ic_fast, min=0.0)
            + 1.6 * torch.clamp(ic_slow - ic_fast - 0.05, min=0.0)
            + 1.15 * torch.clamp(-align_fs - 0.05, min=0.0)
            + 0.55 * b_shock_1b
        )

        r_ew = r.sum(dim=-1) / na
        ew_sd = torch.sqrt(torch.clamp(self._ewma_time_torch(r_ew * r_ew, c.trend_slow_span), min=1e-8))
        trend_ew = self._ewma_time_torch(r_ew, c.trend_slow_span) / ew_sd
        trend_prev = torch.cat([zeros_t[..., :1], trend_ew[..., :-1]], dim=-1)
        rebound_fast = self._ewma_time_torch(r_ew, c.rebound_fast_span) / ew_sd
        snap_opp = torch.clamp(-trend_prev * rebound_fast, min=0.0)

        v_dn = self._ewma_time_torch(torch.clamp(-mom_factor_ret, min=0.0) ** 2, c.mom_vol_fast_span)
        v_up = self._ewma_time_torch(torch.clamp(mom_factor_ret, min=0.0) ** 2, c.mom_vol_fast_span)
        asym_pos = torch.clamp((v_dn - v_up) / (v_dn + v_up + 1e-10) - 0.08, min=0.0)
        mvol_exp = torch.clamp(mvol_fast / mvol_slow - 1.15, min=0.0)
        v_surge = torch.clamp(((v6_c / vref) * af).sum(dim=-1) / na - 1.15, min=0.0)

        h_rebound_asym = torch.tanh(
            1.5 * asym_pos * (1.0 + 1.2 * mvol_exp + 0.8 * v_surge)
            + 1.6 * snap_opp * (0.45 + asym_pos + 0.7 * v_surge)
            + 0.45 * torch.clamp(mvol_exp - 0.20, min=0.0) * (0.3 + asym_pos)
        )

        # Availability-aware crowding alignment (zero OI/LSR outage resilience!)
        a_fund = torch.clamp(self._ewma_time_torch((f42_odd.abs() * af).sum(dim=-1) / na, 12.0) / 0.015, 0.0, 1.0)
        a_prem = torch.clamp(self._ewma_time_torch((prem_e42.abs() * af).sum(dim=-1) / na, 12.0) / 0.015, 0.0, 1.0)
        a_ls = torch.clamp(self._ewma_time_torch((ls_top.abs() * af).sum(dim=-1) / na, 12.0) / 0.015, 0.0, 1.0)
        a_oi = torch.clamp(self._ewma_time_torch((xe[..., CH_EVEN_OI_D42].abs() * af).sum(dim=-1) / na, 12.0) / 0.015, 0.0, 1.0)

        wf, wp, wl = 0.50 * a_fund, 0.30 * a_prem, 0.20 * a_ls
        w_cr_sum = torch.clamp(wf + wp + wl, min=1e-8)
        crowd_vec = (wf.unsqueeze(-1) * f42_odd + wp.unsqueeze(-1) * prem_e42 + wl.unsqueeze(-1) * ls_top) / w_cr_sum.unsqueeze(-1)
        mom_crowd_align = torch.clamp(self._xs_corr_torch(mom_slow, crowd_vec, al), min=0.0)

        mom_disp = torch.sqrt(torch.clamp(((mom_slow_c * mom_slow_c) * af).sum(dim=-1) / na, min=0.0))
        disp_m_ev = (xe[..., CH_EVEN_DISP_M42] * af).sum(dim=-1) / na
        disp_f_ev = (xe[..., CH_EVEN_DISP_F42] * af).sum(dim=-1) / na
        oi_build = (torch.clamp(xe[..., CH_EVEN_OI_D42], min=0.0) * af).sum(dim=-1) / na
        prem_abs_xs = (torch.clamp(xe[..., CH_EVEN_PREM_ABS], min=0.0) * af).sum(dim=-1) / na
        oi_eff = a_oi * oi_build + (1.0 - a_oi) * torch.clamp(0.55 * v_surge + 0.45 * prem_abs_xs, 0.0, 1.0)
        crowd_disp = torch.clamp(mom_disp - 0.32, min=0.0) + 0.5 * torch.clamp(disp_m_ev, min=0.0) + 0.5 * torch.clamp(disp_f_ev, min=0.0)
        h_crowding = torch.tanh(1.25 * mom_crowd_align * (0.40 * crowd_disp + 0.65 * oi_eff + 0.30 * v_surge))

        fund_sq_ewma = self._ewma_time_torch(fund_ret_opp, c.ic_fast_span)
        mkt_turb = (torch.clamp(xe[..., CH_EVEN_MKT_TURB], min=0.0) * af).sum(dim=-1) / na
        h_squeeze_joint = torch.tanh(
            2.2 * torch.clamp(fund_sq_ewma - 0.06, min=0.0) * (0.60 + 0.80 * v_surge + 0.60 * mkt_turb + 0.60 * oi_eff)
        )

        w_tot = c.w_wl_rev + c.w_rebound_asym + c.w_crowding + c.w_squeeze_joint
        hazard_raw = torch.clamp(
            (c.w_wl_rev * h_wl_rev + c.w_rebound_asym * h_rebound_asym + c.w_crowding * h_crowding + c.w_squeeze_joint * h_squeeze_joint) / w_tot,
            0.0,
            1.0,
        )
        hazard_env = self._asym_envelope_time_torch(hazard_raw, c.attack_alpha, c.release_alpha)
        squeeze_env = self._asym_envelope_time_torch(h_squeeze_joint, c.attack_alpha, c.release_alpha)

        u_r = torch.clamp((hazard_env - c.hazard_knee) / max(1.0 - c.hazard_knee, 1e-6), 0.0, 1.0)
        ramp = u_r * u_r * (3.0 - 2.0 * u_r)
        u_s = torch.clamp((squeeze_env - c.squeeze_knee) / max(1.0 - c.squeeze_knee, 1e-6), 0.0, 1.0)
        squeeze_ramp = u_s * u_s * (3.0 - 2.0 * u_s)

        scale_mult = torch.clamp(1.0 - (1.0 - c.scale_floor) * (ramp ** c.scale_power), c.scale_floor, 1.0)
        mom_subspace_mult = torch.clamp(1.0 - (1.0 - c.mom_subspace_floor) * ramp, c.mom_subspace_floor, 1.0)
        carry_subspace_mult = torch.clamp(1.0 - (1.0 - c.carry_subspace_floor) * squeeze_ramp, c.carry_subspace_floor, 1.0)

        return {
            'hazard_env': hazard_env,
            'squeeze_env': squeeze_env,
            'ramp': ramp,
            'squeeze_ramp': squeeze_ramp,
            'scale_mult': scale_mult,
            'mom_subspace_mult': mom_subspace_mult,
            'carry_subspace_mult': carry_subspace_mult,
            'slow_mom_signal': mom_slow_c,
            'funding_signal': f42_c,
        }

    def forward_end_to_end_single(
        self,
        w_in: torch.Tensor,
        ret1: torch.Tensor,
        vol_ref: torch.Tensor,
        v6: torch.Tensor,
        x_odd: torch.Tensor,
        x_even: torch.Tensor,
        alive: torch.Tensor,
        ortho_backup: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Fully GPU-native end-to-end differentiable Mode B shield (`[..., T, N]`)."""
        gates = self.compute_fast_crash_gates_torch(ret1, vol_ref, v6, x_odd, x_even, alive)
        w_out = self.forward_single(
            w_in,
            gates['slow_mom_signal'],
            alive,
            gates['ramp'],
            gates['scale_mult'],
            gates['mom_subspace_mult'],
            ortho_backup=ortho_backup,
            funding_signal=gates['funding_signal'],
            squeeze_ramp=gates['squeeze_ramp'],
            carry_subspace_mult=gates['carry_subspace_mult'],
        )
        return w_out, gates

    def forward_single(
        self,
        w_in: torch.Tensor,
        slow_mom_signal: torch.Tensor,
        alive: torch.Tensor,
        ramp: torch.Tensor,
        scale_mult: torch.Tensor,
        mom_subspace_mult: torch.Tensor,
        ortho_backup: torch.Tensor | None = None,
        funding_signal: torch.Tensor | None = None,
        squeeze_ramp: torch.Tensor | None = None,
        carry_subspace_mult: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Differentiable Mode B 2D Gram-Schmidt surgical shield `[..., T, N]` -> `[..., T, N]`."""
        c = self.cfg
        al = alive.to(dtype=torch.bool)
        af = al.to(dtype=w_in.dtype)
        wt = torch.where(al, torch.nan_to_num(w_in, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(w_in))
        mt = self._xs_demean_torch(slow_mom_signal, al)
        wc = self._xs_demean_torch(wt, al)

        g_in = wt.abs().sum(dim=-1, keepdim=True)
        active = g_in > 1e-12

        m2 = (mt * mt).sum(dim=-1, keepdim=True)
        w2 = (wc * wc).sum(dim=-1, keepdim=True)
        has_m = (m2 > 1e-12) & (w2 > 1e-12) & active
        e1 = torch.where(has_m, mt / torch.sqrt(torch.clamp(m2, min=1e-12)), torch.zeros_like(mt)) * af
        c1 = torch.where(has_m, (wc * e1).sum(dim=-1, keepdim=True), torch.zeros_like(m2))
        w_par1 = c1 * e1
        mom_share = torch.where(has_m, torch.clamp((c1 * c1) / torch.clamp(w2, min=1e-12), 0.0, 1.0), torch.zeros_like(m2))

        ramp_e = torch.clamp(ramp, 0.0, 1.0).unsqueeze(-1)
        scale_e = torch.clamp(scale_mult, c.scale_floor, 1.0).unsqueeze(-1)
        dmom_e = torch.clamp(mom_subspace_mult, c.mom_subspace_floor, 1.0).unsqueeze(-1)

        damp1_mask = (c1 > 0.0) & (ramp_e > 1e-12)
        w_surg = torch.where(damp1_mask, wt - (1.0 - dmom_e) * w_par1, wt)

        if c.enable_dual_subspace and funding_signal is not None and squeeze_ramp is not None and carry_subspace_mult is not None:
            f_carry = -self._xs_demean_torch(funding_signal, al)
            q2 = (f_carry - (f_carry * e1).sum(dim=-1, keepdim=True) * e1) * af
            q2_2 = (q2 * q2).sum(dim=-1, keepdim=True)
            has_q2 = (q2_2 > 1e-12) & (w2 > 1e-12) & active
            e2 = torch.where(has_q2, q2 / torch.sqrt(torch.clamp(q2_2, min=1e-12)), torch.zeros_like(q2)) * af
            c2 = torch.where(has_q2, (wc * e2).sum(dim=-1, keepdim=True), torch.zeros_like(q2_2))
            w_par2 = c2 * e2
            sq_e = torch.clamp(squeeze_ramp, 0.0, 1.0).unsqueeze(-1)
            dcar_e = torch.clamp(carry_subspace_mult, c.carry_subspace_floor, 1.0).unsqueeze(-1)
            damp2_mask = (c2 > 0.0) & (sq_e > 1e-12)
            w_surg = torch.where(damp2_mask, w_surg - (1.0 - dcar_e) * w_par2, w_surg)

        if ortho_backup is not None:
            bk = torch.where(al, torch.nan_to_num(ortho_backup, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(wt))
            g_bk = bk.abs().sum(dim=-1, keepdim=True)
            has_bk = (g_bk > 1e-12) & (ramp_e > 1e-12) & active
            bk_matched = torch.where(has_bk, bk * (g_in / torch.clamp(g_bk, min=1e-12)), torch.zeros_like(bk))
            rot_w = torch.clamp(
                c.max_rotation_frac * c.rotation_reinvest_frac * ramp_e * (0.35 + 0.65 * mom_share),
                0.0,
                c.max_rotation_frac,
            )
            w_surg = torch.where(has_bk, (1.0 - rot_w) * w_surg + rot_w * bk_matched, w_surg)

        w_scaled = w_surg * scale_e
        g_cur = w_scaled.abs().sum(dim=-1, keepdim=True)
        g_ceil = (g_in * scale_e) if c.strict_gross_cap_vs_base else g_in
        g_cap = torch.where((g_cur > g_ceil) & (g_cur > 1e-12), g_ceil / torch.clamp(g_cur, min=1e-12), torch.ones_like(g_cur))
        w_capped = torch.where(active, w_scaled * g_cap, torch.zeros_like(w_scaled))

        return project_c0_heavy_side_shield_torch(
            w_capped,
            al,
            max_coin=c.max_coin,
            max_net=c.max_net,
            max_gross=c.max_gross,
            exact_zero_center=c.exact_zero_center,
        )

    def forward_pillars(
        self,
        pillar_weights: torch.Tensor,
        base_weights: torch.Tensor,
        vuln: torch.Tensor,
        safe: torch.Tensor,
        alive: torch.Tensor,
        ramp: torch.Tensor,
        scale_mult: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable Mode A multi-pillar rotation `[P, T, N]` -> `([T, N], [P, T])`."""
        c = self.cfg
        al = alive.to(dtype=torch.bool)
        mats = torch.where(al.unsqueeze(0), torch.nan_to_num(pillar_weights, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(pillar_weights))
        pi = torch.clamp(base_weights, min=0.0)
        pi_sum = torch.clamp(pi.sum(), min=1e-12)
        if float(pi_sum.item()) > 1.0:
            pi = pi / pi_sum
            pi_sum = pi.sum()

        pi_col = pi.unsqueeze(-1)
        rt = torch.clamp(ramp, 0.0, 1.0).unsqueeze(0)
        sm = torch.clamp(scale_mult, c.scale_floor, 1.0).unsqueeze(0)

        v_cl = torch.clamp(vuln, 0.0, 1.0)
        s_cl = torch.clamp(safe, 0.0, 1.0)
        shed = pi_col * c.max_rotation_frac * rt * v_cl
        rem = pi_col - shed
        total_shed = shed.sum(dim=0, keepdim=True)

        headroom = torch.clamp(c.max_single_pillar_weight - rem, min=0.0)
        cap = torch.where(headroom > 1e-12, pi_col * (1.0 - v_cl) * s_cl, torch.zeros_like(rem))
        cap_sum = cap.sum(dim=0, keepdim=True)
        absorb = torch.clamp(cap_sum / torch.clamp(0.15 * pi_sum, min=1e-8), 0.0, 1.0)
        reinvest = c.rotation_reinvest_frac * absorb * total_shed
        add = torch.where(
            cap_sum > 1e-12,
            torch.minimum(reinvest * (cap / torch.clamp(cap_sum, min=1e-12)), headroom),
            torch.zeros_like(rem),
        )
        w_rot = rem + add
        s_rot = w_rot.sum(dim=0, keepdim=True)
        w_rot = torch.where(s_rot > pi_sum, w_rot * (pi_sum / torch.clamp(s_rot, min=1e-12)), w_rot)
        alloc_final = w_rot * sm

        raw_blend = torch.einsum('pt,ptn->tn', alloc_final, mats)
        any_act = (mats.abs().amax(dim=(0, 2), keepdim=False) > 1e-12).unsqueeze(-1)

        if c.strict_gross_cap_vs_base:
            p_gross = mats.abs().sum(dim=-1)
            base_g = torch.einsum('p,pt->t', pi, p_gross).unsqueeze(-1) * sm.transpose(0, 1)
            cur_g = raw_blend.abs().sum(dim=-1, keepdim=True)
            cap_r = torch.where((cur_g > base_g) & (cur_g > 1e-12), base_g / torch.clamp(cur_g, min=1e-12), torch.ones_like(cur_g))
            raw_blend = raw_blend * cap_r

        raw_blend = torch.where(any_act, raw_blend, torch.zeros_like(raw_blend))
        out = project_c0_heavy_side_shield_torch(
            raw_blend,
            al,
            max_coin=c.max_coin,
            max_net=c.max_net,
            max_gross=c.max_gross,
            exact_zero_center=c.exact_zero_center,
        )
        return out, alloc_final


# ==============================================================================
# 5. Pre-Registered Anti-Overfit Colab Benchmark Presets (Flat Plateau)
# ==============================================================================

DEFAULT_BENCH_PRESETS: dict[str, MomentumCrashShieldConfig] = {
    'MCS_Balanced_C0': MomentumCrashShieldConfig(
        hazard_knee=0.22,
        max_rotation_frac=0.70,
        rotation_reinvest_frac=0.85,
        scale_floor=0.55,
        mom_subspace_floor=0.25,
        carry_subspace_floor=0.40,
        max_net=0.05,
        exact_zero_center=False,
    ),
    'MCS_Conservative_LowTO_C0': MomentumCrashShieldConfig(
        hazard_knee=0.30,
        squeeze_knee=0.30,
        attack_alpha=0.35,
        release_alpha=0.10,
        max_rotation_frac=0.55,
        rotation_reinvest_frac=0.90,
        scale_floor=0.70,
        mom_subspace_floor=0.40,
        carry_subspace_floor=0.55,
        deadband=0.004,
        max_net=0.05,
        exact_zero_center=False,
    ),
    'MCS_SqueezeAware_BasisRot_C0': MomentumCrashShieldConfig(
        w_wl_rev=0.28,
        w_rebound_asym=0.24,
        w_crowding=0.26,
        w_squeeze_joint=0.22,
        hazard_knee=0.20,
        squeeze_knee=0.20,
        max_rotation_frac=0.80,
        rotation_reinvest_frac=0.80,
        squeeze_carry_discount=0.90,
        scale_floor=0.50,
        mom_subspace_floor=0.20,
        carry_subspace_floor=0.30,
        max_net=0.05,
        exact_zero_center=False,
    ),
    'MCS_Comomentum_Focus_C0': MomentumCrashShieldConfig(
        w_wl_rev=0.25,
        w_rebound_asym=0.20,
        w_crowding=0.45,
        w_squeeze_joint=0.10,
        hazard_knee=0.22,
        max_rotation_frac=0.65,
        rotation_reinvest_frac=0.85,
        scale_floor=0.60,
        mom_subspace_floor=0.30,
        carry_subspace_floor=0.45,
        max_net=0.05,
        exact_zero_center=False,
    ),
    'MCS_Surgical_Single_C0': MomentumCrashShieldConfig(
        hazard_knee=0.24,
        squeeze_knee=0.24,
        max_rotation_frac=0.60,
        rotation_reinvest_frac=0.75,
        scale_floor=0.65,
        mom_subspace_floor=0.20,
        carry_subspace_floor=0.35,
        max_net=0.05,
        exact_zero_center=False,
    ),
    'MCS_Balanced_ExactZC_0000': MomentumCrashShieldConfig(
        hazard_knee=0.22,
        max_rotation_frac=0.70,
        rotation_reinvest_frac=0.85,
        scale_floor=0.55,
        mom_subspace_floor=0.25,
        carry_subspace_floor=0.40,
        max_net=0.0,
        exact_zero_center=True,
    ),
}
