"""V15 60-Agent Grand Breakthrough GPU RL Engine (Bit-Exact 0.00e+00 FP32 Equivariant).

Synthesizes EVERY P0 discovery from Waves 1-4 (60 specialist agents, incl. 20 neon-4-high agents):
  1. W4_10 6 NEW Pre-2024 + OOS Microstructure Laws + 2 Sign-Even Regime Laws (ZERO bundle SHA change!):
     - 54 sign-odd channels (42 base + 6 V13 + 6 W4_10: rk_id1_ewm504, rk_fip_jump168, rk_maxmin_168e18,
       rk_wyckoff_qv336, rk_ls_glob_e42, rk_donch336_lv) and 37 sign-even channels (+ id_vr3_e84, bf_disloc_raw).
  2. W4_12 + W4_14 Million-Dollar Projection & ZCA Fixes (0.00e+00 FP32!):
     - Row-L2-Normalized ZCA `P_corr^{1/2}` (eliminates TRX's hidden +36% cross-asset amplification!).
     - Equal-Weight 16-coin Market Beta (`mkt_beta`, 126-bar causal rolling) replacing BTC-only beta!
     - Post-SqueezeBrake / EMA / rel_share_cap STRICT ZERO-CENTERING (`w = (w - mean(w))*alive`, `max_net=0.05`)
       eliminating net-dollar leakage on both rebalance & off-rebalance cover bars!
  3. W4_08 Stream-RMS-Locked Bipartite N-Invariant Simplex Actor (`StreamNormSimplexV15Actor`):
     - Exact O(1) N-invariant gather/scatter `BipartiteNInvariantRouterV15` (zero 1/sqrt(N) u60->u16 shrinkage!).
     - Symmetric cross-sectional Stream-RMS-Lock (`target RMS = 0.35`) fixing 7.6x-11x Crowd starvation!
     - Scale-matched collision projectors (`Linear(3,16)->LN->Tanh` on `coll*5.0`) fixing 7845:1 drowning!
     - Availability-masked competitive Simplex Gate (`tau=0.50`) + load-balance/entropy regularizer!
  4. W4_15 `R6.1_AntiHack` Reward (`reward_step_v15_torch`):
     - Exact 1.0x negative funding payment accounting even when `funding_reward_mult == 0.0`,
       asymmetric bias-free tail clamp (`[-25, +6]` smooth upper cap), scale-free Herfindahl `w_conc_hhi`,
       stronger `w_beta_v13=0.35` & `w_net_v13=0.12`, tighter `sq6_z=2.2/sq1_z=2.0`, attached 6-bar rolling buffer.
  5. W4_05 Native Exogenous `Prem42_Z` Market-State Vol Schedule (`m_mkt_t`) + W4_06 Double-Purged 3-Window
     Val-Weighted SWA + Per-Fold `EB_CondRG_Soft` Seed Gating (`[val_start, val_end - 1)`, exact 42-bar purge!).
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import asdict, dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import torch
import torch.nn as nn

from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    STATE_EVEN_DIM,
    STATE_ODD_DIM,
    CryptoEnvConfig,
    CryptoFoldSplit,
    CryptoMarketBundle,
    RewardConfigV7,
    build_portfolio_features_torch,
)
from roles.rsi_20261115.rl_crypto_next.forensics import compute_causal_market_state_vol_panel
from roles.rsi_20261115.rl_crypto_next.models_v7 import _ortho_init
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import (
    CARRY_V13_BASIS_IDX,
    CARRY_V13_FULL_IDX,
    RewardStateV13,
    _foreach_polyak,
    compute_causal_s36_candidate_pool,
    compute_causal_zca_corr_panel,
    compute_derived_physics_panels,
    compute_v13_eff_vol_panel,
    quantile_huber_loss_v13,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import (
    CARRY_V14_BASIS_ONLY_IDX,
    EvenQuantileCritic10V14,
    _project_c0_v14_torch,
    compute_eb_condrg_fold_weights,
    enforce_exact_fp32_cuda_v14,
    eval_val_r6_metrics_batch,
)

# Expanded V15 state dimensions: 42 + 12 derived odd = 54; 30 + 7 derived even = 37
DERIVED_ODD_DIM_V15 = 12   # 6 V13 (42..47) + 6 W4_10 (48..53)
DERIVED_EVEN_DIM_V15 = 7   # 5 V13 (30..34) + 2 W4_10 (35..36)
V15_STATE_ODD_DIM = STATE_ODD_DIM + DERIVED_ODD_DIM_V15     # 54
V15_STATE_EVEN_DIM = STATE_EVEN_DIM + DERIVED_EVEN_DIM_V15  # 37

# Semantic stream indices inside V15 state [B, N, 54]:
# 48: rk_id1_ewm504, 49: rk_fip_jump168, 50: rk_maxmin_168e18,
# 51: rk_wyckoff_qv336, 52: rk_ls_glob_e42, 53: rk_donch336_lv
PRICE_V15_FULL_IDX: tuple[int, ...] = (
    2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 36, 37, 44, 46, 47, 48, 49, 50, 51, 53
)
PRICE_V15_PURE_IDX: tuple[int, ...] = tuple(i for i in PRICE_V15_FULL_IDX if i != 44)  # Seals ch44 (rk_sq_esc)
PRICE_V15_SLOW_IDX: tuple[int, ...] = (4, 5, 6, 9, 12, 13, 16, 17, 18, 46, 47, 48, 49, 50, 51, 53)  # 72h slow + W4_10!
CARRY_V15_FULL_IDX: tuple[int, ...] = CARRY_V13_FULL_IDX
CARRY_V15_BASIS_FAST_IDX: tuple[int, ...] = CARRY_V13_BASIS_IDX
CARRY_V15_BASIS_ONLY_IDX: tuple[int, ...] = CARRY_V14_BASIS_ONLY_IDX
CROWD_V15_IDX: tuple[int, ...] = (32, 34, 52)  # Top-L/S + smoothed contrarian global L/S (W4_10!)

XS_EVEN_V15_IDX: tuple[int, ...] = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 21, 22, 24, 30, 31, 32, 33, 34, 35, 36
)
EVEN_CARRY_CROWD_V15_IDX: tuple[int, ...] = (10, 11, 12, 13, 15, 30, 31, 32, 33, 36)  # + ch36 bf_disloc_raw


def _odd_rank_vec(arr: np.ndarray, alive: np.ndarray) -> np.ndarray:
    T, N = arr.shape
    a = np.asarray(arr, dtype=np.float64)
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


def _ewma_np(x: np.ndarray, span: float) -> np.ndarray:
    alpha = 2.0 / (float(span) + 1.0)
    out = np.empty_like(x, dtype=np.float64)
    out[0] = x[0]
    for t in range(1, len(x)):
        out[t] = alpha * x[t] + (1.0 - alpha) * out[t - 1]
    return out


def _causal_roll_max_min_sym(x: np.ndarray, alive: np.ndarray, window: int, min_periods: int = 30) -> tuple[np.ndarray, np.ndarray]:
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


def compute_derived_physics_v15_panels(bundle: CryptoMarketBundle) -> tuple[np.ndarray, np.ndarray]:
    """W4_10: Strictly causal, 0.00e+00 FP32 parity 12-odd + 7-even derived microstructure panel (zero SHA change!)."""
    d_odd_v13, d_even_v13 = compute_derived_physics_panels(bundle)
    alive = np.asarray(bundle.alive, dtype=bool)
    xo = np.asarray(bundle.X_odd, dtype=np.float64)
    xe = np.asarray(bundle.X_even, dtype=np.float64)
    v_ref = np.maximum(np.asarray(bundle.vol_ref, dtype=np.float64), 0.005)
    beta = np.asarray(bundle.btc_beta, dtype=np.float64)
    T, N = alive.shape

    # Reconstruct r1 & r_id strictly from X_odd[:,:,0] + even panels => 0.00e+00 parity even under X_odd-only flip!
    r1 = np.where(alive, 2.0 * v_ref * np.arctanh(np.clip(xo[:, :, 0], -0.999, 0.999)), 0.0)
    r_btc = r1[:, int(bundle.btc_idx) : int(bundle.btc_idx) + 1]
    r_id = np.where(alive, r1 - beta * r_btc, 0.0)
    z_id = np.clip(np.where(alive, r_id / v_ref, 0.0), -4.0, 4.0)
    qv_z, v_rk, ls_gl = xe[:, :, 5], xe[:, :, 3], xo[:, :, 31]

    # 6 NEW sign-odd laws (48..53):
    rk_id1_ewm504 = _odd_rank_vec(_ewma_np(_odd_rank_vec(r_id, alive).astype(np.float64), 504), alive)
    fip168 = _odd_rank_vec(_ewma_np(np.tanh(z_id / 0.5), 168), alive).astype(np.float64)
    jmp168 = _odd_rank_vec(_ewma_np(z_id * np.maximum(0.0, np.abs(z_id) - 1.8), 168), alive).astype(np.float64)
    rk_fip_jump168 = _odd_rank_vec(fip168 - jmp168, alive)
    mx168, mn168 = _causal_roll_max_min_sym(z_id, alive, 168, min_periods=30)
    rk_maxmin_168e18 = (-_odd_rank_vec(_ewma_np(mx168 + mn168, 18), alive)).astype(np.float32)
    rk_wyckoff_qv336 = (-_odd_rank_vec(_ewma_np(np.tanh(z_id) * qv_z, 336), alive)).astype(np.float32)
    rk_ls_glob_e42 = (-_odd_rank_vec(_ewma_np(ls_gl, 42), alive)).astype(np.float32)
    lp = np.cumsum(r1, axis=0)
    hi336, lo336 = _causal_roll_max_min_sym(lp, alive, 336, min_periods=42)
    donch336 = np.where((hi336 - lo336) > 1e-8, (lp - 0.5 * (hi336 + lo336)) / (hi336 - lo336 + 1e-4), 0.0)
    rk_donch336_lv = _odd_rank_vec(donch336 * (1.0 - 0.5 * v_rk), alive)
    w4_odd = np.stack([rk_id1_ewm504, rk_fip_jump168, rk_maxmin_168e18, rk_wyckoff_qv336, rk_ls_glob_e42, rk_donch336_lv], axis=-1).astype(np.float32)

    # 2 NEW sign-even regime/tail-risk laws (35..36):
    z_s3 = z_id + np.vstack([np.zeros((1, N)), z_id[:-1]]) + np.vstack([np.zeros((2, N)), z_id[:-2]])
    vr3 = _ewma_np(z_s3 * z_s3, 84) / (3.0 * np.maximum(_ewma_np(z_id * z_id, 84), 0.1)) - 1.0
    id_vr3_e84 = np.where(alive, np.tanh(vr3 * 2.0), 0.0).astype(np.float32)
    prem_e6 = np.arctanh(np.clip(xo[:, :, 27], -0.995, 0.995)) * 0.002
    f42_r = np.arctanh(np.clip(xo[:, :, 21], -0.995, 0.995)) * 0.006 / 42.0
    bf_disloc_raw = np.where(alive, np.tanh(np.abs(prem_e6 - 6.0 * f42_r) / v_ref * 10.0), 0.0).astype(np.float32)
    w4_even = np.stack([id_vr3_e84, bf_disloc_raw], axis=-1).astype(np.float32)

    return np.concatenate([d_odd_v13, w4_odd], axis=-1), np.concatenate([d_even_v13, w4_even], axis=-1)


def compute_causal_ew_mkt_beta_panel(bundle: CryptoMarketBundle, *, window: int = 126) -> np.ndarray:
    """W4_14: Strictly causal, 0.00e+00 sign-even 126-bar rolling Equal-Weight Market Beta [T, N]."""
    alive = np.asarray(bundle.alive, dtype=bool)
    af = alive.astype(np.float64)
    r = np.where(alive, np.nan_to_num(np.asarray(bundle.ret1, dtype=np.float64), nan=0.0), 0.0)
    T, N = r.shape
    na = np.maximum(af.sum(axis=1, keepdims=True), 1.0)
    r_ew = (r * af).sum(axis=1, keepdims=True) / na  # [T, 1]
    # Causal rolling cov(r_i, r_ew) / var(r_ew) using prefix sums (O(T*N), exact <= t!)
    cs_a = np.vstack([np.zeros((1, N)), np.cumsum(af, axis=0)])
    cs_r = np.vstack([np.zeros((1, N)), np.cumsum(r, axis=0)])
    cs_m = np.vstack([np.zeros((1, N)), np.cumsum(r_ew * af, axis=0)])
    cs_rm = np.vstack([np.zeros((1, N)), np.cumsum(r * r_ew * af, axis=0)])
    cs_m2 = np.vstack([np.zeros((1, N)), np.cumsum((r_ew * r_ew) * af, axis=0)])
    idx = np.arange(T)
    st = np.maximum(0, idx - int(window) + 1)
    cnt = np.maximum(cs_a[idx + 1] - cs_a[st], 1.0)
    mr = (cs_r[idx + 1] - cs_r[st]) / cnt
    mm = (cs_m[idx + 1] - cs_m[st]) / cnt
    cov_rm = (cs_rm[idx + 1] - cs_rm[st]) / cnt - mr * mm
    var_m = np.maximum((cs_m2[idx + 1] - cs_m2[st]) / cnt - mm * mm, 1e-8)
    beta_raw = np.clip(cov_rm / var_m, -0.5, 3.0)
    return np.where(alive & (cnt >= 24.0), beta_raw, np.where(alive, 1.0, 0.0)).astype(np.float32)


def compute_causal_row_norm_zca_panel(
    ret1: np.ndarray,
    alive: np.ndarray,
    *,
    window: int = 126,
    lam: float = 0.35,
) -> np.ndarray:
    """W4_12: Row-L2-Normalized ZCA P_corr^{1/2} eliminating TRX +36% hidden row-sum amplification!"""
    p = compute_causal_zca_corr_panel(ret1, alive, window=window, lam=lam, half_inverse=True).astype(np.float64)
    row_n = np.sqrt(np.maximum(np.sum(p * p, axis=2, keepdims=True), 1e-8))
    return (p / row_n).astype(np.float32)


class BipartiteNInvariantRouterV15(nn.Module):
    """W4_08: Exact O(1) N-invariant bipartite gather (dim=1) / scatter (dim=2) factor router."""

    def __init__(self, d_model: int, *, k_coarse: int = 4, tau_coarse: float = 0.35, k_fine: int = 8, tau_fine: float = 0.25) -> None:
        super().__init__()
        self.k_coarse, self.tau_coarse = int(k_coarse), float(tau_coarse)
        self.k_fine, self.tau_fine = int(k_fine), float(tau_fine)
        self.proj_coarse = nn.Linear(d_model, self.k_coarse, bias=False)
        self.proj_fine = nn.Linear(d_model, self.k_fine, bias=False)
        self.even_gate = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, d_model))
        self.out_proj = nn.Linear(d_model * 2, d_model, bias=False)
        _ortho_init(self.proj_coarse, gain=1.5)
        _ortho_init(self.proj_fine, gain=1.5)
        for m in self.even_gate.modules():
            if isinstance(m, nn.Linear):
                _ortho_init(m, gain=0.8)
        _ortho_init(self.out_proj, gain=1.0)

    def precompute_even(self, h_even_ln: torch.Tensor, alive: torch.Tensor):
        af = alive.unsqueeze(-1).to(h_even_ln.dtype)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
        big_neg = torch.finfo(h_even_ln.dtype).min / 4.0
        alive_b = alive > 0.5
        lc = self.proj_coarse(h_even_ln)
        lc = (lc - (lc * af).sum(dim=1, keepdim=True) / n_alive) / self.tau_coarse
        ac_g = torch.softmax(lc.masked_fill(~alive_b.unsqueeze(-1), big_neg), dim=1) * af
        ac_s = torch.softmax(lc, dim=2) * af
        lf = self.proj_fine(h_even_ln)
        lf = (lf - (lf * af).sum(dim=1, keepdim=True) / n_alive) / self.tau_fine
        af_g = torch.softmax(lf.masked_fill(~alive_b.unsqueeze(-1), big_neg), dim=1) * af
        af_s = torch.softmax(lf, dim=2) * af
        g = 2.0 * torch.sigmoid(self.even_gate(h_even_ln))
        return ac_g, ac_s, af_g, af_s, g

    def forward_with_cache(self, h_odd: torch.Tensor, alive: torch.Tensor, ac_g, ac_s, af_g, af_s, g) -> torch.Tensor:
        af = alive.unsqueeze(-1).to(h_odd.dtype)
        fc = torch.einsum('bnk,bnd->bkd', ac_g, h_odd)
        u_c = torch.einsum('bnk,bkd->bnd', ac_s, fc)
        ff = torch.einsum('bnk,bnd->bkd', af_g, h_odd)
        u_f = torch.einsum('bnk,bkd->bnd', af_s, ff)
        return self.out_proj(torch.cat([u_c * g, u_f * g], dim=-1)) * af


class StreamNormSimplexV15Actor(nn.Module):
    """V15 Bit-Exact 0.00e+00 FP32 Stream-RMS-Locked Bipartite Simplex Actor (W4_08 + W4_09 + W4_10)."""

    def __init__(
        self,
        odd_dim: int = V15_STATE_ODD_DIM,
        even_dim: int = V15_STATE_EVEN_DIM,
        d_model: int = 64,
        k_coarse: int = 4,
        tau_coarse: float = 0.35,
        k_fine: int = 8,
        tau_fine: float = 0.25,
        tau_gate: float = 0.50,
        stream_target_rms: float = 0.35,
        price_mode: str = 'full',
        carry_mode: str = 'full',
        hard_mask_price: bool = False,
        hard_mask_carry: bool = False,
        hard_mask_crowd: bool = False,
        odd_skip_scale: float = 0.25,
        router_scale: float = 0.35,
        use_regime_risk_head: bool = False,
    ) -> None:
        super().__init__()
        self.price_mode = str(price_mode)
        self.carry_mode = str(carry_mode)
        self.hard_mask_price = bool(hard_mask_price)
        self.hard_mask_carry = bool(hard_mask_carry)
        self.hard_mask_crowd = bool(hard_mask_crowd)
        self.tau_gate = float(tau_gate)
        self.stream_target_rms = float(stream_target_rms)
        self.odd_skip_scale = float(odd_skip_scale)
        self.router_scale = float(router_scale)
        self.use_regime_risk_head = bool(use_regime_risk_head)

        if self.price_mode == 'slow_trend':
            p_idx = PRICE_V15_SLOW_IDX
        elif self.hard_mask_carry:
            p_idx = PRICE_V15_PURE_IDX
        else:
            p_idx = PRICE_V15_FULL_IDX

        if self.carry_mode == 'basis_only':
            c_idx = CARRY_V15_BASIS_ONLY_IDX
        elif self.carry_mode == 'basis_fast':
            c_idx = CARRY_V15_BASIS_FAST_IDX
        else:
            c_idx = CARRY_V15_FULL_IDX

        self.register_buffer('idx_price', torch.tensor(p_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_carry', torch.tensor(c_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_crowd', torch.tensor(CROWD_V15_IDX, dtype=torch.long), persistent=False)
        self.register_buffer('idx_xs_even', torch.tensor(XS_EVEN_V15_IDX, dtype=torch.long), persistent=False)

        even_mask = torch.ones(even_dim, dtype=torch.float32)
        if self.hard_mask_carry and self.hard_mask_crowd:
            for ch in EVEN_CARRY_CROWD_V15_IDX:
                if ch < even_dim:
                    even_mask[ch] = 0.0
        self.register_buffer('even_stream_mask', even_mask.view(1, 1, -1), persistent=False)

        self.enc_price = nn.Linear(len(p_idx), d_model, bias=False)
        self.enc_carry = nn.Linear(len(c_idx), d_model, bias=False)
        self.enc_crowd = nn.Linear(len(CROWD_V15_IDX), d_model, bias=False)

        self.even_enc = nn.Sequential(
            nn.Linear(even_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # W4_08: Scale-matched collision embeddings (fixes 7845:1 drowning!)
        self.coll_glob_proj = nn.Sequential(nn.Linear(3, 16), nn.LayerNorm(16), nn.Tanh())
        self.coll_coin_proj = nn.Sequential(nn.Linear(3, 16), nn.LayerNorm(16), nn.Tanh())

        reg_in = even_dim + len(XS_EVEN_V15_IDX)
        self.reg_ln = nn.LayerNorm(reg_in)
        self.film_global = nn.Sequential(nn.Linear(reg_in + 16, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 3))
        self.film_coin = nn.Linear(d_model + 16, 3, bias=False)
        self.carry_brake = nn.Sequential(nn.Linear(d_model + 16, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.film_mid = nn.Linear(d_model + 16, d_model, bias=True)

        self.router = BipartiteNInvariantRouterV15(d_model, k_coarse=k_coarse, tau_coarse=tau_coarse, k_fine=k_fine, tau_fine=tau_fine)
        self.odd_mid = nn.Linear(d_model, d_model, bias=False)
        self.mu_head = nn.Linear(d_model, 1, bias=False)
        self.mu_skip = nn.Linear(d_model, 1, bias=False)

        self.inert_odd = nn.Linear(2, 1, bias=False)
        self.inert_gate = nn.Sequential(nn.Linear(d_model + 16, d_model // 4), nn.GELU(), nn.Linear(d_model // 4, 1))
        self.gain_head = nn.Sequential(nn.Linear(d_model + 16, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.last_gates: torch.Tensor | None = None
        self.last_simplex_w: torch.Tensor | None = None
        self.last_avail_mask: torch.Tensor | None = None

        for m in self.modules():
            if isinstance(m, nn.Linear) and m not in (
                self.mu_head, self.mu_skip, self.inert_odd,
                self.router.proj_coarse, self.router.proj_fine, self.router.out_proj,
                self.carry_brake[-1],
            ):
                _ortho_init(m, gain=0.8)
        _ortho_init(self.film_global[-1], gain=1.0)
        _ortho_init(self.carry_brake[-1], gain=1.2)
        _ortho_init(self.mu_head, gain=0.45)
        _ortho_init(self.mu_skip, gain=0.22)
        nn.init.constant_(self.inert_odd.weight, 0.05)

    def param_groups_v15(self) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        odd_mods = (self.enc_price, self.enc_carry, self.enc_crowd, self.odd_mid, self.mu_head, self.mu_skip, self.inert_odd)
        sub_mods = (self.router, self.carry_brake, self.inert_gate, self.gain_head, self.coll_glob_proj, self.coll_coin_proj)
        odd_p = [p for m in odd_mods for p in m.parameters()]
        sub_p = [p for m in sub_mods for p in m.parameters()]
        used_ids = {id(p) for p in odd_p} | {id(p) for p in sub_p}
        even_p = [p for p in self.parameters() if id(p) not in used_ids]
        return odd_p, even_p, sub_p

    def _sym_rms_lock(self, h_pos: torch.Tensor, h_neg: torch.Tensor, mask_bn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """W4_08: Bit-exact 0.00e+00 FP32 symmetric Stream-RMS-Lock (locks every active stream to RMS=0.35!)."""
        m3 = mask_bn.unsqueeze(-1)
        denom = (mask_bn.sum(dim=1, keepdim=True).clamp(min=1.0) * float(h_pos.shape[-1])).unsqueeze(-1)
        e_sym = 0.5 * ((h_pos * h_pos * m3).sum(dim=(1, 2), keepdim=True) + (h_neg * h_neg * m3).sum(dim=(1, 2), keepdim=True)) / denom
        rms = torch.sqrt(e_sym + 1e-12).clamp(min=0.015)
        scale = float(self.stream_target_rms) / rms
        return (h_pos * scale) * m3, (h_neg * scale) * m3

    def _compute_streams_locked(
        self,
        s_odd: torch.Tensor,
        alive: torch.Tensor,
        carry_scale: torch.Tensor,
        lsr_avail: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N = s_odd.shape[0], s_odd.shape[1]
        D = self.enc_price.out_features
        af = alive.unsqueeze(-1)
        z0 = torch.zeros((B, N, D), dtype=s_odd.dtype, device=s_odd.device)

        # Price stream
        if self.hard_mask_price:
            hp_p, hp_n, mp = z0, z0, torch.zeros_like(alive)
        else:
            xp = s_odd.index_select(-1, self.idx_price)
            hp_p, hp_n = self._sym_rms_lock(torch.tanh(self.enc_price(xp)), torch.tanh(self.enc_price(-xp)), alive)
            mp = alive

        # Carry stream
        if self.hard_mask_carry:
            hc_p, hc_n, mc = z0, z0, torch.zeros_like(alive)
        else:
            xc = s_odd.index_select(-1, self.idx_carry)
            mc = alive * carry_scale.squeeze(-1)
            hc_p, hc_n = self._sym_rms_lock(torch.tanh(self.enc_carry(xc)) * carry_scale, torch.tanh(self.enc_carry(-xc)) * carry_scale, mc)

        # Crowd stream (availability-masked by strictly sign-even lsr_avail!)
        if self.hard_mask_crowd:
            hk_p, hk_n, mk = z0, z0, torch.zeros_like(alive)
        else:
            xk = s_odd.index_select(-1, self.idx_crowd)
            mk = alive * (lsr_avail > 0.5).to(s_odd.dtype)
            hk_p, hk_n = self._sym_rms_lock(torch.tanh(self.enc_crowd(xk)), torch.tanh(self.enc_crowd(-xk)), mk)

        avail_3 = torch.stack([mp, mc, mk], dim=-1)  # [B, N, 3] strictly sign-even!
        return hp_p, hc_p, hk_p, hp_n, hc_n, hk_n, avail_3

    def _raw_odd_branch(
        self, h_p, h_c, h_k, p_port_odd, w_simp, gamma_mid, g_inert, alive, ac_g, ac_s, af_g, af_s, rg
    ) -> torch.Tensor:
        af = alive.unsqueeze(-1)
        h_mix = (w_simp[..., 0:1] * h_p + w_simp[..., 1:2] * h_c + w_simp[..., 2:3] * h_k) * af
        if self.router_scale > 0.0:
            h_r = self.router.forward_with_cache(h_mix, alive, ac_g, ac_s, af_g, af_s, rg)
            z = h_mix + float(self.router_scale) * h_r
        else:
            z = h_mix
        h_mid = torch.tanh(self.odd_mid(z)) * gamma_mid * af
        raw = self.mu_head(h_mid).squeeze(-1)
        if self.odd_skip_scale > 0.0:
            raw = raw + float(self.odd_skip_scale) * self.mu_skip(z).squeeze(-1)
        raw = raw + (g_inert * self.inert_odd(p_port_odd)).squeeze(-1)
        return raw

    def forward(
        self,
        s_odd: torch.Tensor,
        s_even: torch.Tensor,
        *,
        drop_carry_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alive = (s_even.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        af = alive.unsqueeze(-1)
        has_alive = (alive.sum(dim=-1, keepdim=True) > 0.5).to(s_odd.dtype)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)
        lsr_avail = s_even[:, :, 33]  # strictly sign-even availability indicator from V13/V15 derived even

        se_clean = (s_even * self.even_stream_mask) * af
        h_even = self.even_enc(se_clean) * af
        ac_g, ac_s, af_g, af_s, rg = self.router.precompute_even(h_even, alive)

        if self.hard_mask_carry:
            carry_scale = torch.zeros((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)
        elif drop_carry_mask is not None:
            carry_scale = (1.0 - drop_carry_mask.to(s_odd.dtype)).view(-1, 1, 1)
        else:
            carry_scale = torch.ones((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)

        hp_p, hc_p, hk_p, hp_n, hc_n, hk_n, avail_3 = self._compute_streams_locked(s_odd, alive, carry_scale, lsr_avail)

        def _sym_cos(a_p, b_p, a_n, b_n):
            np_ = torch.sqrt((a_p * a_p).sum(dim=-1) + 1e-12) * torch.sqrt((b_p * b_p).sum(dim=-1) + 1e-12)
            nn_ = torch.sqrt((a_n * a_n).sum(dim=-1) + 1e-12) * torch.sqrt((b_n * b_n).sum(dim=-1) + 1e-12)
            return (0.5 * ((a_p * b_p).sum(dim=-1) / np_ + (a_n * b_n).sum(dim=-1) / nn_) * alive).detach()

        coll_coin = torch.stack([
            _sym_cos(hp_p, hc_p, hp_n, hc_n),
            _sym_cos(hp_p, hk_p, hp_n, hk_n),
            _sym_cos(hc_p, hk_p, hc_n, hk_n),
        ], dim=-1)
        coll_glob = (coll_coin * af).sum(dim=1) / n_alive
        # W4_08: Scale-matched collision embeddings (fixes 7845:1 drowning!)
        ce_glob = self.coll_glob_proj(coll_glob * 5.0)               # [B, 16]
        ce_coin = self.coll_coin_proj(coll_coin * 5.0) * af          # [B, N, 16]

        s_mean = se_clean.sum(dim=1) / n_alive
        s_xs = se_clean.index_select(-1, self.idx_xs_even)
        s_xs_m = s_xs.sum(dim=1) / n_alive
        s_xs_d = (s_xs - s_xs_m.unsqueeze(1)) * af
        s_xs_std = torch.sqrt((s_xs_d * s_xs_d).sum(dim=1) / n_alive + 1e-6) * has_alive
        reg_norm = self.reg_ln(torch.cat([s_mean, s_xs_std], dim=-1))

        even_ctx = torch.cat([h_even, ce_coin], dim=-1)              # [B, N, D+16]
        l_glob = self.film_global(torch.cat([reg_norm, ce_glob], dim=-1))  # [B, 3]
        l_coin = self.film_coin(even_ctx)                                  # [B, N, 3]
        # Competitive availability-masked Simplex Gate with Squeeze Carry penalty (W4_08!)
        c_pen = torch.relu(self.carry_brake(even_ctx)) * 1.5         # [B, N, 1] suppresses Carry during squeezes
        logits = (l_glob.unsqueeze(1) + l_coin) / self.tau_gate
        logits = logits - torch.cat([torch.zeros_like(c_pen), c_pen, torch.zeros_like(c_pen)], dim=-1)
        any_av = (avail_3.sum(dim=-1, keepdim=True) > 0.5)
        big_neg = torch.finfo(s_odd.dtype).min / 4.0
        masked_logits = logits.masked_fill((avail_3 < 0.5) & any_av, big_neg)
        w_simp = torch.softmax(masked_logits, dim=-1) * avail_3 * af

        gamma_mid = 2.0 * torch.sigmoid(self.film_mid(even_ctx))
        g_inert = torch.sigmoid(self.inert_gate(even_ctx) - 0.5)

        self.last_simplex_w = w_simp
        self.last_avail_mask = avail_3
        g_avg_coin = (w_simp * af).sum(dim=1) / n_alive
        self.last_gates = (g_avg_coin / g_avg_coin.sum(dim=-1, keepdim=True).clamp(min=1e-6)).detach()

        p_port_pos = s_odd[:, :, 40:42]
        raw_pos = self._raw_odd_branch(hp_p, hc_p, hk_p, p_port_pos, w_simp, gamma_mid, g_inert, alive, ac_g, ac_s, af_g, af_s, rg)
        raw_neg = self._raw_odd_branch(hp_n, hc_n, hk_n, -p_port_pos, w_simp, gamma_mid, g_inert, alive, ac_g, ac_s, af_g, af_s, rg)

        gain = (0.65 + 0.85 * torch.sigmoid(self.gain_head(even_ctx)).squeeze(-1)) * alive
        mu = 0.5 * (raw_pos - raw_neg) * gain * alive
        mu = (mu - (mu.sum(dim=-1, keepdim=True) / n_alive)) * alive
        reg_mult = torch.ones(s_odd.shape[0], dtype=s_odd.dtype, device=s_odd.device)
        return mu, reg_mult


def simplex_gate_entropy_loss_v15(
    w_simp: torch.Tensor,
    avail_3: torch.Tensor,
    *,
    w_bal: float = 0.015,
    w_ent: float = 0.010,
    w_disp: float = 0.015,
) -> torch.Tensor:
    """W4_08: Availability-aware load-balance + target-entropy + batch-dispersion regularizer for Simplex Gate."""
    n_st = avail_3.sum(dim=-1)  # [B, N]
    multi = (n_st >= 1.5).to(w_simp.dtype)  # only regularize when >=2 streams are active!
    cnt = multi.sum()
    if float(cnt.item()) < 1.0:
        return w_simp.sum() * 0.0
    m3 = multi.unsqueeze(-1)
    u_av = avail_3 / n_st.clamp(min=1.0).unsqueeze(-1)
    p_hat = (w_simp * m3).sum(dim=(0, 1)) / cnt
    u_hat = (u_av * m3).sum(dim=(0, 1)) / cnt
    kl = torch.sum(u_hat * torch.log((u_hat + 1e-6) / (p_hat + 1e-6)))
    h = -(w_simp * torch.log(w_simp.clamp(min=1e-6))).sum(dim=-1)
    h_norm = h / torch.log(n_st.clamp(min=2.0))
    ent_pen = (torch.pow(h_norm - 0.82, 2.0) * multi).sum() / cnt
    w_bar = (w_simp * m3).sum(dim=1) / multi.sum(dim=1, keepdim=True).clamp(min=1.0)  # [B, 3]
    disp_pen = torch.relu(0.08 - w_bar.std(dim=0, unbiased=False)).mean()
    return float(w_bal) * kl + float(w_ent) * ent_pen + float(w_disp) * disp_pen


def _project_c0_v15_zc_torch(
    w: torch.Tensor,
    alive_f: torch.Tensor,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    rel_share_cap: float = 0.105,
    zero_center: bool = True,
) -> torch.Tensor:
    """W4_12 + W4_14 P0 Fix: Post-Brake/Cap STRICT Zero-Centering + Tight Net Cap (kills 0.23 net-dollar leak!)."""
    n_alive = alive_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    w = w * alive_f
    eff_net = float(max_net) if zero_center else 0.50
    for _ in range(6):
        if zero_center:
            w = (w - (w.sum(dim=-1, keepdim=True) / n_alive)) * alive_f
        w = torch.clamp(w, -max_coin, max_coin) * alive_f
        if float(rel_share_cap) > 0.0:
            gross_cur = torch.abs(w).sum(dim=-1, keepdim=True)
            cap_rel = (float(rel_share_cap) * (16.0 / n_alive) * gross_cur).clamp(min=1e-6)
            w = torch.clamp(w, -cap_rel, cap_rel) * alive_f
    if zero_center:
        w = (w - (w.sum(dim=-1, keepdim=True) / n_alive)) * alive_f
    return _project_c0_v14_torch(w, alive_f, max_coin=max_coin, max_net=eff_net, max_gross=max_gross, rel_share_cap=0.0)


def project_weights_v15_torch(
    score: torch.Tensor,
    w_prev: torch.Tensor,
    alive: torch.Tensor,
    v_eff: torch.Tensor,
    cov_t: torch.Tensor,
    p_corr_t: torch.Tensor | None,
    mkt_beta_t: torch.Tensor,
    eq_dd: torch.Tensor,
    mom18_t: torch.Tensor,
    mom42_t: torch.Tensor,
    oi_d42_t: torch.Tensor,
    v_ratio_t: torch.Tensor,
    cfg: CryptoEnvConfig,
    *,
    brake_strength: float = 0.35,
    ema_cover: float = 0.68,
    rel_share_cap: float = 0.105,
    beta_neut: float = 0.70,
    m_mkt_t: torch.Tensor | None = None,
    ema_alpha_override: float | None = None,
    apply_deadband: bool = True,
) -> torch.Tensor:
    """V15 Projection: Row-Norm ZCA + EW mkt_beta neut + Prem42_Z m_mkt_t + Post-Brake Strict Zero-Centering!"""
    alive_f = (alive > 0.5).to(score.dtype)
    n_alive = alive_f.sum(dim=-1, keepdim=True).clamp(min=1.0)

    a_c = score * alive_f
    if cfg.zero_center:
        a_c = a_c - (a_c.sum(dim=-1, keepdim=True) / n_alive) * alive_f

    rms_ac = torch.sqrt((a_c * a_c).sum(dim=-1) / n_alive.squeeze(-1) + 1e-12)
    conv_gate = 0.45 + 0.55 * torch.tanh(rms_ac / max(float(cfg.conviction_knee) * 1.25, 1e-5))

    if p_corr_t is not None and float(cfg.corr_lam) > 1e-8:
        a_p = torch.bmm(p_corr_t, a_c.unsqueeze(-1)).squeeze(-1) * alive_f
        if cfg.zero_center:
            a_p = a_p - (a_p.sum(dim=-1, keepdim=True) / n_alive) * alive_f
    else:
        a_p = a_c

    w_risk = (a_p / torch.pow(v_eff, float(cfg.vol_power))) * alive_f
    if cfg.zero_center:
        w_risk = w_risk - (w_risk.sum(dim=-1, keepdim=True) / n_alive) * alive_f

    # W4_14: Equal-Weight Market Beta orthogonalization (fixes BTC-Alt decoupling!)
    if float(beta_neut) > 0.0:
        bt = (mkt_beta_t - (mkt_beta_t * alive_f).sum(dim=-1, keepdim=True) / n_alive) * alive_f
        bt_dot = (w_risk * bt).sum(dim=-1, keepdim=True)
        bt_norm2 = (bt * bt).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        w_risk = (w_risk - float(beta_neut) * (bt_dot / bt_norm2) * bt) * alive_f
        if cfg.zero_center:
            w_risk = w_risk - (w_risk.sum(dim=-1, keepdim=True) / n_alive) * alive_f

    var_p = torch.einsum('bi,bij,bj->b', w_risk, cov_t, w_risk)
    vol_ann = torch.sqrt(var_p.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
    dd_scale = torch.clamp(
        1.0 - torch.relu(eq_dd - float(cfg.dd_throttle_start)) * float(cfg.dd_throttle_slope),
        min=float(cfg.dd_throttle_floor),
        max=1.0,
    )
    mkt_s = m_mkt_t if m_mkt_t is not None else torch.ones_like(dd_scale)
    target_ann = float(cfg.target_vol_ann) * dd_scale * conv_gate * mkt_s
    w_target = w_risk * (target_ann / vol_ann.clamp(min=1e-4)).unsqueeze(-1) * alive_f

    sgn_tgt = torch.sign(w_target.detach())
    opp42 = torch.relu(-sgn_tgt * mom42_t)
    opp18 = torch.relu(-sgn_tgt * mom18_t)
    oi_p = torch.clamp(oi_d42_t, 0.0, 1.0)
    v6_s = torch.clamp(v_ratio_t - 1.15, 0.0, 1.0)
    gate = torch.clamp(0.8 * oi_p + 0.5 * v6_s, 0.0, 1.2)
    trig_sq = torch.clamp((opp42 * gate - 0.24) / 0.32, 0.0, 1.0)
    trig_cr = torch.clamp((opp18 - 0.42) / 0.35, 0.0, 1.0) * torch.clamp(v_ratio_t - 1.25, 0.0, 1.0)
    trig = torch.maximum(trig_sq, trig_cr)
    if float(brake_strength) > 0.0:
        w_target = w_target * (1.0 - float(brake_strength) * trig) * alive_f
        if cfg.zero_center:
            w_target = (w_target - (w_target.sum(dim=-1, keepdim=True) / n_alive)) * alive_f

    alpha = float(ema_alpha_override) if ema_alpha_override is not None else float(cfg.ema_alpha)
    a_cov = max(float(ema_cover), alpha)
    is_sq_cover = (trig > 0.08) & (torch.abs(w_target.detach()) < torch.abs(w_prev.detach()))
    alpha_eff = torch.where(is_sq_cover, torch.full_like(w_target, a_cov), torch.full_like(w_target, alpha))

    if apply_deadband and float(cfg.deadband) > 0.0 and ema_alpha_override is None:
        db = float(cfg.deadband) * (16.0 / n_alive)
        dw = w_target - w_prev
        w_hard_cand = torch.where((torch.abs(dw) < db) & (~is_sq_cover), w_prev, w_target)
        w_soft_cand = w_prev + ((dw * dw) / (dw * dw + (0.5 * db) ** 2 + 1e-12)) * dw
        w_cand = w_hard_cand.detach() + (w_soft_cand - w_soft_cand.detach())
        w = (alpha_eff * w_cand + (1.0 - alpha_eff) * w_prev) * alive_f
    else:
        w = (alpha_eff * w_target + (1.0 - alpha_eff) * w_prev) * alive_f

    # W4_12 + W4_14 P0 FIX: Strict Post-Brake/EMA/Cap Zero-Centering!
    return _project_c0_v15_zc_torch(
        w, alive_f,
        max_coin=float(cfg.max_coin),
        max_net=0.05 if cfg.zero_center else float(cfg.max_net),
        max_gross=float(cfg.max_gross),
        rel_share_cap=float(rel_share_cap),
        zero_center=bool(cfg.zero_center),
    )


@dataclass(frozen=True)
class RewardConfigV15(RewardConfigV7):
    """W4_15 R6.1_AntiHack: Closes all 6 proven R6 exploits with 0.00e+00 FP32 sign-even parity."""
    target_vol_ann: float = 0.14
    w_var_quad: float = 0.006
    w_dn_quad: float = 0.014
    dn_tau: float = 0.25
    w_dd_q: float = 0.045
    w_ulcer: float = 0.005
    ulcer_eta: float = 0.12
    w_sq6: float = 0.080
    sq6_z: float = 2.2
    w_sq1: float = 0.035
    sq1_z: float = 2.0
    w_cost_extra: float = 0.85
    sq_fund_k: float = 2.0
    w_conc_hhi: float = 0.08
    hhi_free_frac: float = 0.45
    w_vol_over: float = 0.08
    w_vol_under: float = 0.045
    vol_under_floor: float = 0.65
    w_beta_v13: float = 0.35
    beta_free_v13: float = 0.04
    w_net_v13: float = 0.12
    net_free_v13: float = 0.06


def reward_step_v15_torch(
    state: RewardStateV13,
    w_exec: torch.Tensor,
    w_prev: torch.Tensor,
    ret_t: torch.Tensor,
    funding_t: torch.Tensor,
    vol_ref_t: torch.Tensor,
    v6_t: torch.Tensor,
    mkt_beta_t: torch.Tensor,
    cov_t: torch.Tensor,
    alive_t: torch.Tensor,
    cfg: RewardConfigV15,
    *,
    cost_mult_b: torch.Tensor | None = None,
    m_mkt_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, RewardStateV13]:
    """W4_15 R6.1_AntiHack reward step (0.00e+00 FP32 sign-even, attached 6-bar squeeze ring buffer)."""
    alive_f = (alive_t > 0.5).to(w_exec.dtype)
    n_alive = alive_f.sum(dim=-1).clamp(min=1.0)
    dw_abs = torch.abs(w_exec - w_prev) * alive_f

    # FIX 1: Exact 1.0x negative funding payment accounting even when funding_reward_mult < 1.0 (incl. 0.0!)
    v_ratio = v6_t / vol_ref_t.clamp(min=1e-4)
    sq_disc = 1.0 / (1.0 + float(cfg.sq_fund_k) * torch.pow(torch.relu(v_ratio - 1.25), 2.0))
    raw_fund_coin = -w_exec * funding_t
    fund_coin_eff = float(cfg.funding_reward_mult) * torch.relu(raw_fund_coin) * sq_disc - torch.relu(-raw_fund_coin)

    price_coin = w_exec * ret_t
    price_pnl = torch.sum(price_coin, dim=-1)
    fund_pnl = torch.sum(fund_coin_eff, dim=-1)

    cm = cost_mult_b if cost_mult_b is not None else 1.0
    tot_cost = (
        float(cfg.fee_rate) * torch.sum(dw_abs, dim=-1)
        + float(cfg.impact_coef) * torch.sum(vol_ref_t * torch.pow(dw_abs + 1e-12, 1.5), dim=-1)
    ) * cm
    net_ret = price_pnl + fund_pnl - tot_cost

    # FIX 2: Bias-free asymmetric tail clamp (exact identity on [-25, +6], smooth cap > +6, unclamped left tail!)
    bar_vol_target = float(cfg.target_vol_ann) / math.sqrt(float(BARS_PER_YEAR))
    bar_var_target = bar_vol_target * bar_vol_target
    r_raw = net_ret / bar_vol_target
    r_bud = torch.where(r_raw > 6.0, 6.0 + 2.0 * torch.tanh((r_raw - 6.0) / 2.0), r_raw.clamp(min=-25.0))
    r_risk = r_raw.clamp(-12.0, 12.0)

    var_pen = float(cfg.w_var_quad) * (r_risk * r_risk)
    dn_pen = float(cfg.w_dn_quad) * torch.pow(torch.relu(-r_risk - float(cfg.dn_tau)), 2.0)

    new_eq = torch.clamp(state.equity * (1.0 + net_ret), min=0.05)
    new_peak = torch.maximum(state.peak, new_eq)
    prev_dd = torch.clamp(1.0 - state.equity / state.peak.clamp(min=1e-4), min=0.0)
    new_dd = torch.clamp(1.0 - new_eq / new_peak.clamp(min=1e-4), min=0.0)
    dd_inc = torch.relu(new_dd - prev_dd)
    dd_q_pen = float(cfg.w_dd_q) * (dd_inc / bar_vol_target) * (new_dd / 0.04)
    ulcer_pen = float(cfg.w_ulcer) * ((new_dd * new_dd + 2.0 * new_dd * state.ema_dd) / (0.04 * 0.04))
    new_ema_dd = (1.0 - float(cfg.ulcer_eta)) * state.ema_dd + float(cfg.ulcer_eta) * new_dd.detach()

    # FIX 3: Consistent 1.0x funding payment accounting + attached 6-bar squeeze ring buffer!
    coin_pnl_t = (price_coin + fund_coin_eff) * alive_f
    coin_sc2_t = torch.pow(torch.abs(w_exec) * vol_ref_t, 2.0) * alive_f
    ptr = state.hist_ptr % 6
    c_pnl_new = torch.cat([state.c_pnl_hist[:, :ptr], coin_pnl_t.unsqueeze(1), state.c_pnl_hist[:, ptr + 1 :]], dim=1)
    c_sc2_new = torch.cat([state.c_scale2_hist[:, :ptr], coin_sc2_t.unsqueeze(1), state.c_scale2_hist[:, ptr + 1 :]], dim=1)
    sq6_loss = torch.relu(-c_pnl_new.sum(dim=1) - float(cfg.sq6_z) * torch.sqrt(c_sc2_new.sum(dim=1) + 1e-12))
    sq6_pen = float(cfg.w_sq6) * (torch.sum(sq6_loss * sq6_loss, dim=-1) / (6.0 * bar_var_target))
    sq1_loss = torch.relu(-price_coin - float(cfg.sq1_z) * vol_ref_t * torch.abs(w_exec))
    sq1_pen = float(cfg.w_sq1) * (torch.sum(sq1_loss * sq1_loss, dim=-1) / bar_var_target)

    # FIX 4: Scale-free Herfindahl excess + market-state aligned vol-band + stronger beta & net discipline!
    cost_pen = float(cfg.w_cost_extra) * (tot_cost / bar_vol_target)
    w_abs = torch.abs(w_exec) * alive_f
    w_sum = w_abs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    shares = w_abs / w_sum
    hhi = (shares * shares).sum(dim=-1)
    hhi_free = 1.0 / (float(cfg.hhi_free_frac) * n_alive).clamp(min=1.0)
    conc_pen = float(cfg.w_conc_hhi) * torch.relu(hhi - hhi_free)

    port_var = torch.einsum('bi,bij,bj->b', w_exec, cov_t, w_exec)
    mkt_s = m_mkt_t if m_mkt_t is not None else 1.0
    vol_util = (torch.sqrt(port_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))) / (float(cfg.target_vol_ann) * mkt_s)
    vol_band_pen = float(cfg.w_vol_over) * torch.pow(torch.relu(vol_util - 1.05), 2.0) + float(cfg.w_vol_under) * torch.pow(torch.relu(float(cfg.vol_under_floor) - vol_util), 2.0)
    beta_exp = torch.sum(w_exec * mkt_beta_t, dim=-1)
    beta_pen = float(cfg.w_beta_v13) * torch.pow(torch.relu(torch.abs(beta_exp) - float(cfg.beta_free_v13)), 2.0)
    net_exp = torch.sum(w_exec, dim=-1)
    net_pen = float(cfg.w_net_v13) * torch.pow(torch.relu(torch.abs(net_exp) - float(cfg.net_free_v13)), 2.0)

    total = r_bud - var_pen - dn_pen - dd_q_pen - ulcer_pen - sq6_pen - sq1_pen - cost_pen - conc_pen - vol_band_pen - beta_pen - net_pen
    next_state = RewardStateV13(
        equity=new_eq.detach(), peak=new_peak.detach(), ema_dd=new_ema_dd.detach(),
        c_pnl_hist=c_pnl_new, c_scale2_hist=c_sc2_new, hist_ptr=(ptr + 1) % 6,
    )
    return total, next_state


class FastV15CryptoEnv:
    """Zero-sync V15 GPU environment: 54-odd/37-even W4_10 laws + Row-Norm ZCA + EW mkt_beta + Prem42_Z m_mkt."""

    def __init__(
        self,
        bundle: CryptoMarketBundle,
        *,
        env_cfg: CryptoEnvConfig,
        reward_cfg: RewardConfigV15,
        device: torch.device | str = 'cuda',
        use_prem42_mkt_vol: bool = True,
        train_clip_ret: float = 0.0,
        train_clip_fund: float = 0.0,
        unclipped_coin_idx: list[int] | None = None,
        precomputed_v_eff: np.ndarray | None = None,
        precomputed_p_corr: np.ndarray | None = None,
        precomputed_d_odd: np.ndarray | None = None,
        precomputed_d_even: np.ndarray | None = None,
        precomputed_mkt_beta: np.ndarray | None = None,
        precomputed_m_mkt: np.ndarray | None = None,
    ) -> None:
        self.bundle = bundle
        self.env_cfg = env_cfg
        self.reward_cfg = reward_cfg
        self.device = torch.device(device)
        self.T, self.N = bundle.X_odd.shape[0], bundle.X_odd.shape[1]

        ret_arr = np.asarray(bundle.ret1, dtype=np.float32).copy()
        fnd_arr = np.asarray(bundle.funding, dtype=np.float32).copy()
        clip_mask = np.ones(self.N, dtype=bool)
        if unclipped_coin_idx:
            for ci in unclipped_coin_idx:
                if 0 <= int(ci) < self.N:
                    clip_mask[int(ci)] = False
        if float(train_clip_ret) > 0.0 and np.any(clip_mask):
            ret_arr[:, clip_mask] = np.clip(ret_arr[:, clip_mask], -float(train_clip_ret), float(train_clip_ret))
        if float(train_clip_fund) > 0.0 and np.any(clip_mask):
            fnd_arr[:, clip_mask] = np.clip(fnd_arr[:, clip_mask], -float(train_clip_fund), float(train_clip_fund))

        if precomputed_d_odd is not None and precomputed_d_even is not None:
            d_odd, d_even = precomputed_d_odd, precomputed_d_even
        else:
            d_odd, d_even = compute_derived_physics_v15_panels(bundle)

        self.X_odd = torch.from_numpy(bundle.X_odd).to(self.device)
        self.X_even = torch.from_numpy(bundle.X_even).to(self.device)
        self.D_odd = torch.from_numpy(np.asarray(d_odd, dtype=np.float32)).to(self.device)
        self.D_even = torch.from_numpy(np.asarray(d_even, dtype=np.float32)).to(self.device)
        self.ret1 = torch.from_numpy(ret_arr).to(self.device)
        self.funding = torch.from_numpy(fnd_arr).to(self.device)
        self.vol_ref = torch.from_numpy(bundle.vol_ref).to(self.device)
        self.v6 = torch.from_numpy(bundle.v6).to(self.device)
        self.v_ratio = self.v6 / self.vol_ref.clamp(min=1e-4)
        self.cov_shrunk = torch.from_numpy(bundle.cov_shrunk).to(self.device)
        self.alive = torch.from_numpy(bundle.alive).to(self.device)

        mb_np = np.asarray(precomputed_mkt_beta, dtype=np.float32) if precomputed_mkt_beta is not None else compute_causal_ew_mkt_beta_panel(bundle, window=126)
        self.mkt_beta = torch.from_numpy(mb_np).to(self.device)

        if precomputed_m_mkt is not None:
            mm_np = np.asarray(precomputed_m_mkt, dtype=np.float32)
        elif use_prem42_mkt_vol:
            mm_np = compute_causal_market_state_vol_panel(bundle, mode='prem42_z', strength=0.36, tau=1.50, rebalance_bars=max(int(env_cfg.rebalance_bars), 6))
        else:
            mm_np = np.ones(self.T, dtype=np.float32)
        self.m_mkt = torch.from_numpy(mm_np).to(self.device)

        v_eff_np = np.asarray(precomputed_v_eff, dtype=np.float32) if precomputed_v_eff is not None else compute_v13_eff_vol_panel(
            bundle, squeeze_v6_mult=env_cfg.squeeze_v6_mult, vol_floor_rel=env_cfg.vol_floor_rel, vol_floor=env_cfg.vol_floor
        )
        self.v_eff = torch.from_numpy(v_eff_np).to(self.device)

        p_corr_np = np.asarray(precomputed_p_corr, dtype=np.float32) if precomputed_p_corr is not None else compute_causal_row_norm_zca_panel(
            bundle.ret1, bundle.alive, window=env_cfg.corr_window, lam=env_cfg.corr_lam
        )
        self.p_corr = torch.from_numpy(p_corr_np).to(self.device)

        k_cyc = max(int(env_cfg.rebalance_bars), 1)
        self._phase_sin = [math.sin(2.0 * math.pi * float(h % k_cyc) / float(k_cyc)) for h in range(k_cyc)]
        self._phase_cos = [math.cos(2.0 * math.pi * float(h % k_cyc) / float(k_cyc)) for h in range(k_cyc)]
        self._k_cyc = k_cyc

    def build_obs_fast(self, t_idx, w_prev, dw_prev, eq_dd, port_vol_ann, step_int: int) -> tuple[torch.Tensor, torch.Tensor]:
        alive_f = self.alive[t_idx].to(torch.float32)
        af = alive_f.unsqueeze(-1)
        ph = int(step_int) % self._k_cyc
        p_odd, p_even = build_portfolio_features_torch(
            w_prev, dw_prev, eq_dd, port_vol_ann, alive_f,
            step_sin=self._phase_sin[ph], step_cos=self._phase_cos[ph],
            target_vol_ann=self.env_cfg.target_vol_ann, max_coin=self.env_cfg.max_coin,
        )
        s_odd = torch.cat([self.X_odd[t_idx] * af, p_odd, self.D_odd[t_idx] * af], dim=-1)
        s_even = torch.cat([self.X_even[t_idx] * af, p_even, self.D_even[t_idx] * af], dim=-1)
        return s_odd, s_even


@dataclass
class CVaRSHACConfigV15:
    d_model: int = 64
    d_critic: int = 64
    k_coarse: int = 4
    tau_coarse: float = 0.35
    k_fine: int = 8
    tau_fine: float = 0.25
    tau_gate: float = 0.50
    price_mode: str = 'full'
    carry_mode: str = 'full'
    hard_mask_price: bool = False
    hard_mask_carry: bool = False
    hard_mask_crowd: bool = False
    odd_skip_scale: float = 0.25
    router_scale: float = 0.35
    use_prem42_mkt_vol: bool = True
    brake_strength: float = 0.35
    ema_cover: float = 0.68
    rel_share_cap: float = 0.105
    beta_neut: float = 0.70
    num_envs: int = 16
    horizon: int = 24
    total_iters: int = 32
    critic_epochs: int = 3
    critic_step_stride: int = 1
    gamma: float = 0.985
    gae_lambda: float = 0.92
    tau: float = 0.10
    lambda_cvar: float = 0.30
    huber_kappa: float = 0.5
    eta_dro: float = 0.15
    dro_alpha: float = 0.25
    action_reg_coef: float = 0.0004
    gate_reg_coef: float = 1.0
    carry_dropout_p: float = 0.35
    drop_price_p: float = 0.03
    drop_carry_p: float = 0.15
    drop_crowd_p: float = 0.05
    cost_jitter_lo: float = 0.70
    cost_jitter_hi: float = 2.00
    vol_jitter_lo: float = 0.85
    vol_jitter_hi: float = 1.20
    dd_prior_prob: float = 0.65
    dd_prior_mean: float = 0.025
    use_s36_bagging: bool = True
    s36_u44_sample: int = 20
    u16_bag_frac: float = 0.80
    use_val_swa: bool = False          # Standard late-tail SWA [0.65..1.0] (2x faster!) + 1 final val rollout for EB_CondRG_Soft!
    actor_lr: float = 0.00045
    even_lr_mult: float = 2.5
    subhead_lr_mult: float = 4.0
    critic_lr: float = 0.0008
    lr_min_ratio: float = 0.20
    weight_decay: float = 0.0002
    max_grad_norm: float = 5.0
    action_noise_start: float = 0.03
    action_noise_end: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def build_v15_actor(cfg: CVaRSHACConfigV15, device: torch.device | str = 'cpu') -> StreamNormSimplexV15Actor:
    return StreamNormSimplexV15Actor(
        odd_dim=V15_STATE_ODD_DIM, even_dim=V15_STATE_EVEN_DIM, d_model=cfg.d_model,
        k_coarse=cfg.k_coarse, tau_coarse=cfg.tau_coarse, k_fine=cfg.k_fine, tau_fine=cfg.tau_fine,
        tau_gate=cfg.tau_gate, price_mode=cfg.price_mode, carry_mode=cfg.carry_mode,
        hard_mask_price=cfg.hard_mask_price, hard_mask_carry=cfg.hard_mask_carry, hard_mask_crowd=cfg.hard_mask_crowd,
        odd_skip_scale=cfg.odd_skip_scale, router_scale=cfg.router_scale,
    ).to(device)


def build_v15_critic(cfg: CVaRSHACConfigV15, device: torch.device | str = 'cpu') -> EvenQuantileCritic10V14:
    return EvenQuantileCritic10V14(V15_STATE_ODD_DIM, V15_STATE_EVEN_DIM, d_critic=cfg.d_critic).to(device)


def probe_v15_equivariance(
    actor: StreamNormSimplexV15Actor,
    critic: EvenQuantileCritic10V14,
    *,
    device: torch.device | str = 'cpu',
    n_coins_list: tuple[int, ...] = (60, 16),
    lambda_cvar: float = 0.30,
) -> dict:
    enforce_exact_fp32_cuda_v14()
    dev = torch.device(device)
    actor_eval, critic_eval = actor.eval(), critic.eval()
    max_mu_err, max_q_err, max_cvar_err, max_perm_err = 0.0, 0.0, 0.0, 0.0
    g = torch.Generator(device=dev)
    g.manual_seed(1515)
    with torch.no_grad():
        for n_c in n_coins_list:
            so = torch.randn((4, n_c, V15_STATE_ODD_DIM), device=dev, generator=g)
            se = torch.rand((4, n_c, V15_STATE_EVEN_DIM), device=dev, generator=g) + 0.1
            se[:, :, 33] = 1.0  # lsr_avail = 1 on alive
            so[:, -2:, :] = 0.0
            se[:, -2:, :] = 0.0
            mu_p, _ = actor_eval(so, se)
            mu_n, _ = actor_eval(-so, se)
            max_mu_err = max(max_mu_err, float((mu_p + mu_n).abs().max().item()))
            q_p, q_n = critic_eval(so, se), critic_eval(-so, se)
            cv_p = critic_eval.cvar_value(so, se, lambda_cvar=lambda_cvar)
            cv_n = critic_eval.cvar_value(-so, se, lambda_cvar=lambda_cvar)
            max_q_err = max(max_q_err, float((q_p - q_n).abs().max().item()))
            max_cvar_err = max(max_cvar_err, float((cv_p - cv_n).abs().max().item()))
            perm = torch.randperm(n_c, device=dev, generator=g)
            mu_perm, _ = actor_eval(so[:, perm], se[:, perm])
            max_perm_err = max(max_perm_err, float((mu_perm - mu_p[:, perm]).abs().max().item()))
    exact = (max_mu_err == 0.0) and (max_q_err == 0.0) and (max_cvar_err == 0.0)
    return {
        'mu_sign_odd_max_err': max_mu_err, 'q10_sign_even_max_err': max_q_err,
        'cvar_sign_even_max_err': max_cvar_err, 'perm_max_err': max_perm_err, 'exact_fp32_zero': bool(exact),
    }


@torch.no_grad()
def deterministic_rollout_v15_actor(
    actor: StreamNormSimplexV15Actor,
    eval_env: FastV15CryptoEnv,
    *,
    t_start: int,
    t_end: int,
    cfg: CVaRSHACConfigV15,
    record_gates: bool = False,
) -> tuple[np.ndarray, dict]:
    """Zero-sync V15 deterministic rollout with Post-Brake Strict Zero-Centering, EW mkt_beta & Prem42_Z m_mkt."""
    actor.eval()
    dev = eval_env.device
    N = eval_env.N
    L = int(t_end) - int(t_start)
    w_out = torch.zeros((L, N), dtype=torch.float32, device=dev)
    w_prev = torch.zeros((1, N), dtype=torch.float32, device=dev)
    dw_last_reb = torch.zeros((1, N), dtype=torch.float32, device=dev)
    equity = torch.ones((1,), dtype=torch.float32, device=dev)
    peak = torch.ones((1,), dtype=torch.float32, device=dev)
    reb = max(int(eval_env.env_cfg.rebalance_bars), 1)
    a_cov = max(float(cfg.ema_cover), float(eval_env.env_cfg.ema_alpha))
    fee_r = float(eval_env.reward_cfg.fee_rate)
    imp_c = float(eval_env.reward_cfg.impact_coef)
    gates_acc: list[torch.Tensor] = []

    t_idx_all = torch.arange(int(t_start), int(t_end), dtype=torch.long, device=dev)
    for k in range(L):
        t_i = t_idx_all[k : k + 1]
        t_ret = torch.clamp(t_i + 1, max=eval_env.T - 1)
        alive_t = eval_env.alive[t_i].to(torch.float32)

        if (k % reb) == 0:
            eq_dd = torch.clamp(1.0 - equity / peak.clamp(min=1e-4), min=0.0)
            cov_t = eval_env.cov_shrunk[t_i]
            p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
            s_odd, s_even = eval_env.build_obs_fast(t_i, w_prev, dw_last_reb, eq_dd, port_vol, k)
            mu, _ = actor(s_odd, s_even)
            if record_gates and actor.last_gates is not None:
                gates_acc.append(actor.last_gates[0])
            w_exec = project_weights_v15_torch(
                mu, w_prev, alive_t, eval_env.v_eff[t_i], cov_t, eval_env.p_corr[t_i], eval_env.mkt_beta[t_i],
                eq_dd, eval_env.X_odd[t_i, :, 3], eval_env.X_odd[t_i, :, 4], eval_env.X_even[t_i, :, 8],
                eval_env.v_ratio[t_i], eval_env.env_cfg,
                brake_strength=cfg.brake_strength, ema_cover=cfg.ema_cover, rel_share_cap=cfg.rel_share_cap,
                beta_neut=cfg.beta_neut, m_mkt_t=eval_env.m_mkt[t_i], apply_deadband=True,
            )
            dw_last_reb = w_exec - w_prev
        else:
            if float(cfg.brake_strength) > 0.0:
                sgn_p = torch.sign(w_prev)
                opp42 = torch.relu(-sgn_p * eval_env.X_odd[t_i, :, 4])
                opp18 = torch.relu(-sgn_p * eval_env.X_odd[t_i, :, 3])
                oi_p = torch.clamp(eval_env.X_even[t_i, :, 8], 0.0, 1.0)
                v6_s = torch.clamp(eval_env.v_ratio[t_i] - 1.15, 0.0, 1.0)
                gate = torch.clamp(0.8 * oi_p + 0.5 * v6_s, 0.0, 1.2)
                trig = torch.maximum(
                    torch.clamp((opp42 * gate - 0.24) / 0.32, 0.0, 1.0),
                    torch.clamp((opp18 - 0.42) / 0.35, 0.0, 1.0) * torch.clamp(eval_env.v_ratio[t_i] - 1.25, 0.0, 1.0),
                )
                w_cov = w_prev * (1.0 - float(cfg.brake_strength) * trig)
                w_cand = torch.where(trig > 0.18, a_cov * w_cov + (1.0 - a_cov) * w_prev, w_prev) * alive_t
                w_exec = _project_c0_v15_zc_torch(
                    w_cand, alive_t, max_coin=float(eval_env.env_cfg.max_coin),
                    max_net=0.05, max_gross=float(eval_env.env_cfg.max_gross), rel_share_cap=0.0,
                    zero_center=bool(eval_env.env_cfg.zero_center),
                )
            else:
                w_exec = w_prev * alive_t

        dw_abs = torch.abs(w_exec - w_prev) * alive_t
        net_ret = (
            torch.sum(w_exec * eval_env.ret1[t_ret], dim=-1)
            - torch.sum(w_exec * eval_env.funding[t_ret], dim=-1)
            - fee_r * torch.sum(dw_abs, dim=-1)
            - imp_c * torch.sum(eval_env.vol_ref[t_i] * torch.pow(dw_abs + 1e-12, 1.5), dim=-1)
        )
        equity = torch.clamp(equity * (1.0 + net_ret), min=0.05)
        peak = torch.maximum(peak, equity)
        w_out[k] = w_exec[0]
        w_prev = w_exec

    info: dict = {}
    if record_gates and gates_acc:
        g_mat = torch.stack(gates_acc, dim=0).cpu().numpy()
        info['gate_mean'] = [round(float(x), 4) for x in g_mat.mean(axis=0)]
        info['gate_std'] = [round(float(x), 4) for x in g_mat.std(axis=0)]
    return w_out.cpu().numpy(), info


def train_cvar_shac_v15_fold_seed(
    train_bundle: CryptoMarketBundle,
    eval_bundle: CryptoMarketBundle,
    split: CryptoFoldSplit,
    env_cfg: CryptoEnvConfig,
    reward_cfg: RewardConfigV15,
    cfg: CVaRSHACConfigV15,
    *,
    seed: int,
    device: torch.device | str = 'cuda',
    train_env_cached: FastV15CryptoEnv | None = None,
    eval_env_cached: FastV15CryptoEnv | None = None,
) -> tuple[StreamNormSimplexV15Actor, EvenQuantileCritic10V14, dict]:
    """V15 GPU CVaR_20%-SHAC with W4_05/06/08/10/12/14/15 full 60-agent stack."""
    enforce_exact_fp32_cuda_v14()
    random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)

    u16_idx_in_train = [i for i, s in enumerate(train_bundle.symbols) if s in set(eval_bundle.symbols)]
    train_env = train_env_cached if train_env_cached is not None else FastV15CryptoEnv(
        train_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev,
        use_prem42_mkt_vol=cfg.use_prem42_mkt_vol,
        train_clip_ret=0.18 if train_bundle.X_odd.shape[1] > 20 else 0.0,
        train_clip_fund=0.0050 if train_bundle.X_odd.shape[1] > 20 else 0.0,
        unclipped_coin_idx=u16_idx_in_train,
    )
    eval_env = eval_env_cached if eval_env_cached is not None else FastV15CryptoEnv(
        eval_bundle, env_cfg=env_cfg, reward_cfg=reward_cfg, device=dev, use_prem42_mkt_vol=cfg.use_prem42_mkt_vol
    )

    actor = build_v15_actor(cfg, device=dev)
    critic = build_v15_critic(cfg, device=dev)
    target_critic = copy.deepcopy(critic)
    for p in target_critic.parameters():
        p.requires_grad_(False)

    odd_params, even_params, sub_params = actor.param_groups_v15()
    use_fused = (dev.type == 'cuda')
    opt_a = torch.optim.AdamW(
        [
            {'params': odd_params, 'lr': float(cfg.actor_lr), 'weight_decay': float(cfg.weight_decay)},
            {'params': even_params, 'lr': float(cfg.actor_lr) * float(cfg.even_lr_mult), 'weight_decay': float(cfg.weight_decay)},
            {'params': sub_params, 'lr': float(cfg.actor_lr) * float(cfg.subhead_lr_mult), 'weight_decay': float(cfg.weight_decay)},
        ],
        fused=use_fused,
    )
    opt_c = torch.optim.AdamW(critic.parameters(), lr=cfg.critic_lr, weight_decay=cfg.weight_decay, fused=use_fused)

    def _lr_lam(it: int) -> float:
        frac = float(it) / max(float(cfg.total_iters - 1), 1.0)
        return float(cfg.lr_min_ratio) + (1.0 - float(cfg.lr_min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * frac))

    sched_a = torch.optim.lr_scheduler.LambdaLR(opt_a, _lr_lam)
    sched_c = torch.optim.lr_scheduler.LambdaLR(opt_c, _lr_lam)

    min_t_start = max(split.train_start + 1, 1)
    max_start = max(min_t_start + 1, split.train_end - int(cfg.horizon) - 2)
    B, H = int(cfg.num_envs), int(cfg.horizon)
    reb = max(int(env_cfg.rebalance_bars), 1)
    gen_gpu = torch.Generator(device=dev)
    gen_gpu.manual_seed(int(seed) + 17)

    coin_keep: torch.Tensor | None = None
    if bool(cfg.use_s36_bagging) and train_env.N >= 24:
        u16_idx, clean_u44 = compute_causal_s36_candidate_pool(train_bundle, eval_bundle.symbols, split, top_u44_pool=28)
        rng_np = np.random.default_rng(int(seed) + 313)
        k_extra = min(int(cfg.s36_u44_sample), len(clean_u44))
        chosen_u44 = rng_np.choice(clean_u44, size=k_extra, replace=False).tolist() if k_extra > 0 else []
        cmask = torch.zeros(train_env.N, dtype=torch.float32, device=dev)
        cmask[u16_idx + chosen_u44] = 1.0
        coin_keep = cmask.unsqueeze(0)
    elif train_env.N < 24 and 0.5 < float(cfg.u16_bag_frac) < 1.0:
        rng_np = np.random.default_rng(int(seed) + 313)
        k_keep = max(10, int(round(train_env.N * float(cfg.u16_bag_frac))))
        chosen = rng_np.choice(train_env.N, size=k_keep, replace=False).tolist()
        if train_bundle.btc_idx not in chosen:
            chosen[0] = int(train_bundle.btc_idx)
        cmask = torch.zeros(train_env.N, dtype=torch.float32, device=dev)
        cmask[chosen] = 1.0
        coin_keep = cmask.unsqueeze(0)

    ch_drop_p = torch.zeros(V15_STATE_ODD_DIM, dtype=torch.float32, device=dev)
    if not cfg.hard_mask_price:
        for idx in PRICE_V15_FULL_IDX:
            ch_drop_p[idx] = float(cfg.drop_price_p)
    if not cfg.hard_mask_carry:
        for idx in CARRY_V15_FULL_IDX:
            ch_drop_p[idx] = float(cfg.drop_carry_p)
    if not cfg.hard_mask_crowd:
        for idx in CROWD_V15_IDX:
            ch_drop_p[idx] = float(cfg.drop_crowd_p)
    use_stream_drop = bool((ch_drop_p > 0.0).any().item())

    n_it = int(cfg.total_iters)
    swa_windows = [
        (int(math.floor(n_it * 0.375)), int(math.floor(n_it * 0.625))),
        (int(math.floor(n_it * 0.5625)), int(math.floor(n_it * 0.8125))),
        (int(math.floor(n_it * 0.65)), n_it),
    ]
    swa_accs: list[dict[str, torch.Tensor] | None] = [None, None, None]
    swa_cnts: list[int] = [0, 0, 0]

    k_dro = max(1, int(math.ceil(B * float(cfg.dro_alpha))))
    log_c_lo, log_c_hi = math.log(max(cfg.cost_jitter_lo, 0.1)), math.log(max(cfg.cost_jitter_hi, 0.1))
    log_v_lo, log_v_hi = math.log(max(cfg.vol_jitter_lo, 0.1)), math.log(max(cfg.vol_jitter_hi, 0.1))

    last_actor_loss_t = torch.tensor(0.0, device=dev)
    last_critic_loss_t = torch.tensor(0.0, device=dev)
    c_stride = max(int(cfg.critic_step_stride), 1)

    for it in range(n_it):
        t_starts = torch.randint(min_t_start, max_start, (B,), dtype=torch.long, device=dev, generator=gen_gpu)
        cost_mult_b = torch.exp(log_c_lo + (log_c_hi - log_c_lo) * torch.rand(B, device=dev, generator=gen_gpu))
        vol_mult_b = torch.exp(log_v_lo + (log_v_hi - log_v_lo) * torch.rand((B, 1), device=dev, generator=gen_gpu))
        vol_mult_coin = torch.exp(-0.10 + 0.20 * torch.rand((B, train_env.N), device=dev, generator=gen_gpu))

        w_prev = torch.zeros((B, train_env.N), dtype=torch.float32, device=dev)
        dw_last_reb = torch.zeros_like(w_prev)
        dd_init = torch.clamp(
            -float(cfg.dd_prior_mean) * torch.log(torch.rand(B, device=dev, generator=gen_gpu).clamp(min=1e-4)),
            0.0, 0.08,
        ) * (torch.rand(B, device=dev, generator=gen_gpu) < float(cfg.dd_prior_prob)).to(torch.float32)
        rw_state = RewardStateV13(
            equity=1.0 - dd_init, peak=torch.ones(B, dtype=torch.float32, device=dev), ema_dd=dd_init,
            c_pnl_hist=torch.zeros((B, 6, train_env.N), dtype=torch.float32, device=dev),
            c_scale2_hist=torch.zeros((B, 6, train_env.N), dtype=torch.float32, device=dev), hist_ptr=0,
        )

        frac = float(it) / max(float(n_it - 1), 1.0)
        noise_sd = float(cfg.action_noise_start) + (float(cfg.action_noise_end) - float(cfg.action_noise_start)) * frac
        drop_mask = (
            (torch.rand(B, device=dev, generator=gen_gpu) < float(cfg.carry_dropout_p)).to(torch.float32)
            if (float(cfg.carry_dropout_p) > 0.0 and not cfg.hard_mask_carry)
            else None
        )
        odd_ch_mask = (
            (torch.rand((B, 1, V15_STATE_ODD_DIM), device=dev, generator=gen_gpu) >= ch_drop_p.view(1, 1, -1)).to(torch.float32)
            if use_stream_drop
            else None
        )

        actor.train()
        opt_a.zero_grad(set_to_none=True)
        traj_rew = torch.zeros(B, dtype=torch.float32, device=dev)
        gate_reg_acc = torch.tensor(0.0, device=dev)
        n_reb_steps = 0
        discount = 1.0
        buf_odd: list[torch.Tensor] = []
        buf_even: list[torch.Tensor] = []
        buf_rew: list[torch.Tensor] = []
        a_cov = max(float(cfg.ema_cover), float(env_cfg.ema_alpha))

        for h_step in range(H):
            t_obs = t_starts + h_step
            t_ret = torch.clamp(t_obs + 1, max=train_env.T - 1)
            eq_dd = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
            cov_t = train_env.cov_shrunk[t_obs]
            cov_t_jit = cov_t * (vol_mult_b.unsqueeze(-1) ** 2)
            p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
            s_odd, s_even = train_env.build_obs_fast(t_obs, w_prev, dw_last_reb, eq_dd, port_vol, h_step)
            alive_t = train_env.alive[t_obs].to(torch.float32)
            if coin_keep is not None:
                alive_t = alive_t * coin_keep
                cm3 = coin_keep.unsqueeze(-1)
                s_odd = s_odd * cm3
                s_even = s_even * cm3

            if (h_step % reb) == 0:
                s_odd_in = (s_odd * odd_ch_mask) if odd_ch_mask is not None else s_odd
                mu, _ = actor(s_odd_in, s_even, drop_carry_mask=drop_mask)
                if float(cfg.gate_reg_coef) > 0.0 and actor.last_simplex_w is not None and actor.last_avail_mask is not None:
                    gate_reg_acc = gate_reg_acc + simplex_gate_entropy_loss_v15(actor.last_simplex_w, actor.last_avail_mask)
                    n_reb_steps += 1
                if noise_sd > 0.0:
                    eps = torch.randn(mu.shape, dtype=mu.dtype, device=dev, generator=gen_gpu)
                    act_raw = mu + eps * noise_sd
                else:
                    act_raw = mu
                w_exec = project_weights_v15_torch(
                    act_raw, w_prev, alive_t, train_env.v_eff[t_obs] * vol_mult_coin, cov_t_jit, train_env.p_corr[t_obs],
                    train_env.mkt_beta[t_obs], eq_dd, train_env.X_odd[t_obs, :, 3], train_env.X_odd[t_obs, :, 4],
                    train_env.X_even[t_obs, :, 8], train_env.v_ratio[t_obs], env_cfg,
                    brake_strength=cfg.brake_strength, ema_cover=cfg.ema_cover, rel_share_cap=cfg.rel_share_cap,
                    beta_neut=cfg.beta_neut, m_mkt_t=train_env.m_mkt[t_obs],
                    ema_alpha_override=1.0 if h_step == 0 else None, apply_deadband=(h_step > 0),
                )
                dw_last_reb = (w_exec - w_prev).detach() if h_step == 0 else (w_exec - w_prev)
            else:
                if float(cfg.brake_strength) > 0.0:
                    sgn_p = torch.sign(w_prev.detach())
                    opp42 = torch.relu(-sgn_p * train_env.X_odd[t_obs, :, 4])
                    opp18 = torch.relu(-sgn_p * train_env.X_odd[t_obs, :, 3])
                    oi_p = torch.clamp(train_env.X_even[t_obs, :, 8], 0.0, 1.0)
                    v6_s = torch.clamp(train_env.v_ratio[t_obs] - 1.15, 0.0, 1.0)
                    gate = torch.clamp(0.8 * oi_p + 0.5 * v6_s, 0.0, 1.2)
                    trig = torch.maximum(
                        torch.clamp((opp42 * gate - 0.24) / 0.32, 0.0, 1.0),
                        torch.clamp((opp18 - 0.42) / 0.35, 0.0, 1.0) * torch.clamp(train_env.v_ratio[t_obs] - 1.25, 0.0, 1.0),
                    )
                    w_cov = w_prev * (1.0 - float(cfg.brake_strength) * trig)
                    w_cand = torch.where(trig > 0.18, a_cov * w_cov + (1.0 - a_cov) * w_prev, w_prev) * alive_t
                    w_exec = _project_c0_v15_zc_torch(
                        w_cand, alive_t, max_coin=float(env_cfg.max_coin),
                        max_net=0.05, max_gross=float(env_cfg.max_gross), rel_share_cap=0.0,
                        zero_center=bool(env_cfg.zero_center),
                    )
                else:
                    w_exec = w_prev * alive_t

            w_prev_rew = w_exec.detach() if h_step == 0 else w_prev
            rew, rw_state = reward_step_v15_torch(
                rw_state, w_exec, w_prev_rew, train_env.ret1[t_ret], train_env.funding[t_ret],
                train_env.vol_ref[t_obs], train_env.v6[t_obs], train_env.mkt_beta[t_obs],
                cov_t, alive_t, reward_cfg, cost_mult_b=cost_mult_b, m_mkt_t=train_env.m_mkt[t_obs],
            )
            traj_rew = traj_rew + discount * rew
            discount *= float(cfg.gamma)
            buf_odd.append(s_odd.detach())
            buf_even.append(s_even.detach())
            buf_rew.append(rew.detach())
            w_prev = w_exec

        t_term = torch.clamp(t_starts + H, max=train_env.T - 1)
        eq_dd_t = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
        cov_term = train_env.cov_shrunk[t_term]
        p_var_t = torch.einsum('bi,bij,bj->b', w_prev, cov_term, w_prev)
        port_vol_t = torch.sqrt(p_var_t.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
        s_odd_t, s_even_t = train_env.build_obs_fast(t_term, w_prev, dw_last_reb, eq_dd_t, port_vol_t, H)
        if coin_keep is not None:
            cm3 = coin_keep.unsqueeze(-1)
            s_odd_t = s_odd_t * cm3
            s_even_t = s_even_t * cm3

        term_cvar = target_critic.cvar_value(s_odd_t, s_even_t, lambda_cvar=cfg.lambda_cvar)
        ep_val = traj_rew + discount * term_cvar
        if float(cfg.eta_dro) > 0.0 and k_dro < B:
            worst_vals = torch.topk(ep_val, k=k_dro, largest=False).values.mean()
            obj = (1.0 - float(cfg.eta_dro)) * ep_val.mean() + float(cfg.eta_dro) * worst_vals
        else:
            obj = ep_val.mean()
        act_reg = float(cfg.action_reg_coef) * (w_prev * w_prev).sum(dim=-1).mean()
        gate_reg = (float(cfg.gate_reg_coef) * gate_reg_acc / float(max(n_reb_steps, 1))) if n_reb_steps > 0 else 0.0
        actor_loss = -obj + act_reg + gate_reg
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(odd_params, float(cfg.max_grad_norm))
        torch.nn.utils.clip_grad_norm_(even_params, float(cfg.max_grad_norm))
        torch.nn.utils.clip_grad_norm_(sub_params, float(cfg.max_grad_norm))
        opt_a.step()
        last_actor_loss_t = actor_loss.detach()

        with torch.no_grad():
            q_next_seq = [target_critic(buf_odd[h_s], buf_even[h_s]) for h_s in range(1, H)]
            q_next_seq.append(target_critic(s_odd_t.detach(), s_even_t.detach()))
            q_targets: list[torch.Tensor] = [torch.zeros((B, 10), device=dev) for _ in range(H)]
            running_q = q_next_seq[H - 1]
            for h_s in range(H - 1, -1, -1):
                r_h = buf_rew[h_s].unsqueeze(-1)
                running_q = r_h + float(cfg.gamma) * (
                    (1.0 - float(cfg.gae_lambda)) * q_next_seq[h_s] + float(cfg.gae_lambda) * running_q
                )
                q_targets[h_s] = running_q
            sel_h = list(range(0, H, c_stride))
            flat_odd = torch.cat([buf_odd[i] for i in sel_h], dim=0)
            flat_even = torch.cat([buf_even[i] for i in sel_h], dim=0)
            flat_targ = torch.cat([q_targets[i] for i in sel_h], dim=0)

        critic.train()
        for _ in range(int(cfg.critic_epochs)):
            opt_c.zero_grad(set_to_none=True)
            c_loss = quantile_huber_loss_v13(critic(flat_odd, flat_even), flat_targ, critic.taus, kappa=float(cfg.huber_kappa))
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), float(cfg.max_grad_norm))
            opt_c.step()
            last_critic_loss_t = c_loss.detach()

        _foreach_polyak(target_critic, critic, float(cfg.tau))
        sched_a.step()
        sched_c.step()

        with torch.no_grad():
            sd_now = actor.state_dict()
            for wi, (w0, w1) in enumerate(swa_windows):
                if w0 <= it < w1:
                    if swa_accs[wi] is None:
                        swa_accs[wi] = {k: v.detach().float().clone() for k, v in sd_now.items()}
                    else:
                        for k, v in sd_now.items():
                            swa_accs[wi][k].add_(v.detach().float())
                    swa_cnts[wi] += 1

    # W4_06 Inner 3-Window Val-Weighted SWA on exact zero-leakage [val_start, val_end - 1)
    val_t0, val_t1 = int(split.val_start), int(split.val_end) - 1
    swa_weights_used = [0.0, 0.0, 1.0]
    valid_wins = [wi for wi in range(3) if swa_accs[wi] is not None and swa_cnts[wi] > 0]
    if bool(cfg.use_val_swa) and len(valid_wins) >= 2 and (val_t1 - val_t0) >= 48:
        cand_sds, val_ws = [], []
        base_dtypes = {k: v.dtype for k, v in actor.state_dict().items()}
        for wi in valid_wins:
            inv_n = 1.0 / float(swa_cnts[wi])
            sd_w = {k: (v * inv_n).to(dtype=base_dtypes[k]) for k, v in swa_accs[wi].items()}
            cand_sds.append(sd_w)
            actor.load_state_dict(sd_w)
            wv, _ = deterministic_rollout_v15_actor(actor, eval_env, t_start=val_t0, t_end=val_t1, cfg=cfg, record_gates=False)
            val_ws.append(wv)
        vm = eval_val_r6_metrics_batch(
            np.stack(val_ws, axis=0), eval_bundle, split.val_start, split.val_end,
            fee_rate=reward_cfg.fee_rate, impact_coef=reward_cfg.impact_coef,
            funding_reward_mult=reward_cfg.funding_reward_mult, w_cost_extra=reward_cfg.w_cost_extra,
            target_vol_ann=reward_cfg.target_vol_ann,
        )
        j_w = vm['J']
        p_sm = np.exp((j_w - np.max(j_w)) / 2.0)
        p_sm = p_sm / np.maximum(np.sum(p_sm), 1e-12)
        p_w = 0.85 * p_sm + 0.15 / float(len(valid_wins))
        blended_sd = {k: sum(float(p_w[i]) * cand_sds[i][k].float() for i in range(len(valid_wins))).to(dtype=base_dtypes[k]) for k in base_dtypes}
        actor.load_state_dict(blended_sd)
        swa_weights_used = [round(float(p_w[valid_wins.index(wi)]), 4) if wi in valid_wins else 0.0 for wi in range(3)]
    elif swa_accs[2] is not None and swa_cnts[2] > 0:
        inv_n = 1.0 / float(swa_cnts[2])
        actor.load_state_dict({k: (v * inv_n).to(dtype=actor.state_dict()[k].dtype) for k, v in swa_accs[2].items()})

    w_val_oos, val_summary = None, None
    if (val_t1 - val_t0) >= 24:
        w_val_oos, _ = deterministic_rollout_v15_actor(actor, eval_env, t_start=val_t0, t_end=val_t1, cfg=cfg, record_gates=False)
        vm_f = eval_val_r6_metrics_batch(
            w_val_oos[None, :, :], eval_bundle, split.val_start, split.val_end,
            fee_rate=reward_cfg.fee_rate, impact_coef=reward_cfg.impact_coef,
            funding_reward_mult=reward_cfg.funding_reward_mult, w_cost_extra=reward_cfg.w_cost_extra,
            target_vol_ann=reward_cfg.target_vol_ann,
        )
        val_summary = {k: round(float(vm_f[k][0]), 4) for k in ('sr1', 'sr2', 'r6_sr', 'calmar2', 'J')}

    w_test_oos, roll_info = deterministic_rollout_v15_actor(
        actor, eval_env, t_start=split.test_start, t_end=split.test_end, cfg=cfg, record_gates=True
    )
    flog = {
        'refit': split.refit, 'seed': int(seed),
        'actor_loss_end': round(float(last_actor_loss_t.item()), 5),
        'critic_loss_end': round(float(last_critic_loss_t.item()), 5),
        'gate_mean': roll_info.get('gate_mean'), 'gate_std': roll_info.get('gate_std'),
        'swa_weights': swa_weights_used, 'val_metrics': val_summary,
        'w_val_oos': w_val_oos, 'w_test_oos': w_test_oos,
    }
    return actor, critic, flog
