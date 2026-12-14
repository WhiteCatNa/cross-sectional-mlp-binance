"""Mode B: Pure 1-Hour Independent Odd-Symmetric CVaR-SHAC Deep RL Engine (Bit-Exact 0.00e+00 FP32).

Adapts the 60-agent V15/V16 breakthroughs cleanly to native 1h Binance Perpetual Futures physics:
  1. Dynamic Prefix-Based Stream Slicing from `odd_names` / `even_names` (ZERO hardcoded column indices!):
     - `p_*` -> Price / Idio / 1h Taker Order-Flow stream
     - `c_fund_*` + `c_basis_*` (or `c_basis_*` only when `carry_mode='basis_only'`) -> Carry / Basis stream
     - `k_*` -> Causal-lagged Crowd stream
     - Strict stream sealing (`hard_mask_price`, `hard_mask_carry`, `hard_mask_crowd`) across both odd & even inputs.
  2. Exact 0.00e+00 FP32 Odd-Symmetric `StreamNorm1HActor` & Sign-Even `CVaR1HCritic`:
     - Stream-RMS-Locked Bipartite N-Invariant Simplex Actor (zero bias on all odd paths, `torch.sqrt(... + 1e-12)`).
     - Sign-even 10-quantile CVaR Critic combining symmetric `0.5*(f(+x)+f(-x))` and explicit `abs(x)` / `x^2` projections.
  3. Native 1h Anti-Fee-Death Execution (`Fast1HCryptoEnv` & `project_weights_1h_torch`):
     - `bars_per_year=8760.0`, `fee_rate=0.0004`, `impact_coef_1h=0.05` (exact apples-to-apples impact with 4h!).
     - Configurable `rebalance_bars` (4h / 6h / 12h), `ema_alpha`, proportional `deadband`,
       1h Fast SqueezeBrake (6h/24h adverse momentum + 1h `v6/vol_ref` spike + `e_oi_d24h`),
       Row-L2-Normalized causal ZCA (`window=336h`), EW 16-coin `mkt_beta` orth (`window=504h`),
       Post-Brake Strict Zero-Centering (`max_net=0.05`), and 1h `Prem168_Z` market-state vol scaling!
  4. 1h-Calibrated `R6.1_AntiHack` Reward (`RewardConfig1H` & `reward_step_1h_torch`):
     - Calibrated to 1h bar variance `1/sqrt(8760)` with strong `w_cost_extra` to eliminate 1h fee-bleed,
       exact 1.0x negative funding payment accounting, vol-target band, downside semi-variance, smooth DD, and
       differentiable 12h rolling + 1h single-coin squeeze tail penalties.
  5. Double-Purged 1h Validation Gating (`eval_val_r6_metrics_batch_1h` & `compute_eb_condrg_fold_weights_1h`):
     - Preserves exact 168-bar (7-day) purge gap before `test_start` (`[val_start, val_end - 1)`).
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from roles.rsi_20261115.rl_crypto_next.core_env import (
    PORT_EVEN_DIM,
    PORT_ODD_DIM,
    CryptoFoldSplit,
    build_portfolio_features_torch,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_DAY_1H,
    BARS_PER_YEAR_1H,
    DEFAULT_1H_BUNDLE_PATH,
    PURGE_BARS_1H,
    HourlyMarketBundle,
)
from roles.rsi_20261115.rl_crypto_next.models_v7 import _ortho_init
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import (
    QUANTILE_TAUS_10,
    _foreach_polyak,
    quantile_huber_loss_v13,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    BipartiteNInvariantRouterV15,
    _project_c0_v15_zc_torch,
)

DEFAULT_FEE_RATE_1H = 0.0004
DEFAULT_IMPACT_COEF_1H = 0.05


# ==============================================================================
# 1. Dynamic Prefix-Based Stream & Channel Resolution (ZERO Hardcoded Indices!)
# ==============================================================================
@dataclass(frozen=True)
class StreamSpec1H:
    """Resolved dynamic channel indices derived purely from `odd_names` and `even_names`."""

    market_odd_dim: int
    market_even_dim: int
    state_odd_dim: int
    state_even_dim: int
    price_idx: tuple[int, ...]
    carry_fund_idx: tuple[int, ...]
    carry_basis_idx: tuple[int, ...]
    carry_full_idx: tuple[int, ...]
    crowd_idx: tuple[int, ...]
    port_odd_idx: tuple[int, int]
    even_carry_idx: tuple[int, ...]
    even_crowd_idx: tuple[int, ...]
    even_xs_idx: tuple[int, ...]
    mom6_idx: int
    mom24_idx: int
    oi_d24_even_idx: int | None
    mkt_prem_even_idx: int | None


def _find_best_momentum_idx(odd_names: Sequence[str], price_idx: Sequence[int], horizon_h: int) -> int:
    """Resolve 6h / 24h momentum channel inside `p_*` strictly by channel name."""
    if not price_idx:
        return 0
    h_str = str(int(horizon_h))
    exact_cands = (
        f'p_mom{h_str}h',
        f'p_mom_{h_str}h',
        f'p_ret{h_str}h',
        f'p_ret_{h_str}h',
        f'p_m{h_str}h',
        f'p_m{h_str}',
        f'p_r{h_str}h',
        f'p_r{h_str}',
    )
    low_map = {i: odd_names[i].lower() for i in price_idx}
    for cand in exact_cands:
        for i in price_idx:
            if low_map[i] == cand:
                return int(i)
    # Prefer non-taker, non-idio momentum channels containing `{h}h`
    for i in price_idx:
        nm = low_map[i]
        if f'{h_str}h' in nm and 'taker' not in nm and 'idio' not in nm and 'rk' not in nm:
            return int(i)
    for i in price_idx:
        nm = low_map[i]
        if f'{h_str}h' in nm and 'taker' not in nm:
            return int(i)
    for i in price_idx:
        nm = low_map[i]
        if f'_{h_str}' in nm or nm.endswith(h_str):
            if 'taker' not in nm:
                return int(i)
    return int(price_idx[0])


def _find_even_idx(even_names: Sequence[str], exact: Sequence[str], substrings: Sequence[str]) -> int | None:
    lows = [str(n).lower() for n in even_names]
    for ex in exact:
        ex_l = ex.lower()
        for i, nm in enumerate(lows):
            if nm == ex_l:
                return int(i)
    for sub in substrings:
        sub_l = sub.lower()
        for i, nm in enumerate(lows):
            if sub_l in nm:
                return int(i)
    return None


def resolve_1h_stream_spec(odd_names: Sequence[str], even_names: Sequence[str]) -> StreamSpec1H:
    """Resolve all 1h odd/even stream slices dynamically from channel name prefixes."""
    onames = [str(x) for x in odd_names]
    enames = [str(x) for x in even_names]
    mo_dim = len(onames)
    me_dim = len(enames)

    price_idx = tuple(i for i, n in enumerate(onames) if n.startswith('p_'))
    carry_fund_idx = tuple(i for i, n in enumerate(onames) if n.startswith('c_fund_'))
    carry_basis_idx = tuple(i for i, n in enumerate(onames) if n.startswith('c_basis_'))
    carry_full_idx = tuple(i for i, n in enumerate(onames) if n.startswith('c_'))
    crowd_idx = tuple(i for i, n in enumerate(onames) if n.startswith('k_'))

    if not price_idx:
        raise ValueError(f'No `p_*` Price/Taker channels found in odd_names={onames}')
    if not carry_full_idx:
        raise ValueError(f'No `c_*` Carry/Basis channels found in odd_names={onames}')
    if not crowd_idx:
        raise ValueError(f'No `k_*` Crowd channels found in odd_names={onames}')

    port_odd_idx = (mo_dim, mo_dim + 1)

    even_carry_idx = tuple(
        i for i, n in enumerate(enames)
        if any(tok in n.lower() for tok in ('fund', 'prem', 'basis', 'carry'))
    )
    even_crowd_idx = tuple(
        i for i, n in enumerate(enames)
        if any(tok in n.lower() for tok in ('oi', 'lsr', 'crowd', 'ls_'))
    )
    global_even = {
        i for i, n in enumerate(enames)
        if any(tok in n.lower() for tok in ('mkt_', 'hours_to_funding', 'near_funding', 'hour_sin', 'hour_cos'))
    }
    xs_even = [i for i in range(me_dim) if i not in global_even]
    # Include portfolio `abs_w` (first portfolio even feature at index me_dim) for cross-sectional dispersion
    xs_even.append(me_dim)
    if not xs_even:
        xs_even = list(range(me_dim + PORT_EVEN_DIM))

    mom6_idx = _find_best_momentum_idx(onames, price_idx, 6)
    mom24_idx = _find_best_momentum_idx(onames, price_idx, 24)
    oi_d24_idx = _find_even_idx(enames, ('e_oi_d24h', 'e_oi_d24'), ('oi_d24', 'oi_d', 'oi'))
    mkt_prem_idx = _find_even_idx(enames, ('e_mkt_prem168_z', 'e_mkt_prem_168_z'), ('mkt_prem', 'prem168'))

    return StreamSpec1H(
        market_odd_dim=mo_dim,
        market_even_dim=me_dim,
        state_odd_dim=mo_dim + PORT_ODD_DIM,
        state_even_dim=me_dim + PORT_EVEN_DIM,
        price_idx=price_idx,
        carry_fund_idx=carry_fund_idx,
        carry_basis_idx=carry_basis_idx,
        carry_full_idx=carry_full_idx,
        crowd_idx=crowd_idx,
        port_odd_idx=port_odd_idx,
        even_carry_idx=even_carry_idx,
        even_crowd_idx=even_crowd_idx,
        even_xs_idx=tuple(xs_even),
        mom6_idx=mom6_idx,
        mom24_idx=mom24_idx,
        oi_d24_even_idx=oi_d24_idx,
        mkt_prem_even_idx=mkt_prem_idx,
    )


# ==============================================================================
# 2. Strictly Causal 1h Physics Panels (0.00e+00 Future Poison & Sign-Even!)
# ==============================================================================
def compute_causal_ew_mkt_beta_1h_panel(
    ret1: np.ndarray,
    alive: np.ndarray,
    *,
    window: int = 504,
    min_periods: int = 96,
) -> np.ndarray:
    """Strictly causal (<= t), 0.00e+00 sign-even 504h (21d) rolling Equal-Weight Market Beta [T, N]."""
    al = np.asarray(alive, dtype=bool)
    af = al.astype(np.float64)
    r = np.where(al, np.nan_to_num(np.asarray(ret1, dtype=np.float64), nan=0.0), 0.0)
    T, N = r.shape
    na = np.maximum(af.sum(axis=1, keepdims=True), 1.0)
    r_ew = (r * af).sum(axis=1, keepdims=True) / na

    cs_a = np.vstack([np.zeros((1, N)), np.cumsum(af, axis=0)])
    cs_r = np.vstack([np.zeros((1, N)), np.cumsum(r, axis=0)])
    cs_m = np.vstack([np.zeros((1, N)), np.cumsum(r_ew * af, axis=0)])
    cs_rm = np.vstack([np.zeros((1, N)), np.cumsum(r * r_ew * af, axis=0)])
    cs_m2 = np.vstack([np.zeros((1, N)), np.cumsum((r_ew * r_ew) * af, axis=0)])

    idx = np.arange(T)
    st = np.maximum(0, idx - int(window) + 1)
    cnt = cs_a[idx + 1] - cs_a[st]
    cnt_safe = np.maximum(cnt, 1.0)
    mr = (cs_r[idx + 1] - cs_r[st]) / cnt_safe
    mm = (cs_m[idx + 1] - cs_m[st]) / cnt_safe
    cov_rm = (cs_rm[idx + 1] - cs_rm[st]) / cnt_safe - mr * mm
    var_m = np.maximum((cs_m2[idx + 1] - cs_m2[st]) / cnt_safe - mm * mm, 1e-10)
    beta_raw = np.clip(cov_rm / var_m, -0.5, 3.0)
    eff_min = float(min(int(min_periods), max(24, int(window) // 4)))
    return np.where(al & (cnt >= eff_min), beta_raw, np.where(al, 1.0, 0.0)).astype(np.float32)


def compute_causal_row_norm_zca_1h_panel(
    ret1: np.ndarray,
    alive: np.ndarray,
    *,
    window: int = 336,
    lam: float = 0.35,
    min_periods: int = 24,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Strictly causal (<= t), 0.00e+00 sign-even Row-L2-Normalized 336h (14d) ZCA P_corr^{1/2} [T, N, N]."""
    T, N = ret1.shape
    out = np.broadcast_to(np.eye(N, dtype=np.float32), (T, N, N)).copy()
    if float(lam) <= 1e-8 or N < 2 or T == 0:
        return out

    al = np.asarray(alive, dtype=bool)
    af = al.astype(np.float64)
    r_clean = np.where(al & np.isfinite(ret1), np.asarray(ret1, dtype=np.float64), 0.0)
    lam_f = float(np.clip(lam, 0.0, 0.90))
    w = max(int(window), 2)
    min_p = float(max(int(min_periods), 6))

    # Sequential prefix sums guarantee bit-exact causality on [:cut] under future poison at [cut:]!
    cs_a = np.zeros((T + 1, N), dtype=np.float64)
    cs_r = np.zeros((T + 1, N), dtype=np.float64)
    cs_r2 = np.zeros((T + 1, N), dtype=np.float64)
    cs_rr = np.zeros((T + 1, N, N), dtype=np.float64)
    cs_aa = np.zeros((T + 1, N, N), dtype=np.float64)

    cs_a[1:] = np.cumsum(af, axis=0)
    cs_r[1:] = np.cumsum(r_clean, axis=0)
    cs_r2[1:] = np.cumsum(r_clean * r_clean, axis=0)
    cs_rr[1:] = np.cumsum(r_clean[:, :, None] * r_clean[:, None, :], axis=0)
    cs_aa[1:] = np.cumsum(af[:, :, None] * af[:, None, :], axis=0)

    eye_n = np.eye(N, dtype=np.float64)[None, :, :]
    ar = np.arange(N)

    for c0 in range(0, T, int(chunk_size)):
        c1 = min(T, c0 + int(chunk_size))
        idx = np.arange(c0, c1)
        st = np.maximum(0, idx - w + 1)

        cnt = cs_a[idx + 1] - cs_a[st]                      # [C, N]
        cnt_safe = np.maximum(cnt, 1.0)
        mean = (cs_r[idx + 1] - cs_r[st]) / cnt_safe        # [C, N]
        var = np.maximum((cs_r2[idx + 1] - cs_r2[st]) / cnt_safe - mean * mean, 1e-10)
        inv_sd = 1.0 / np.sqrt(var)

        cnt_pair = np.maximum(cs_aa[idx + 1] - cs_aa[st], 1.0)
        e_rr = (cs_rr[idx + 1] - cs_rr[st]) / cnt_pair
        cov = e_rr - mean[:, :, None] * mean[:, None, :]
        corr = cov * inv_sd[:, :, None] * inv_sd[:, None, :]

        ok = al[idx] & (cnt >= min_p)                       # [C, N]
        ok_f = ok.astype(np.float64)
        pair_ok = ok_f[:, :, None] * ok_f[:, None, :]
        corr = np.clip(corr * pair_ok, -0.65, 0.65)
        corr = 0.5 * (corr + np.swapaxes(corr, -1, -2))
        corr[:, ar, ar] = 1.0

        mat = (1.0 - lam_f) * eye_n + lam_f * corr
        evals, evecs = np.linalg.eigh(mat)
        evals = np.maximum(evals, 0.15)
        inv_sqrt = np.power(evals, -0.5)
        p = np.matmul(evecs * inv_sqrt[:, None, :], np.swapaxes(evecs, -1, -2))
        row_n = np.sqrt(np.maximum(np.sum(p * p, axis=2, keepdims=True), 1e-12))
        out[c0:c1] = (p / row_n).astype(np.float32)

    return out


def compute_1h_eff_vol_panel(
    vol_ref: np.ndarray,
    v6: np.ndarray,
    alive: np.ndarray,
    *,
    squeeze_v6_mult: float = 0.85,
    vol_floor_rel: float = 0.82,
    vol_floor: float = 0.0025,
) -> np.ndarray:
    """Strictly causal (per-bar), 0.00e+00 sign-even 1h SqueezeGuard effective volatility [T, N]."""
    v_ref = np.maximum(np.nan_to_num(np.asarray(vol_ref, dtype=np.float64), nan=float(vol_floor)), float(vol_floor))
    v6_c = np.maximum(np.nan_to_num(np.asarray(v6, dtype=np.float64), nan=float(vol_floor)), float(vol_floor))
    al = np.asarray(alive, dtype=bool)
    v = v_ref.copy()
    if float(squeeze_v6_mult) > 0.0:
        v = np.maximum(v, float(squeeze_v6_mult) * v6_c)
    if float(vol_floor_rel) > 0.0:
        masked = np.where(al, v_ref, np.nan)
        with np.errstate(all='ignore'):
            med = np.nanmedian(masked, axis=1, keepdims=True)
        med = np.where(np.isfinite(med), med, float(vol_floor))
        v = np.maximum(v, float(vol_floor_rel) * med)
    return np.where(al, v, 1.0).astype(np.float32)


def compute_causal_1h_market_state_vol_panel(
    bundle: HourlyMarketBundle,
    *,
    stream_spec: StreamSpec1H | None = None,
    ema_span: int = 48,
    strength: float = 0.36,
    tau: float = 1.50,
    rebalance_bars: int = 6,
    mult_deadband: float = 0.03,
    norm_win: int = BARS_PER_YEAR_1H,
    min_periods: int = 168,
) -> np.ndarray:
    """Strictly causal (<= t), 0.00e+00 sign-even 1h Prem168_Z Market-State Vol Multiplier [T]."""
    spec = stream_spec if stream_spec is not None else resolve_1h_stream_spec(bundle.odd_names, bundle.even_names)
    al = np.asarray(bundle.alive, dtype=bool)
    af = al.astype(np.float64)
    na = np.maximum(af.sum(axis=1), 1.0)
    T = al.shape[0]
    if T == 0:
        return np.ones(0, dtype=np.float32)

    if spec.mkt_prem_even_idx is not None:
        # Directly consume causal sign-even `e_mkt_prem168_z` from bundle.X_even
        xe_ch = np.nan_to_num(np.asarray(bundle.X_even[:, :, spec.mkt_prem_even_idx], dtype=np.float64), nan=0.0)
        raw_s = np.clip((xe_ch * af).sum(axis=1) / na, -3.0, 3.0)
    else:
        # Sign-even fallback from |c_basis_*| causal rolling z-score
        b_idx = spec.carry_basis_idx if spec.carry_basis_idx else spec.carry_full_idx
        xo_b = np.nan_to_num(np.asarray(bundle.X_odd[:, :, b_idx], dtype=np.float64), nan=0.0)
        prem_abs = (np.tanh(np.abs(xo_b).mean(axis=-1)) * af).sum(axis=1) / na
        idx = np.arange(T)
        cs = np.concatenate([[0.0], np.cumsum(prem_abs)])
        cs2 = np.concatenate([[0.0], np.cumsum(prem_abs * prem_abs)])
        st = np.maximum(0, idx - int(norm_win) + 1)
        cnt = np.maximum((idx - st + 1).astype(np.float64), 1.0)
        mu = (cs[idx + 1] - cs[st]) / cnt
        var = np.maximum((cs2[idx + 1] - cs2[st]) / cnt - mu * mu, 1e-8)
        raw_s = np.clip(np.where(cnt >= float(min_periods), (prem_abs - mu) / np.sqrt(var), 0.0), -3.0, 3.0)

    if int(ema_span) > 1:
        a = 2.0 / (float(ema_span) + 1.0)
        sm = np.empty_like(raw_s)
        sm[0] = raw_s[0]
        for t in range(1, T):
            sm[t] = a * raw_s[t] + (1.0 - a) * sm[t - 1]
    else:
        sm = raw_s

    m_raw = np.exp(float(strength) * np.tanh(sm / float(tau)))
    out = np.ones(T, dtype=np.float32)
    m_cur = 1.0
    reb = max(int(rebalance_bars), 1)
    for t in range(T):
        if (t % reb) == 0 and abs(float(m_raw[t]) - m_cur) >= float(mult_deadband):
            m_cur = float(m_raw[t])
        out[t] = np.float32(m_cur)
    return out


# ==============================================================================
# 3. Exact 0.00e+00 FP32 Odd-Symmetric StreamNorm1HActor & Sign-Even CVaR1HCritic
# ==============================================================================
class StreamNorm1HActor(nn.Module):
    """Bit-Exact 0.00e+00 FP32 Odd-Symmetric 1h Stream-RMS-Locked Bipartite Simplex Actor."""

    def __init__(
        self,
        odd_names: Sequence[str],
        even_names: Sequence[str],
        *,
        d_model: int = 64,
        k_coarse: int = 4,
        tau_coarse: float = 0.35,
        k_fine: int = 8,
        tau_fine: float = 0.25,
        tau_gate: float = 0.50,
        stream_target_rms: float = 0.35,
        carry_mode: str = 'full',          # 'full' | 'basis_only' | 'fund_only'
        hard_mask_price: bool = False,
        hard_mask_carry: bool = False,
        hard_mask_crowd: bool = False,
        odd_skip_scale: float = 0.25,
        router_scale: float = 0.35,
    ) -> None:
        super().__init__()
        self.stream_spec = resolve_1h_stream_spec(odd_names, even_names)
        self.odd_dim = self.stream_spec.state_odd_dim
        self.even_dim = self.stream_spec.state_even_dim
        self.carry_mode = str(carry_mode)
        self.hard_mask_price = bool(hard_mask_price)
        self.hard_mask_carry = bool(hard_mask_carry)
        self.hard_mask_crowd = bool(hard_mask_crowd)
        self.tau_gate = float(tau_gate)
        self.stream_target_rms = float(stream_target_rms)
        self.odd_skip_scale = float(odd_skip_scale)
        self.router_scale = float(router_scale)

        p_idx = self.stream_spec.price_idx
        if self.carry_mode == 'basis_only':
            c_idx = self.stream_spec.carry_basis_idx or self.stream_spec.carry_full_idx
        elif self.carry_mode == 'fund_only':
            c_idx = self.stream_spec.carry_fund_idx or self.stream_spec.carry_full_idx
        else:
            c_idx = self.stream_spec.carry_full_idx
        k_idx = self.stream_spec.crowd_idx

        self.register_buffer('idx_price', torch.tensor(p_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_carry', torch.tensor(c_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_crowd', torch.tensor(k_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_port_odd', torch.tensor(self.stream_spec.port_odd_idx, dtype=torch.long), persistent=False)
        self.register_buffer('idx_xs_even', torch.tensor(self.stream_spec.even_xs_idx, dtype=torch.long), persistent=False)

        # Strict even-channel sealing matching hard_mask_carry & hard_mask_crowd!
        even_mask = torch.ones(self.even_dim, dtype=torch.float32)
        if self.hard_mask_carry:
            for ch in self.stream_spec.even_carry_idx:
                if ch < self.even_dim:
                    even_mask[ch] = 0.0
        if self.hard_mask_crowd:
            for ch in self.stream_spec.even_crowd_idx:
                if ch < self.even_dim:
                    even_mask[ch] = 0.0
        self.register_buffer('even_stream_mask', even_mask.view(1, 1, -1), persistent=False)

        # Strictly zero-bias linear encoders on all odd paths
        self.enc_price = nn.Linear(len(p_idx), d_model, bias=False)
        self.enc_carry = nn.Linear(len(c_idx), d_model, bias=False)
        self.enc_crowd = nn.Linear(len(k_idx), d_model, bias=False)

        self.even_enc = nn.Sequential(
            nn.Linear(self.even_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.coll_glob_proj = nn.Sequential(nn.Linear(3, 16), nn.LayerNorm(16), nn.Tanh())
        self.coll_coin_proj = nn.Sequential(nn.Linear(3, 16), nn.LayerNorm(16), nn.Tanh())

        reg_in = self.even_dim + len(self.stream_spec.even_xs_idx)
        self.reg_ln = nn.LayerNorm(reg_in)
        self.film_global = nn.Sequential(nn.Linear(reg_in + 16, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 3))
        self.film_coin = nn.Linear(d_model + 16, 3, bias=False)
        self.carry_brake = nn.Sequential(nn.Linear(d_model + 16, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.film_mid = nn.Linear(d_model + 16, d_model, bias=True)

        self.router = BipartiteNInvariantRouterV15(
            d_model, k_coarse=k_coarse, tau_coarse=tau_coarse, k_fine=k_fine, tau_fine=tau_fine
        )
        self.odd_mid = nn.Linear(d_model, d_model, bias=False)
        self.mu_head = nn.Linear(d_model, 1, bias=False)
        self.mu_skip = nn.Linear(d_model, 1, bias=False)

        self.inert_odd = nn.Linear(PORT_ODD_DIM, 1, bias=False)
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

    def param_groups_1h(self) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        odd_mods = (self.enc_price, self.enc_carry, self.enc_crowd, self.odd_mid, self.mu_head, self.mu_skip, self.inert_odd)
        sub_mods = (self.router, self.carry_brake, self.inert_gate, self.gain_head, self.coll_glob_proj, self.coll_coin_proj)
        odd_p = [p for m in odd_mods for p in m.parameters()]
        sub_p = [p for m in sub_mods for p in m.parameters()]
        used_ids = {id(p) for p in odd_p} | {id(p) for p in sub_p}
        even_p = [p for p in self.parameters() if id(p) not in used_ids]
        return odd_p, even_p, sub_p

    def _sym_rms_lock(self, h_pos: torch.Tensor, h_neg: torch.Tensor, mask_bn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Bit-exact 0.00e+00 FP32 symmetric cross-sectional Stream-RMS-Lock."""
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N = s_odd.shape[0], s_odd.shape[1]
        D = self.enc_price.out_features
        z0 = torch.zeros((B, N, D), dtype=s_odd.dtype, device=s_odd.device)

        if self.hard_mask_price:
            hp_p, hp_n, mp = z0, z0, torch.zeros_like(alive)
        else:
            xp = s_odd.index_select(-1, self.idx_price)
            hp_p, hp_n = self._sym_rms_lock(torch.tanh(self.enc_price(xp)), torch.tanh(self.enc_price(-xp)), alive)
            mp = alive

        if self.hard_mask_carry:
            hc_p, hc_n, mc = z0, z0, torch.zeros_like(alive)
        else:
            xc = s_odd.index_select(-1, self.idx_carry)
            mc = alive * carry_scale.squeeze(-1)
            hc_p, hc_n = self._sym_rms_lock(
                torch.tanh(self.enc_carry(xc)) * carry_scale,
                torch.tanh(self.enc_carry(-xc)) * carry_scale,
                mc,
            )

        if self.hard_mask_crowd:
            hk_p, hk_n, mk = z0, z0, torch.zeros_like(alive)
        else:
            xk = s_odd.index_select(-1, self.idx_crowd)
            # Bit-exact sign-even availability mask (handles pre-LSR zero-imputed history cleanly)
            k_avail = (xk.abs().sum(dim=-1) > 1e-8).to(s_odd.dtype)
            mk = alive * k_avail
            hk_p, hk_n = self._sym_rms_lock(torch.tanh(self.enc_crowd(xk)), torch.tanh(self.enc_crowd(-xk)), mk)

        avail_3 = torch.stack([mp, mc, mk], dim=-1)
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
        # Apply stream sealing BEFORE deriving alive so masked even channels have 0.00e+00 effect!
        se_masked = s_even * self.even_stream_mask
        alive = (se_masked.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        af = alive.unsqueeze(-1)
        has_alive = (alive.sum(dim=-1, keepdim=True) > 0.5).to(s_odd.dtype)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)

        se_clean = se_masked * af
        h_even = self.even_enc(se_clean) * af
        ac_g, ac_s, af_g, af_s, rg = self.router.precompute_even(h_even, alive)

        if self.hard_mask_carry:
            carry_scale = torch.zeros((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)
        elif drop_carry_mask is not None:
            carry_scale = (1.0 - drop_carry_mask.to(s_odd.dtype)).view(-1, 1, 1)
        else:
            carry_scale = torch.ones((s_odd.shape[0], 1, 1), dtype=s_odd.dtype, device=s_odd.device)

        hp_p, hc_p, hk_p, hp_n, hc_n, hk_n, avail_3 = self._compute_streams_locked(s_odd, alive, carry_scale)

        def _sym_cos(a_p: torch.Tensor, b_p: torch.Tensor, a_n: torch.Tensor, b_n: torch.Tensor) -> torch.Tensor:
            np_ = torch.sqrt((a_p * a_p).sum(dim=-1) + 1e-12) * torch.sqrt((b_p * b_p).sum(dim=-1) + 1e-12)
            nn_ = torch.sqrt((a_n * a_n).sum(dim=-1) + 1e-12) * torch.sqrt((b_n * b_n).sum(dim=-1) + 1e-12)
            return (0.5 * ((a_p * b_p).sum(dim=-1) / np_ + (a_n * b_n).sum(dim=-1) / nn_) * alive).detach()

        coll_coin = torch.stack([
            _sym_cos(hp_p, hc_p, hp_n, hc_n),
            _sym_cos(hp_p, hk_p, hp_n, hk_n),
            _sym_cos(hc_p, hk_p, hc_n, hk_n),
        ], dim=-1)
        coll_glob = (coll_coin * af).sum(dim=1) / n_alive
        ce_glob = self.coll_glob_proj(coll_glob * 5.0)
        ce_coin = self.coll_coin_proj(coll_coin * 5.0) * af

        s_mean = se_clean.sum(dim=1) / n_alive
        s_xs = se_clean.index_select(-1, self.idx_xs_even)
        s_xs_m = s_xs.sum(dim=1) / n_alive
        s_xs_d = (s_xs - s_xs_m.unsqueeze(1)) * af
        s_xs_std = torch.sqrt((s_xs_d * s_xs_d).sum(dim=1) / n_alive + 1e-12) * has_alive
        reg_norm = self.reg_ln(torch.cat([s_mean, s_xs_std], dim=-1))

        even_ctx = torch.cat([h_even, ce_coin], dim=-1)
        l_glob = self.film_global(torch.cat([reg_norm, ce_glob], dim=-1))
        l_coin = self.film_coin(even_ctx)
        c_pen = torch.relu(self.carry_brake(even_ctx)) * 1.5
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

        p_port_pos = s_odd.index_select(-1, self.idx_port_odd)
        raw_pos = self._raw_odd_branch(hp_p, hc_p, hk_p, p_port_pos, w_simp, gamma_mid, g_inert, alive, ac_g, ac_s, af_g, af_s, rg)
        raw_neg = self._raw_odd_branch(hp_n, hc_n, hk_n, -p_port_pos, w_simp, gamma_mid, g_inert, alive, ac_g, ac_s, af_g, af_s, rg)

        gain = (0.65 + 0.85 * torch.sigmoid(self.gain_head(even_ctx)).squeeze(-1)) * alive
        mu = 0.5 * (raw_pos - raw_neg) * gain * alive
        mu = (mu - (mu.sum(dim=-1, keepdim=True) / n_alive)) * alive
        reg_mult = torch.ones(s_odd.shape[0], dtype=s_odd.dtype, device=s_odd.device)
        return mu, reg_mult


class CVaR1HCritic(nn.Module):
    """Bit-Exact 0.00e+00 FP32 Sign-Even 10-Quantile CVaR_20% Critic with `abs(x)` / `x^2` Even Projections."""

    def __init__(self, odd_dim: int, even_dim: int, d_critic: int = 64) -> None:
        super().__init__()
        self.odd_dim = int(odd_dim)
        self.even_dim = int(even_dim)
        self.n_quantiles = 10
        self.register_buffer('taus', torch.tensor(QUANTILE_TAUS_10, dtype=torch.float32), persistent=False)

        # Even encoder fuses `s_even` with exact sign-even `abs(s_odd)` & `s_odd^2` projections!
        self.enc_even = nn.Sequential(
            nn.Linear(self.even_dim + 2 * self.odd_dim, d_critic),
            nn.LayerNorm(d_critic),
            nn.GELU(),
        )
        # Zero-bias odd projection symmetrized via 0.5*(f(+x) + f(-x))
        self.enc_odd = nn.Linear(self.odd_dim, d_critic, bias=False)
        self.coin_mlp = nn.Sequential(
            nn.Linear(d_critic * 2, d_critic),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(d_critic * 2, d_critic),
            nn.GELU(),
            nn.Linear(d_critic, self.n_quantiles),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                _ortho_init(m, gain=0.8)
        _ortho_init(self.head[-1], gain=0.15)

    def forward(self, s_odd: torch.Tensor, s_even: torch.Tensor) -> torch.Tensor:
        B = s_odd.shape[0]
        alive = (s_even.abs().sum(dim=-1) > 0).to(s_odd.dtype)
        af = alive.unsqueeze(-1)
        n_alive = alive.sum(dim=-1, keepdim=True).clamp(min=1.0)

        # Bit-exact sign-even projections of s_odd: abs(-x)==abs(x) and (-x)^2==x^2 in IEEE-754 FP32!
        s_odd_abs = s_odd.abs() * af
        s_odd_sq = (s_odd * s_odd).clamp(max=25.0) * af
        he = self.enc_even(torch.cat([s_even * af, s_odd_abs, s_odd_sq], dim=-1)) * af

        ho_pair = torch.tanh(self.enc_odd(torch.cat([s_odd, -s_odd], dim=0)))
        ho_p, ho_n = ho_pair[:B] * af, ho_pair[B:] * af
        he_pair = torch.cat([he, he], dim=0)
        h_pair = self.coin_mlp(torch.cat([he_pair, torch.cat([ho_p, ho_n], dim=0)], dim=-1))
        h = 0.5 * (h_pair[:B] + h_pair[B:]) * af

        h_mean = h.sum(dim=1) / n_alive
        h_rms = torch.sqrt(((h * h) * af).sum(dim=1) / n_alive + 1e-12)
        return self.head(torch.cat([h_mean, h_rms], dim=-1))

    def cvar_value(self, s_odd: torch.Tensor, s_even: torch.Tensor, *, lambda_cvar: float = 0.30) -> torch.Tensor:
        q = self.forward(s_odd, s_even)
        q_sorted = torch.sort(q, dim=-1).values
        mean_q = q_sorted.mean(dim=-1)
        cvar_20 = q_sorted[..., :2].mean(dim=-1)
        return (1.0 - float(lambda_cvar)) * mean_q + float(lambda_cvar) * cvar_20


def simplex_gate_entropy_loss_1h(
    w_simp: torch.Tensor,
    avail_3: torch.Tensor,
    *,
    w_bal: float = 0.015,
    w_ent: float = 0.010,
    w_disp: float = 0.015,
) -> torch.Tensor:
    """Availability-aware load-balance + target-entropy + batch-dispersion regularizer."""
    n_st = avail_3.sum(dim=-1)
    multi = (n_st >= 1.5).to(w_simp.dtype)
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
    w_bar = (w_simp * m3).sum(dim=1) / multi.sum(dim=1, keepdim=True).clamp(min=1.0)
    disp_pen = torch.relu(0.08 - w_bar.std(dim=0, unbiased=False)).mean()
    return float(w_bal) * kl + float(w_ent) * ent_pen + float(w_disp) * disp_pen


# ==============================================================================
# 4. Native 1h Execution Projection, R6.1_AntiHack 1h Reward & Fast1HCryptoEnv
# ==============================================================================
@dataclass(frozen=True)
class EnvConfig1H:
    """Native 1-Hour Anti-Fee-Death Execution & Risk Projection Config."""

    rebalance_bars: int = 6              # 4h / 6h / 12h native 1h cadence
    target_vol_ann: float = 0.14
    max_gross: float = 2.0
    max_net: float = 0.05
    max_coin: float = 0.18
    deadband: float = 0.010              # Anti-fee-death proportional deadband
    ema_alpha: float = 0.22              # Smooth anti-fee-death weight EMA
    zero_center: bool = True
    dd_throttle_start: float = 0.018
    dd_throttle_slope: float = 8.0
    dd_throttle_floor: float = 0.50
    vol_floor: float = 0.0025            # 1h bar vol floor (0.5x of 4h 0.005!)
    vol_floor_rel: float = 0.82
    vol_power: float = 0.80
    squeeze_v6_mult: float = 0.85
    corr_lam: float = 0.35
    corr_window: int = 336               # 14 days in 1h bars
    beta_window: int = 504               # 21 days in 1h bars
    conviction_knee: float = 0.10

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RewardConfig1H:
    """1h-Calibrated R6.1_AntiHack Reward Config (calibrated to 1/sqrt(8760) bar variance)."""

    bars_per_year: float = float(BARS_PER_YEAR_1H)
    fee_rate: float = DEFAULT_FEE_RATE_1H
    impact_coef_1h: float = DEFAULT_IMPACT_COEF_1H
    target_vol_ann: float = 0.14
    funding_reward_mult: float = 0.85
    w_cost_extra: float = 1.20           # Strong anti-fee-bleed turnover penalty for 1h!
    w_var_quad: float = 0.003            # Kelly-invariant 1h scaling (0.5x of 4h 0.006)
    w_dn_quad: float = 0.007             # Downside semi-variance penalty (0.5x of 4h 0.014)
    dn_tau: float = 0.25
    w_dd_q: float = 0.025                # Smooth quadratic depth-weighted DD velocity
    w_ulcer: float = 0.0015              # 1h Ulcer Index penalty (0.25x of 4h per bar)
    ulcer_eta: float = 0.03              # Identical wall-clock half-life to 4h 0.12
    sq_window_bars: int = 12             # 12h rolling single-coin squeeze tail ring buffer
    w_sq_roll: float = 0.040
    sq_roll_z: float = 2.4
    w_sq1: float = 0.018
    sq1_z: float = 2.2
    sq_fund_k: float = 2.0
    w_conc_hhi: float = 0.04
    hhi_free_frac: float = 0.45
    w_vol_over: float = 0.04
    w_vol_under: float = 0.025
    vol_under_floor: float = 0.65
    w_beta: float = 0.20
    beta_free: float = 0.04
    w_net: float = 0.08
    net_free: float = 0.06

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RewardState1H:
    equity: torch.Tensor
    peak: torch.Tensor
    ema_dd: torch.Tensor
    c_pnl_hist: torch.Tensor      # [B, W, N] rolling W-hour single-coin PnL
    c_scale2_hist: torch.Tensor   # [B, W, N] rolling W-hour (|w|*vol_ref)^2
    hist_ptr: int
    sq_window: int

    @classmethod
    def zeros(cls, batch: int, n_coins: int, device: torch.device, *, sq_window: int = 12) -> 'RewardState1H':
        w = max(int(sq_window), 1)
        return cls(
            equity=torch.ones(batch, dtype=torch.float32, device=device),
            peak=torch.ones(batch, dtype=torch.float32, device=device),
            ema_dd=torch.zeros(batch, dtype=torch.float32, device=device),
            c_pnl_hist=torch.zeros((batch, w, n_coins), dtype=torch.float32, device=device),
            c_scale2_hist=torch.zeros((batch, w, n_coins), dtype=torch.float32, device=device),
            hist_ptr=0,
            sq_window=w,
        )


def _compute_1h_squeeze_trigger_torch(
    w_ref: torch.Tensor,
    mom6_t: torch.Tensor,
    mom24_t: torch.Tensor,
    oi_d24_t: torch.Tensor,
    v_ratio_t: torch.Tensor,
) -> torch.Tensor:
    """Strictly sign-even 1h Fast SqueezeBrake trigger on adverse 6h/24h mom + 1h v6/vol_ref spike."""
    sgn = torch.sign(w_ref.detach())
    opp24 = torch.relu(-sgn * mom24_t)
    opp6 = torch.relu(-sgn * mom6_t)
    oi_p = torch.clamp(oi_d24_t, 0.0, 1.0)
    v_s = torch.clamp(v_ratio_t - 1.15, 0.0, 1.0)
    gate = torch.clamp(0.8 * oi_p + 0.5 * v_s, 0.0, 1.2)
    trig_sq = torch.clamp((opp24 * gate - 0.24) / 0.32, 0.0, 1.0)
    trig_cr = torch.clamp((opp6 - 0.42) / 0.35, 0.0, 1.0) * torch.clamp(v_ratio_t - 1.25, 0.0, 1.0)
    return torch.maximum(trig_sq, trig_cr)


def project_weights_1h_torch(
    score: torch.Tensor,
    w_prev: torch.Tensor,
    alive: torch.Tensor,
    v_eff: torch.Tensor,
    cov_t: torch.Tensor,
    p_corr_t: torch.Tensor | None,
    mkt_beta_t: torch.Tensor,
    eq_dd: torch.Tensor,
    mom6_t: torch.Tensor,
    mom24_t: torch.Tensor,
    oi_d24_t: torch.Tensor,
    v_ratio_t: torch.Tensor,
    cfg: EnvConfig1H,
    *,
    brake_strength: float = 0.35,
    ema_cover: float = 0.68,
    rel_share_cap: float = 0.105,
    beta_neut: float = 0.75,
    m_mkt_t: torch.Tensor | None = None,
    ema_alpha_override: float | None = None,
    apply_deadband: bool = True,
) -> torch.Tensor:
    """Native 1h differentiable C0 projection: Row-Norm ZCA + EW mkt_beta + Prem168_Z + 1h SqueezeBrake + Zero-Center."""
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

    # Equal-Weight 16-coin Market Beta orthogonalization
    if float(beta_neut) > 0.0:
        bt = (mkt_beta_t - (mkt_beta_t * alive_f).sum(dim=-1, keepdim=True) / n_alive) * alive_f
        bt_dot = (w_risk * bt).sum(dim=-1, keepdim=True)
        bt_norm2 = (bt * bt).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        w_risk = (w_risk - float(beta_neut) * (bt_dot / bt_norm2) * bt) * alive_f
        if cfg.zero_center:
            w_risk = w_risk - (w_risk.sum(dim=-1, keepdim=True) / n_alive) * alive_f

    var_p = torch.einsum('bi,bij,bj->b', w_risk, cov_t, w_risk)
    vol_ann = torch.sqrt(var_p.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR_1H))
    dd_scale = torch.clamp(
        1.0 - torch.relu(eq_dd - float(cfg.dd_throttle_start)) * float(cfg.dd_throttle_slope),
        min=float(cfg.dd_throttle_floor),
        max=1.0,
    )
    mkt_s = m_mkt_t if m_mkt_t is not None else torch.ones_like(dd_scale)
    target_ann = float(cfg.target_vol_ann) * dd_scale * conv_gate * mkt_s
    w_target = w_risk * (target_ann / vol_ann.clamp(min=1e-4)).unsqueeze(-1) * alive_f

    trig = _compute_1h_squeeze_trigger_torch(w_target, mom6_t, mom24_t, oi_d24_t, v_ratio_t)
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

    # Post-Brake Strict Zero-Centering (`max_net=0.05`) + Hard C0 Bounds
    return _project_c0_v15_zc_torch(
        w,
        alive_f,
        max_coin=float(cfg.max_coin),
        max_net=float(cfg.max_net) if cfg.zero_center else 0.50,
        max_gross=float(cfg.max_gross),
        rel_share_cap=float(rel_share_cap),
        zero_center=bool(cfg.zero_center),
    )


def reward_step_1h_torch(
    state: RewardState1H,
    w_exec: torch.Tensor,
    w_prev: torch.Tensor,
    ret_t: torch.Tensor,
    funding_t: torch.Tensor,
    vol_ref_t: torch.Tensor,
    v6_t: torch.Tensor,
    mkt_beta_t: torch.Tensor,
    cov_t: torch.Tensor,
    alive_t: torch.Tensor,
    cfg: RewardConfig1H,
    *,
    cost_mult_b: torch.Tensor | None = None,
    m_mkt_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, RewardState1H]:
    """1h R6.1_AntiHack reward step (0.00e+00 FP32 sign-even, calibrated to 1/sqrt(8760) bar vol)."""
    alive_f = (alive_t > 0.5).to(w_exec.dtype)
    n_alive = alive_f.sum(dim=-1).clamp(min=1.0)
    dw_abs = torch.abs(w_exec - w_prev) * alive_f

    # Exact 1.0x negative funding payment accounting even when funding_reward_mult == 0.0!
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
        + float(cfg.impact_coef_1h) * torch.sum(vol_ref_t * torch.pow(dw_abs + 1e-12, 1.5), dim=-1)
    ) * cm
    net_ret = price_pnl + fund_pnl - tot_cost

    bar_vol_target = float(cfg.target_vol_ann) / math.sqrt(float(cfg.bars_per_year))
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

    # Attached rolling squeeze ring buffer (12h) + 1h single-bar squeeze penalty
    w_len = state.sq_window
    coin_pnl_t = (price_coin + fund_coin_eff) * alive_f
    coin_sc2_t = torch.pow(torch.abs(w_exec) * vol_ref_t, 2.0) * alive_f
    ptr = state.hist_ptr % w_len
    c_pnl_new = torch.cat([state.c_pnl_hist[:, :ptr], coin_pnl_t.unsqueeze(1), state.c_pnl_hist[:, ptr + 1 :]], dim=1)
    c_sc2_new = torch.cat([state.c_scale2_hist[:, :ptr], coin_sc2_t.unsqueeze(1), state.c_scale2_hist[:, ptr + 1 :]], dim=1)
    sq_roll_loss = torch.relu(-c_pnl_new.sum(dim=1) - float(cfg.sq_roll_z) * torch.sqrt(c_sc2_new.sum(dim=1) + 1e-12))
    sq_roll_pen = float(cfg.w_sq_roll) * (torch.sum(sq_roll_loss * sq_roll_loss, dim=-1) / (float(w_len) * bar_var_target))
    sq1_loss = torch.relu(-price_coin - float(cfg.sq1_z) * vol_ref_t * torch.abs(w_exec))
    sq1_pen = float(cfg.w_sq1) * (torch.sum(sq1_loss * sq1_loss, dim=-1) / bar_var_target)

    # Anti-fee-death extra turnover penalty + HHI concentration + market-state aligned vol band + beta/net discipline
    cost_pen = float(cfg.w_cost_extra) * (tot_cost / bar_vol_target)
    w_abs = torch.abs(w_exec) * alive_f
    w_sum = w_abs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    shares = w_abs / w_sum
    hhi = (shares * shares).sum(dim=-1)
    hhi_free = 1.0 / (float(cfg.hhi_free_frac) * n_alive).clamp(min=1.0)
    conc_pen = float(cfg.w_conc_hhi) * torch.relu(hhi - hhi_free)

    port_var = torch.einsum('bi,bij,bj->b', w_exec, cov_t, w_exec)
    mkt_s = m_mkt_t if m_mkt_t is not None else 1.0
    vol_util = (torch.sqrt(port_var.clamp(min=1e-12)) * math.sqrt(float(cfg.bars_per_year))) / (float(cfg.target_vol_ann) * mkt_s)
    vol_band_pen = (
        float(cfg.w_vol_over) * torch.pow(torch.relu(vol_util - 1.05), 2.0)
        + float(cfg.w_vol_under) * torch.pow(torch.relu(float(cfg.vol_under_floor) - vol_util), 2.0)
    )
    beta_exp = torch.sum(w_exec * mkt_beta_t, dim=-1)
    beta_pen = float(cfg.w_beta) * torch.pow(torch.relu(torch.abs(beta_exp) - float(cfg.beta_free)), 2.0)
    net_exp = torch.sum(w_exec, dim=-1)
    net_pen = float(cfg.w_net) * torch.pow(torch.relu(torch.abs(net_exp) - float(cfg.net_free)), 2.0)

    total = r_bud - var_pen - dn_pen - dd_q_pen - ulcer_pen - sq_roll_pen - sq1_pen - cost_pen - conc_pen - vol_band_pen - beta_pen - net_pen
    next_state = RewardState1H(
        equity=new_eq.detach(),
        peak=new_peak.detach(),
        ema_dd=new_ema_dd.detach(),
        c_pnl_hist=c_pnl_new,
        c_scale2_hist=c_sc2_new,
        hist_ptr=(ptr + 1) % w_len,
        sq_window=w_len,
    )
    return total, next_state


class Fast1HCryptoEnv:
    """Zero-sync Native 1h GPU Environment: Dynamic Streams + Row-Norm ZCA(336h) + EW mkt_beta(504h) + Prem168_Z."""

    def __init__(
        self,
        bundle: HourlyMarketBundle,
        *,
        env_cfg: EnvConfig1H,
        reward_cfg: RewardConfig1H,
        device: torch.device | str = 'cuda',
        use_prem168_mkt_vol: bool = True,
        precomputed_v_eff: np.ndarray | None = None,
        precomputed_p_corr: np.ndarray | None = None,
        precomputed_mkt_beta: np.ndarray | None = None,
        precomputed_m_mkt: np.ndarray | None = None,
    ) -> None:
        self.bundle = bundle
        self.env_cfg = env_cfg
        self.reward_cfg = reward_cfg
        self.device = torch.device(device)
        self.stream_spec = resolve_1h_stream_spec(bundle.odd_names, bundle.even_names)
        self.T, self.N = bundle.X_odd.shape[0], bundle.X_odd.shape[1]

        x_odd_np = np.asarray(bundle.X_odd, dtype=np.float32).copy()
        x_even_np = np.asarray(bundle.X_even, dtype=np.float32).copy()
        # Auditor 1 P1 fix: eliminate 0ms same-timestamp funding-snapshot execution race across ALL funding-clock channels
        # by aligning settlement countdown & near-settlement trigger to hrs%8==6 (1 full hour before 00/08/16 UTC).
        hrs_1h = bundle.timestamps.hour.to_numpy(np.int64)
        al_f = np.asarray(bundle.alive, dtype=np.float32)
        near_6_mask = ((hrs_1h % 8) == 6).astype(np.float32)[:, None] * al_f
        hrs_to_f_safe = (((6 - hrs_1h) % 8).astype(np.float32) / 7.0)[:, None] * al_f
        if 'e_near_funding_1h' in bundle.even_names:
            x_even_np[:, :, bundle.even_names.index('e_near_funding_1h')] = near_6_mask
        if 'e_hours_to_funding_norm' in bundle.even_names:
            x_even_np[:, :, bundle.even_names.index('e_hours_to_funding_norm')] = hrs_to_f_safe
        if 'c_fund_pre_settle' in bundle.odd_names and 'c_fund_last' in bundle.odd_names:
            cf_last = x_odd_np[:, :, bundle.odd_names.index('c_fund_last')]
            x_odd_np[:, :, bundle.odd_names.index('c_fund_pre_settle')] = cf_last * near_6_mask
        self.X_odd = torch.from_numpy(x_odd_np).to(self.device)
        self.X_even = torch.from_numpy(x_even_np).to(self.device)
        self.ret1 = torch.from_numpy(np.asarray(bundle.ret1, dtype=np.float32)).to(self.device)
        self.funding = torch.from_numpy(np.asarray(bundle.funding, dtype=np.float32)).to(self.device)
        self.vol_ref = torch.from_numpy(np.asarray(bundle.vol_ref, dtype=np.float32)).to(self.device)
        self.v6 = torch.from_numpy(np.asarray(bundle.v6, dtype=np.float32)).to(self.device)
        self.v_ratio = self.v6 / self.vol_ref.clamp(min=1e-4)
        self.cov_shrunk = torch.from_numpy(np.asarray(bundle.cov_shrunk, dtype=np.float32)).to(self.device)
        self.alive = torch.from_numpy(np.asarray(bundle.alive, dtype=bool)).to(self.device)

        # Dynamically resolved 1h Fast SqueezeBrake inputs (ZERO hardcoded indices!)
        self.mom6 = self.X_odd[:, :, self.stream_spec.mom6_idx]
        self.mom24 = self.X_odd[:, :, self.stream_spec.mom24_idx]
        if self.stream_spec.oi_d24_even_idx is not None:
            self.oi_d24 = self.X_even[:, :, self.stream_spec.oi_d24_even_idx]
        else:
            self.oi_d24 = torch.zeros((self.T, self.N), dtype=torch.float32, device=self.device)

        mb_np = (
            np.asarray(precomputed_mkt_beta, dtype=np.float32)
            if precomputed_mkt_beta is not None
            else compute_causal_ew_mkt_beta_1h_panel(bundle.ret1, bundle.alive, window=env_cfg.beta_window)
        )
        self.mkt_beta = torch.from_numpy(mb_np).to(self.device)

        if precomputed_m_mkt is not None:
            mm_np = np.asarray(precomputed_m_mkt, dtype=np.float32)
        elif use_prem168_mkt_vol:
            mm_np = compute_causal_1h_market_state_vol_panel(
                bundle,
                stream_spec=self.stream_spec,
                rebalance_bars=max(int(env_cfg.rebalance_bars), 6),
            )
        else:
            mm_np = np.ones(self.T, dtype=np.float32)
        self.m_mkt = torch.from_numpy(mm_np).to(self.device)

        v_eff_np = (
            np.asarray(precomputed_v_eff, dtype=np.float32)
            if precomputed_v_eff is not None
            else compute_1h_eff_vol_panel(
                bundle.vol_ref,
                bundle.v6,
                bundle.alive,
                squeeze_v6_mult=env_cfg.squeeze_v6_mult,
                vol_floor_rel=env_cfg.vol_floor_rel,
                vol_floor=env_cfg.vol_floor,
            )
        )
        self.v_eff = torch.from_numpy(v_eff_np).to(self.device)

        p_corr_np = (
            np.asarray(precomputed_p_corr, dtype=np.float32)
            if precomputed_p_corr is not None
            else compute_causal_row_norm_zca_1h_panel(
                bundle.ret1,
                bundle.alive,
                window=env_cfg.corr_window,
                lam=env_cfg.corr_lam,
            )
        )
        self.p_corr = torch.from_numpy(p_corr_np).to(self.device)

        k_cyc = max(int(env_cfg.rebalance_bars), 1)
        self._phase_sin = [math.sin(2.0 * math.pi * float(h % k_cyc) / float(k_cyc)) for h in range(k_cyc)]
        self._phase_cos = [math.cos(2.0 * math.pi * float(h % k_cyc) / float(k_cyc)) for h in range(k_cyc)]
        self._k_cyc = k_cyc

    def build_obs_fast(
        self,
        t_idx: torch.Tensor,
        w_prev: torch.Tensor,
        dw_prev: torch.Tensor,
        eq_dd: torch.Tensor,
        port_vol_ann: torch.Tensor,
        step_int: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alive_f = self.alive[t_idx].to(torch.float32)
        af = alive_f.unsqueeze(-1)
        ph = int(step_int) % self._k_cyc
        p_odd, p_even = build_portfolio_features_torch(
            w_prev,
            dw_prev,
            eq_dd,
            port_vol_ann,
            alive_f,
            step_sin=self._phase_sin[ph],
            step_cos=self._phase_cos[ph],
            target_vol_ann=self.env_cfg.target_vol_ann,
            max_coin=self.env_cfg.max_coin,
        )
        s_odd = torch.cat([self.X_odd[t_idx] * af, p_odd], dim=-1)
        s_even = torch.cat([self.X_even[t_idx] * af, p_even], dim=-1)
        return s_odd, s_even


# ==============================================================================
# 5. Double-Purged 1h Validation Evaluator & EB_CondRG_Soft Seed Gating
# ==============================================================================
def eval_val_r6_metrics_batch_1h(
    w_val_batch: np.ndarray,
    bundle: HourlyMarketBundle,
    val_start: int,
    val_end: int,
    *,
    fee_rate: float = DEFAULT_FEE_RATE_1H,
    impact_coef_1h: float = DEFAULT_IMPACT_COEF_1H,
    funding_reward_mult: float = 0.85,
    w_cost_extra: float = 1.20,
    target_vol_ann: float = 0.14,
) -> dict:
    """Strictly sign-even double-purged 1h validation evaluator over [val_start, val_end - 1) (exact 168-bar purge!)."""
    S, L, N = w_val_batch.shape
    assert L == (val_end - 1) - val_start, f'Expected L={val_end - 1 - val_start} for exact 168-bar purge, got {L}'
    idx = np.arange(val_start, val_end - 1)
    t_ret = idx + 1  # strictly <= val_end - 1 == test_start - 169!

    we = w_val_batch.astype(np.float64)
    wp = np.concatenate([np.zeros((S, 1, N), dtype=np.float64), we[:, :-1, :]], axis=1)
    dw = np.abs(we - wp)

    r = np.asarray(bundle.ret1[t_ret], dtype=np.float64)[None, :, :]
    f = np.asarray(bundle.funding[t_ret], dtype=np.float64)[None, :, :]
    vr = np.asarray(bundle.vol_ref[idx], dtype=np.float64)[None, :, :]
    v6_s = np.asarray(bundle.v6[idx], dtype=np.float64)[None, :, :]

    price_coin = we * r
    raw_fund_coin = -we * f
    price_pnl = np.sum(price_coin, axis=2)
    fund_pnl_raw = np.sum(raw_fund_coin, axis=2)
    cost_1x = float(fee_rate) * np.sum(dw, axis=2) + float(impact_coef_1h) * np.sum(vr * (dw ** 1.5), axis=2)
    nr1 = price_pnl + fund_pnl_raw - cost_1x
    nr2 = price_pnl + fund_pnl_raw - 2.0 * cost_1x

    def _sr(x: np.ndarray) -> np.ndarray:
        sd = np.std(x, axis=1, ddof=1)
        return np.where(sd > 1e-12, np.mean(x, axis=1) / sd * math.sqrt(float(BARS_PER_YEAR_1H)), 0.0)

    sr1, sr2 = _sr(nr1), _sr(nr2)
    years = float(L) / float(BARS_PER_YEAR_1H)
    eq2 = np.cumprod(np.maximum(1.0 + nr2, 1e-6), axis=1)
    pk2 = np.maximum.accumulate(np.maximum(eq2, 1.0), axis=1)
    mdd2 = np.max(np.maximum(0.0, 1.0 - eq2 / np.maximum(pk2, 1e-6)), axis=1)
    calmar2 = ((eq2[:, -1] ** (1.0 / max(years, 1e-4))) - 1.0) / np.maximum(mdd2, 0.02)

    bar_vt = float(target_vol_ann) / math.sqrt(float(BARS_PER_YEAR_1H))
    v_ratio = v6_s / np.maximum(vr, 1e-4)
    sq_disc = 1.0 / (1.0 + 2.0 * np.maximum(v_ratio - 1.25, 0.0) ** 2)
    fund_eff = np.sum(
        float(funding_reward_mult) * np.maximum(raw_fund_coin, 0.0) * sq_disc - np.maximum(-raw_fund_coin, 0.0),
        axis=2,
    )
    nr_r6 = price_pnl + fund_eff - cost_1x
    r_bud = np.clip(nr_r6 / bar_vt, -6.0, 6.0)
    eq_r6 = np.cumprod(np.maximum(1.0 + nr_r6, 0.05), axis=1)
    pk_r6 = np.maximum.accumulate(np.maximum(eq_r6, 1.0), axis=1)
    dd_r6 = np.maximum(0.0, 1.0 - eq_r6 / np.maximum(pk_r6, 1e-4))
    prev_dd = np.concatenate([np.zeros((S, 1)), dd_r6[:, :-1]], axis=1)
    dd_inc = np.maximum(0.0, dd_r6 - prev_dd)
    r6_step = (
        r_bud
        - 0.003 * (r_bud ** 2)
        - 0.007 * (np.maximum(-r_bud - 0.25, 0.0) ** 2)
        - 0.025 * (dd_inc / bar_vt) * (dd_r6 / 0.04)
        - float(w_cost_extra) * (cost_1x / bar_vt)
    )
    r6_sr = _sr(r6_step)
    j_score = (
        0.55 * np.clip(r6_sr, -3.5, 3.5)
        + 0.35 * np.clip(sr2, -3.5, 3.5)
        + 0.10 * np.clip(calmar2, -2.5, 3.5)
    )
    return {
        'sr1': sr1,
        'sr2': sr2,
        'mdd2': mdd2,
        'calmar2': calmar2,
        'r6_sr': r6_sr,
        'J': j_score,
        'nr2': nr2,
    }


def compute_eb_condrg_fold_weights_1h(
    w_val_batch: np.ndarray,
    val_metrics: dict,
    *,
    rebalance_bars: int = 6,
    u_floor: float = 0.08,
    max_mult: float = 2.0,
) -> tuple[np.ndarray, dict]:
    """Native 1h EB_CondRG_Soft per-fold seed gating (calibrated for 6 seeds & 8760 bars/yr, 0.00e+00 odd)."""
    S = int(w_val_batch.shape[0])
    if S <= 1:
        return np.ones(S, dtype=np.float64), {'n_eff': float(S), 'lam_eb': 0.0}

    J = np.asarray(val_metrics['J'], dtype=np.float64)
    nr2 = np.asarray(val_metrics['nr2'], dtype=np.float64)
    L = max(int(nr2.shape[1]), 1)

    s_gate = float(np.clip((S - 2.0) / 4.0, 0.0, 1.0))
    years = float(L) / float(BARS_PER_YEAR_1H)
    v_noise = 1.0 / max(years, 0.25)
    v_obs = float(np.var(J, ddof=1)) if S >= 2 else 0.0
    lam_eb = v_obs / max(v_obs + 0.5 * v_noise, 1e-8)

    t_eff = 2.2 * math.sqrt(max(float(rebalance_bars), 1.0) / 6.0)
    score_a = -np.maximum(0.25 - J, 0.0) / t_eff + 0.35 * np.tanh(np.maximum(J - 0.25, 0.0) / 1.8)

    flat = w_val_batch.reshape(S, -1).astype(np.float64)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    u_flat = flat / np.maximum(norms, 1e-12)
    anc_logits = (J - np.max(J)) / 2.5
    anc_p = np.exp(anc_logits)
    anc_p = anc_p / np.maximum(np.sum(anc_p), 1e-12)
    w_cos_anc = np.zeros(S, dtype=np.float64)
    for i in range(S):
        p_loo = anc_p.copy()
        p_loo[i] = 0.0
        ps = float(np.sum(p_loo))
        if ps > 1e-12:
            c_loo = np.sum((p_loo / ps)[:, None] * u_flat, axis=0)
            cn = float(np.linalg.norm(c_loo))
            if cn > 1e-12:
                w_cos_anc[i] = float(np.dot(u_flat[i], c_loo / cn))

    sig_neg = 1.0 / (1.0 + np.exp(np.clip(J / 0.5, -20.0, 20.0)))
    rg_pen = s_gate * sig_neg * np.maximum(0.0, -w_cos_anc) / 0.22

    logits = lam_eb * score_a - rg_pen
    logits = logits - np.max(logits)
    p_raw = np.exp(logits)
    p_raw = p_raw / np.maximum(np.sum(p_raw), 1e-12)

    p = (1.0 - float(u_floor)) * p_raw + float(u_floor) / float(S)
    cap = float(max_mult) / float(S)
    for _ in range(6):
        p = np.clip(p, 0.0, cap)
        p = p / np.maximum(np.sum(p), 1e-12)

    n_eff = float(1.0 / np.maximum(np.sum(p * p), 1e-12))
    diag = {
        'n_eff': round(n_eff, 3),
        'lam_eb': round(float(lam_eb), 4),
        'min_w_cos': round(float(np.min(w_cos_anc)), 4),
        'max_rg_pen': round(float(np.max(rg_pen)), 4),
        'j_mean': round(float(np.mean(J)), 4),
        'j_std': round(float(np.std(J, ddof=1)) if S >= 2 else 0.0, 4),
    }
    return p, diag


# ==============================================================================
# 6. CVaR-SHAC 1h Config, Builders, Equivariance Probe, Rollout & Trainer
# ==============================================================================
@dataclass
class CVaRSHACConfig1H:
    d_model: int = 64
    d_critic: int = 64
    k_coarse: int = 4
    tau_coarse: float = 0.35
    k_fine: int = 8
    tau_fine: float = 0.25
    tau_gate: float = 0.50
    carry_mode: str = 'full'
    hard_mask_price: bool = False
    hard_mask_carry: bool = False
    hard_mask_crowd: bool = False
    odd_skip_scale: float = 0.25
    router_scale: float = 0.35
    use_prem168_mkt_vol: bool = True
    brake_strength: float = 0.35
    ema_cover: float = 0.68
    rel_share_cap: float = 0.105
    beta_neut: float = 0.75
    num_envs: int = 16
    horizon: int = 24
    total_iters: int = 28
    critic_epochs: int = 3
    critic_step_stride: int = 1
    gamma: float = 0.992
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
    u16_bag_frac: float = 0.80
    swa_start_frac: float = 0.65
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


def build_1h_actor(
    cfg: CVaRSHACConfig1H,
    odd_names: Sequence[str],
    even_names: Sequence[str],
    device: torch.device | str = 'cpu',
) -> StreamNorm1HActor:
    return StreamNorm1HActor(
        odd_names,
        even_names,
        d_model=cfg.d_model,
        k_coarse=cfg.k_coarse,
        tau_coarse=cfg.tau_coarse,
        k_fine=cfg.k_fine,
        tau_fine=cfg.tau_fine,
        tau_gate=cfg.tau_gate,
        carry_mode=cfg.carry_mode,
        hard_mask_price=cfg.hard_mask_price,
        hard_mask_carry=cfg.hard_mask_carry,
        hard_mask_crowd=cfg.hard_mask_crowd,
        odd_skip_scale=cfg.odd_skip_scale,
        router_scale=cfg.router_scale,
    ).to(device)


def build_1h_critic(
    cfg: CVaRSHACConfig1H,
    odd_names: Sequence[str],
    even_names: Sequence[str],
    device: torch.device | str = 'cpu',
) -> CVaR1HCritic:
    spec = resolve_1h_stream_spec(odd_names, even_names)
    return CVaR1HCritic(spec.state_odd_dim, spec.state_even_dim, d_critic=cfg.d_critic).to(device)


def probe_1h_equivariance(
    actor: StreamNorm1HActor,
    critic: CVaR1HCritic,
    *,
    device: torch.device | str = 'cpu',
    n_coins_list: tuple[int, ...] = (16,),
    lambda_cvar: float = 0.30,
) -> dict:
    """Bit-exact 0.00e+00 FP32 sign-flip & coin-permutation equivariance audit (incl. dead coins)."""
    enforce_exact_fp32_cuda_v14()
    dev = torch.device(device)
    actor_eval, critic_eval = actor.eval(), critic.eval()
    odd_dim, even_dim = int(actor.odd_dim), int(actor.even_dim)
    max_mu_err, max_q_err, max_cvar_err, max_perm_err = 0.0, 0.0, 0.0, 0.0
    g = torch.Generator(device=dev)
    g.manual_seed(1818)
    with torch.no_grad():
        for n_c in n_coins_list:
            so = torch.randn((4, n_c, odd_dim), device=dev, generator=g)
            se = torch.rand((4, n_c, even_dim), device=dev, generator=g) + 0.1
            # Inject 2 dead coins to verify exact dead-coin masking & equivariance
            so[:, -2:, :] = 0.0
            se[:, -2:, :] = 0.0
            mu_p, _ = actor_eval(so, se)
            mu_n, _ = actor_eval(-so, se)
            max_mu_err = max(max_mu_err, float((mu_p + mu_n).abs().max().item()))

            q_p = critic_eval(so, se)
            q_n = critic_eval(-so, se)
            cv_p = critic_eval.cvar_value(so, se, lambda_cvar=lambda_cvar)
            cv_n = critic_eval.cvar_value(-so, se, lambda_cvar=lambda_cvar)
            max_q_err = max(max_q_err, float((q_p - q_n).abs().max().item()))
            max_cvar_err = max(max_cvar_err, float((cv_p - cv_n).abs().max().item()))

            perm = torch.randperm(n_c, device=dev, generator=g)
            mu_perm, _ = actor_eval(so[:, perm], se[:, perm])
            max_perm_err = max(max_perm_err, float((mu_perm - mu_p[:, perm]).abs().max().item()))
    exact = (max_mu_err == 0.0) and (max_q_err == 0.0) and (max_cvar_err == 0.0)
    return {
        'mu_sign_odd_max_err': max_mu_err,
        'q10_sign_even_max_err': max_q_err,
        'cvar_sign_even_max_err': max_cvar_err,
        'perm_max_err': max_perm_err,
        'exact_fp32_zero': bool(exact),
    }


@torch.no_grad()
def deterministic_rollout_1h_actor(
    actor: StreamNorm1HActor,
    eval_env: Fast1HCryptoEnv,
    *,
    t_start: int,
    t_end: int,
    cfg: CVaRSHACConfig1H,
    record_gates: bool = False,
) -> tuple[np.ndarray, dict]:
    """Zero-sync native 1h deterministic rollout with 1h Fast SqueezeBrake & Post-Brake Strict Zero-Centering."""
    actor.eval()
    dev = eval_env.device
    N = eval_env.N
    L = max(int(t_end) - int(t_start), 0)
    if L == 0:
        return np.zeros((0, N), dtype=np.float32), {}

    w_out = torch.zeros((L, N), dtype=torch.float32, device=dev)
    w_prev = torch.zeros((1, N), dtype=torch.float32, device=dev)
    dw_last_reb = torch.zeros((1, N), dtype=torch.float32, device=dev)
    equity = torch.ones((1,), dtype=torch.float32, device=dev)
    peak = torch.ones((1,), dtype=torch.float32, device=dev)
    reb = max(int(eval_env.env_cfg.rebalance_bars), 1)
    a_cov = max(float(cfg.ema_cover), float(eval_env.env_cfg.ema_alpha))
    fee_r = float(eval_env.reward_cfg.fee_rate)
    imp_c = float(eval_env.reward_cfg.impact_coef_1h)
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
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR_1H))
            s_odd, s_even = eval_env.build_obs_fast(t_i, w_prev, dw_last_reb, eq_dd, port_vol, k)
            mu, _ = actor(s_odd, s_even)
            if record_gates and actor.last_gates is not None:
                gates_acc.append(actor.last_gates[0])
            w_exec = project_weights_1h_torch(
                mu,
                w_prev,
                alive_t,
                eval_env.v_eff[t_i],
                cov_t,
                eval_env.p_corr[t_i],
                eval_env.mkt_beta[t_i],
                eq_dd,
                eval_env.mom6[t_i],
                eval_env.mom24[t_i],
                eval_env.oi_d24[t_i],
                eval_env.v_ratio[t_i],
                eval_env.env_cfg,
                brake_strength=cfg.brake_strength,
                ema_cover=cfg.ema_cover,
                rel_share_cap=cfg.rel_share_cap,
                beta_neut=cfg.beta_neut,
                m_mkt_t=eval_env.m_mkt[t_i],
                apply_deadband=True,
            )
            dw_last_reb = w_exec - w_prev
        else:
            if float(cfg.brake_strength) > 0.0:
                trig = _compute_1h_squeeze_trigger_torch(
                    w_prev,
                    eval_env.mom6[t_i],
                    eval_env.mom24[t_i],
                    eval_env.oi_d24[t_i],
                    eval_env.v_ratio[t_i],
                )
                w_cov = w_prev * (1.0 - float(cfg.brake_strength) * trig)
                w_cand = torch.where(trig > 0.18, a_cov * w_cov + (1.0 - a_cov) * w_prev, w_prev) * alive_t
                w_exec = _project_c0_v15_zc_torch(
                    w_cand,
                    alive_t,
                    max_coin=float(eval_env.env_cfg.max_coin),
                    max_net=float(eval_env.env_cfg.max_net) if eval_env.env_cfg.zero_center else 0.50,
                    max_gross=float(eval_env.env_cfg.max_gross),
                    rel_share_cap=0.0,
                    zero_center=bool(eval_env.env_cfg.zero_center),
                )
            else:
                w_exec = _project_c0_v15_zc_torch(
                    w_prev * alive_t,
                    alive_t,
                    max_coin=float(eval_env.env_cfg.max_coin),
                    max_net=float(eval_env.env_cfg.max_net) if eval_env.env_cfg.zero_center else 0.50,
                    max_gross=float(eval_env.env_cfg.max_gross),
                    rel_share_cap=0.0,
                    zero_center=bool(eval_env.env_cfg.zero_center),
                )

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


def train_cvar_shac_1h_fold_seed(
    bundle: HourlyMarketBundle,
    split: CryptoFoldSplit,
    env_cfg: EnvConfig1H,
    reward_cfg: RewardConfig1H,
    cfg: CVaRSHACConfig1H,
    *,
    seed: int,
    device: torch.device | str = 'cuda',
    env_cached: Fast1HCryptoEnv | None = None,
) -> tuple[StreamNorm1HActor, CVaR1HCritic, dict]:
    """Native 1h Mode-B CVaR_20%-SHAC trainer with late-tail SWA [0.65..1.0] & exact 168-bar purged val rollout."""
    enforce_exact_fp32_cuda_v14()
    random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)

    env = env_cached if env_cached is not None else Fast1HCryptoEnv(
        bundle,
        env_cfg=env_cfg,
        reward_cfg=reward_cfg,
        device=dev,
        use_prem168_mkt_vol=cfg.use_prem168_mkt_vol,
    )

    actor = build_1h_actor(cfg, bundle.odd_names, bundle.even_names, device=dev)
    critic = build_1h_critic(cfg, bundle.odd_names, bundle.even_names, device=dev)
    target_critic = copy.deepcopy(critic)
    for p in target_critic.parameters():
        p.requires_grad_(False)

    odd_params, even_params, sub_params = actor.param_groups_1h()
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

    n_it = max(int(cfg.total_iters), 1)

    def _lr_lam(it: int) -> float:
        frac = float(it) / max(float(n_it - 1), 1.0)
        return float(cfg.lr_min_ratio) + (1.0 - float(cfg.lr_min_ratio)) * 0.5 * (1.0 + math.cos(math.pi * frac))

    sched_a = torch.optim.lr_scheduler.LambdaLR(opt_a, _lr_lam)
    sched_c = torch.optim.lr_scheduler.LambdaLR(opt_c, _lr_lam)

    B, H = int(cfg.num_envs), int(cfg.horizon)
    min_t_start = max(int(split.train_start) + 1, 1)
    max_start = max(min_t_start + 1, min(int(split.train_end), env.T - 1) - H - 2)
    reb = max(int(env_cfg.rebalance_bars), 1)
    gen_gpu = torch.Generator(device=dev)
    gen_gpu.manual_seed(int(seed) + 17)

    # Anti-overfit coin bagging on u16 (preserving BTC anchor)
    coin_keep: torch.Tensor | None = None
    if 0.5 < float(cfg.u16_bag_frac) < 1.0 and env.N >= 8:
        rng_np = np.random.default_rng(int(seed) + 313)
        k_keep = max(min(10, env.N - 1), int(round(env.N * float(cfg.u16_bag_frac))))
        k_keep = min(k_keep, env.N)
        chosen = rng_np.choice(env.N, size=k_keep, replace=False).tolist()
        if int(bundle.btc_idx) not in chosen and 0 <= int(bundle.btc_idx) < env.N:
            chosen[0] = int(bundle.btc_idx)
        cmask = torch.zeros(env.N, dtype=torch.float32, device=dev)
        cmask[chosen] = 1.0
        coin_keep = cmask.unsqueeze(0)

    # Dynamic stream-aware channel dropout vector (ZERO hardcoded indices!)
    ch_drop_p = torch.zeros(actor.odd_dim, dtype=torch.float32, device=dev)
    if not cfg.hard_mask_price:
        ch_drop_p[actor.idx_price] = float(cfg.drop_price_p)
    if not cfg.hard_mask_carry:
        ch_drop_p[actor.idx_carry] = float(cfg.drop_carry_p)
    if not cfg.hard_mask_crowd:
        ch_drop_p[actor.idx_crowd] = float(cfg.drop_crowd_p)
    use_stream_drop = bool((ch_drop_p > 0.0).any().item())

    swa_start = min(n_it - 1, int(math.floor(n_it * float(cfg.swa_start_frac))))
    swa_acc: dict[str, torch.Tensor] | None = None
    swa_cnt = 0

    k_dro = max(1, int(math.ceil(B * float(cfg.dro_alpha))))
    log_c_lo, log_c_hi = math.log(max(cfg.cost_jitter_lo, 0.1)), math.log(max(cfg.cost_jitter_hi, 0.1))
    log_v_lo, log_v_hi = math.log(max(cfg.vol_jitter_lo, 0.1)), math.log(max(cfg.vol_jitter_hi, 0.1))

    last_actor_loss_t = torch.tensor(0.0, device=dev)
    last_critic_loss_t = torch.tensor(0.0, device=dev)
    c_stride = max(int(cfg.critic_step_stride), 1)
    a_cov = max(float(cfg.ema_cover), float(env_cfg.ema_alpha))

    for it in range(n_it):
        t_starts = torch.randint(min_t_start, max_start, (B,), dtype=torch.long, device=dev, generator=gen_gpu)
        cost_mult_b = torch.exp(log_c_lo + (log_c_hi - log_c_lo) * torch.rand(B, device=dev, generator=gen_gpu))
        vol_mult_b = torch.exp(log_v_lo + (log_v_hi - log_v_lo) * torch.rand((B, 1), device=dev, generator=gen_gpu))
        vol_mult_coin = torch.exp(-0.10 + 0.20 * torch.rand((B, env.N), device=dev, generator=gen_gpu))

        w_prev = torch.zeros((B, env.N), dtype=torch.float32, device=dev)
        dw_last_reb = torch.zeros_like(w_prev)
        dd_init = torch.clamp(
            -float(cfg.dd_prior_mean) * torch.log(torch.rand(B, device=dev, generator=gen_gpu).clamp(min=1e-4)),
            0.0,
            0.08,
        ) * (torch.rand(B, device=dev, generator=gen_gpu) < float(cfg.dd_prior_prob)).to(torch.float32)
        rw_state = RewardState1H(
            equity=1.0 - dd_init,
            peak=torch.ones(B, dtype=torch.float32, device=dev),
            ema_dd=dd_init,
            c_pnl_hist=torch.zeros((B, int(reward_cfg.sq_window_bars), env.N), dtype=torch.float32, device=dev),
            c_scale2_hist=torch.zeros((B, int(reward_cfg.sq_window_bars), env.N), dtype=torch.float32, device=dev),
            hist_ptr=0,
            sq_window=int(reward_cfg.sq_window_bars),
        )

        frac = float(it) / max(float(n_it - 1), 1.0)
        noise_sd = float(cfg.action_noise_start) + (float(cfg.action_noise_end) - float(cfg.action_noise_start)) * frac
        drop_mask = (
            (torch.rand(B, device=dev, generator=gen_gpu) < float(cfg.carry_dropout_p)).to(torch.float32)
            if (float(cfg.carry_dropout_p) > 0.0 and not cfg.hard_mask_carry)
            else None
        )
        odd_ch_mask = (
            (torch.rand((B, 1, actor.odd_dim), device=dev, generator=gen_gpu) >= ch_drop_p.view(1, 1, -1)).to(torch.float32)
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

        for h_step in range(H):
            t_obs = torch.clamp(t_starts + h_step, max=env.T - 1)
            t_ret = torch.clamp(t_obs + 1, max=env.T - 1)
            eq_dd = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
            cov_t = env.cov_shrunk[t_obs]
            cov_t_jit = cov_t * (vol_mult_b.unsqueeze(-1) ** 2)
            p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
            port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR_1H))
            s_odd, s_even = env.build_obs_fast(t_obs, w_prev, dw_last_reb, eq_dd, port_vol, h_step)
            alive_t = env.alive[t_obs].to(torch.float32)
            if coin_keep is not None:
                alive_t = alive_t * coin_keep
                cm3 = coin_keep.unsqueeze(-1)
                s_odd = s_odd * cm3
                s_even = s_even * cm3

            if (h_step % reb) == 0:
                s_odd_in = (s_odd * odd_ch_mask) if odd_ch_mask is not None else s_odd
                mu, _ = actor(s_odd_in, s_even, drop_carry_mask=drop_mask)
                if float(cfg.gate_reg_coef) > 0.0 and actor.last_simplex_w is not None and actor.last_avail_mask is not None:
                    gate_reg_acc = gate_reg_acc + simplex_gate_entropy_loss_1h(actor.last_simplex_w, actor.last_avail_mask)
                    n_reb_steps += 1
                if noise_sd > 0.0:
                    eps = torch.randn(mu.shape, dtype=mu.dtype, device=dev, generator=gen_gpu)
                    act_raw = mu + eps * noise_sd
                else:
                    act_raw = mu
                w_exec = project_weights_1h_torch(
                    act_raw,
                    w_prev,
                    alive_t,
                    env.v_eff[t_obs] * vol_mult_coin,
                    cov_t_jit,
                    env.p_corr[t_obs],
                    env.mkt_beta[t_obs],
                    eq_dd,
                    env.mom6[t_obs],
                    env.mom24[t_obs],
                    env.oi_d24[t_obs],
                    env.v_ratio[t_obs],
                    env_cfg,
                    brake_strength=cfg.brake_strength,
                    ema_cover=cfg.ema_cover,
                    rel_share_cap=cfg.rel_share_cap,
                    beta_neut=cfg.beta_neut,
                    m_mkt_t=env.m_mkt[t_obs],
                    ema_alpha_override=1.0 if h_step == 0 else None,
                    apply_deadband=(h_step > 0),
                )
                dw_last_reb = (w_exec - w_prev).detach() if h_step == 0 else (w_exec - w_prev)
            else:
                if float(cfg.brake_strength) > 0.0:
                    trig = _compute_1h_squeeze_trigger_torch(
                        w_prev,
                        env.mom6[t_obs],
                        env.mom24[t_obs],
                        env.oi_d24[t_obs],
                        env.v_ratio[t_obs],
                    )
                    w_cov = w_prev * (1.0 - float(cfg.brake_strength) * trig)
                    w_cand = torch.where(trig > 0.18, a_cov * w_cov + (1.0 - a_cov) * w_prev, w_prev) * alive_t
                    w_exec = _project_c0_v15_zc_torch(
                        w_cand,
                        alive_t,
                        max_coin=float(env_cfg.max_coin),
                        max_net=float(env_cfg.max_net) if env_cfg.zero_center else 0.50,
                        max_gross=float(env_cfg.max_gross),
                        rel_share_cap=0.0,
                        zero_center=bool(env_cfg.zero_center),
                    )
                else:
                    w_exec = _project_c0_v15_zc_torch(
                        w_prev * alive_t,
                        alive_t,
                        max_coin=float(env_cfg.max_coin),
                        max_net=float(env_cfg.max_net) if env_cfg.zero_center else 0.50,
                        max_gross=float(env_cfg.max_gross),
                        rel_share_cap=0.0,
                        zero_center=bool(env_cfg.zero_center),
                    )

            w_prev_rew = w_exec.detach() if h_step == 0 else w_prev
            rew, rw_state = reward_step_1h_torch(
                rw_state,
                w_exec,
                w_prev_rew,
                env.ret1[t_ret],
                env.funding[t_ret],
                env.vol_ref[t_obs],
                env.v6[t_obs],
                env.mkt_beta[t_obs],
                cov_t,
                alive_t,
                reward_cfg,
                cost_mult_b=cost_mult_b,
                m_mkt_t=env.m_mkt[t_obs],
            )
            traj_rew = traj_rew + discount * rew
            discount *= float(cfg.gamma)
            buf_odd.append(s_odd.detach())
            buf_even.append(s_even.detach())
            buf_rew.append(rew.detach())
            w_prev = w_exec

        t_term = torch.clamp(t_starts + H, max=env.T - 1)
        eq_dd_t = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
        cov_term = env.cov_shrunk[t_term]
        p_var_t = torch.einsum('bi,bij,bj->b', w_prev, cov_term, w_prev)
        port_vol_t = torch.sqrt(p_var_t.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR_1H))
        s_odd_t, s_even_t = env.build_obs_fast(t_term, w_prev, dw_last_reb, eq_dd_t, port_vol_t, H)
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

        if it >= swa_start:
            with torch.no_grad():
                sd_now = actor.state_dict()
                if swa_acc is None:
                    swa_acc = {k: v.detach().float().clone() for k, v in sd_now.items()}
                else:
                    for k, v in sd_now.items():
                        swa_acc[k].add_(v.detach().float())
                swa_cnt += 1

    if swa_acc is not None and swa_cnt > 0:
        inv_n = 1.0 / float(swa_cnt)
        base_dtypes = {k: v.dtype for k, v in actor.state_dict().items()}
        actor.load_state_dict({k: (v * inv_n).to(dtype=base_dtypes[k]) for k, v in swa_acc.items()})

    # Exact causal validation rollout over [val_start, val_end - 1) preserving 168-bar (7-day) purge before test_start!
    val_t0, val_t1 = int(split.val_start), int(split.val_end) - 1
    w_val_oos, val_summary = None, None
    if (val_t1 - val_t0) >= 24:
        w_val_oos, _ = deterministic_rollout_1h_actor(actor, env, t_start=val_t0, t_end=val_t1, cfg=cfg, record_gates=False)
        vm_f = eval_val_r6_metrics_batch_1h(
            w_val_oos[None, :, :],
            bundle,
            split.val_start,
            split.val_end,
            fee_rate=reward_cfg.fee_rate,
            impact_coef_1h=reward_cfg.impact_coef_1h,
            funding_reward_mult=reward_cfg.funding_reward_mult,
            w_cost_extra=reward_cfg.w_cost_extra,
            target_vol_ann=reward_cfg.target_vol_ann,
        )
        val_summary = {k: round(float(vm_f[k][0]), 4) for k in ('sr1', 'sr2', 'r6_sr', 'calmar2', 'J')}

    w_test_oos, roll_info = deterministic_rollout_1h_actor(
        actor, env, t_start=split.test_start, t_end=split.test_end, cfg=cfg, record_gates=True
    )
    flog = {
        'refit': split.refit,
        'seed': int(seed),
        'actor_loss_end': round(float(last_actor_loss_t.item()), 5),
        'critic_loss_end': round(float(last_critic_loss_t.item()), 5),
        'gate_mean': roll_info.get('gate_mean'),
        'gate_std': roll_info.get('gate_std'),
        'swa_count': int(swa_cnt),
        'val_metrics': val_summary,
        'w_val_oos': w_val_oos,
        'w_test_oos': w_test_oos,
    }
    return actor, critic, flog


# ==============================================================================
# 7. Strictly Causal 1h Multi-Family & Multi-Timeframe (4h Mode A + 1h Mode B) Blender
# ==============================================================================
def _project_c0_1h_np(
    w: np.ndarray,
    alive: np.ndarray,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    zero_center: bool = True,
) -> np.ndarray:
    """Strictly sign-odd C0 projection with strict zero-centering on a single 1h bar."""
    al = np.asarray(alive, dtype=bool)
    af = al.astype(np.float64)
    n_al = float(np.sum(af))
    if n_al < 1.0:
        return np.zeros_like(w, dtype=np.float64)
    x = np.asarray(w, dtype=np.float64) * af
    eff_net = float(max_net) if zero_center else 0.50
    for _ in range(6):
        if zero_center:
            x = (x - np.sum(x) / n_al) * af
        x = np.clip(x, -max_coin, max_coin) * af
        net = float(np.sum(x))
        if abs(net) > eff_net:
            excess = net - float(np.clip(net, -eff_net, eff_net))
            x = (x - excess / n_al) * af
    x = np.clip(x, -max_coin, max_coin) * af
    pos = np.maximum(x, 0.0)
    neg = np.maximum(-x, 0.0)
    sp, sn = float(np.sum(pos)), float(np.sum(neg))
    net = sp - sn
    if net > eff_net and sp > 1e-8:
        pos = pos * min(1.0, max(0.0, (sn + eff_net) / sp))
    elif net < -eff_net and sn > 1e-8:
        neg = neg * min(1.0, max(0.0, (sp + eff_net) / sn))
    x = (pos - neg) * af
    gross = float(np.sum(np.abs(x)))
    if gross > max_gross and gross > 1e-8:
        x = x * (max_gross / gross)
    return x


def apply_causal_1h_invcorr_dd_blend(
    bundle: HourlyMarketBundle,
    family_weights: dict[str, np.ndarray],
    *,
    vol_window: int = 336,
    corr_window: int = 672,
    dd_k: float = 30.0,
    fee_rate: float = DEFAULT_FEE_RATE_1H,
    impact_coef_1h: float = DEFAULT_IMPACT_COEF_1H,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    zero_center: bool = True,
    rebalance_bars: int = 1,
) -> np.ndarray:
    """Strictly causal (<= t) 1h Inverse-Correlation x Drawdown-Damped Risk Parity blend (0.0 poison invariance)."""
    names = sorted(family_weights.keys())
    mats = [np.asarray(family_weights[k], dtype=np.float64) for k in names]
    M = len(mats)
    if M == 0:
        raise ValueError('family_weights must be non-empty')
    T, N = mats[0].shape
    if M == 1:
        out = np.zeros((T, N), dtype=np.float32)
        for t in range(T):
            out[t] = _project_c0_1h_np(mats[0][t], bundle.alive[t], max_coin=max_coin, max_net=max_net, max_gross=max_gross, zero_center=zero_center).astype(np.float32)
        return out

    r_arr = np.nan_to_num(np.asarray(bundle.ret1, dtype=np.float64), nan=0.0)
    f_arr = np.nan_to_num(np.asarray(bundle.funding, dtype=np.float64), nan=0.0)
    vr_arr = np.nan_to_num(np.asarray(bundle.vol_ref, dtype=np.float64), nan=0.0025)

    # Realized 1h net returns at bar t depend strictly on w[t-1], ret1[t], funding[t] (<= t!)
    fam_rets = np.zeros((M, T), dtype=np.float64)
    for m_i, wm in enumerate(mats):
        if T > 1:
            wp_prev = np.vstack([np.zeros((1, N), dtype=np.float64), wm[:-2]])
            dw = np.abs(wm[:-1] - wp_prev)
            c1 = float(fee_rate) * np.sum(dw, axis=1) + float(impact_coef_1h) * np.sum(vr_arr[:-1] * (dw ** 1.5), axis=1)
            fam_rets[m_i, 1:] = np.sum(wm[:-1] * r_arr[1:] - wm[:-1] * f_arr[1:], axis=1) - c1

    act_m = (np.abs(fam_rets) > 1e-12).astype(np.float64)
    cs_a = np.zeros((M, T + 1), dtype=np.float64)
    cs_r = np.zeros((M, T + 1), dtype=np.float64)
    cs_r2 = np.zeros((M, T + 1), dtype=np.float64)
    cs_a[:, 1:] = np.cumsum(act_m, axis=1)
    cs_r[:, 1:] = np.cumsum(fam_rets, axis=1)
    cs_r2[:, 1:] = np.cumsum(fam_rets * fam_rets, axis=1)

    idx = np.arange(T)
    v_st = np.maximum(0, idx - int(vol_window) + 1)
    v_act = cs_a[:, idx + 1] - cs_a[:, v_st]
    v_cnt = np.maximum(v_act, 1.0)
    v_mean = (cs_r[:, idx + 1] - cs_r[:, v_st]) / v_cnt
    v_var = np.maximum((cs_r2[:, idx + 1] - cs_r2[:, v_st]) / v_cnt - v_mean * v_mean, 1e-10)
    inv_vol = np.where(v_act >= 24.0, 1.0 / np.sqrt(v_var), 1.0)
    any_mat = np.max(v_act, axis=0, keepdims=True) >= 48.0
    inv_vol = np.where(any_mat & (v_act < 1.0), 0.0, inv_vol)

    eq = np.cumprod(1.0 + np.clip(fam_rets, -0.5, 1.0), axis=1)
    peak = np.maximum.accumulate(np.maximum(eq, 1.0), axis=1)
    dd = np.maximum(0.0, 1.0 - eq / np.maximum(peak, 1e-8))
    dd_mult = np.exp(-float(dd_k) * dd)

    inv_corr = np.ones((M, T), dtype=np.float64)
    cs_xy = np.zeros((M, M, T + 1), dtype=np.float64)
    cs_ab = np.zeros((M, M, T + 1), dtype=np.float64)
    for i in range(M):
        for j in range(i, M):
            prod = np.cumsum(fam_rets[i] * fam_rets[j])
            both = np.cumsum(act_m[i] * act_m[j])
            cs_xy[i, j, 1:] = prod
            cs_xy[j, i, 1:] = prod
            cs_ab[i, j, 1:] = both
            cs_ab[j, i, 1:] = both

    c_st = np.maximum(0, idx - int(corr_window) + 1)
    c_act = cs_a[:, idx + 1] - cs_a[:, c_st]
    c_cnt = np.maximum(c_act, 1.0)
    c_mean = (cs_r[:, idx + 1] - cs_r[:, c_st]) / c_cnt
    c_var = np.maximum((cs_r2[:, idx + 1] - cs_r2[:, c_st]) / c_cnt - c_mean * c_mean, 1e-12)
    c_sd = np.sqrt(c_var)

    pos_corr_sum = np.zeros((M, T), dtype=np.float64)
    for i in range(M):
        for j in range(M):
            if i == j:
                continue
            ab_cnt = cs_ab[i, j, idx + 1] - cs_ab[i, j, c_st]
            cov_ij = (cs_xy[i, j, idx + 1] - cs_xy[i, j, c_st]) / np.maximum(ab_cnt, 1.0) - c_mean[i] * c_mean[j]
            corr_ij = np.clip(cov_ij / np.maximum(c_sd[i] * c_sd[j], 1e-10), -0.95, 0.95)
            corr_ij = np.where(ab_cnt >= 48.0, corr_ij, 0.0)
            pos_corr_sum[i] += np.maximum(corr_ij, 0.0)
    inv_corr = 1.0 / (1.0 + pos_corr_sum / float(max(M - 1, 1)))

    raw_a = inv_vol * dd_mult * inv_corr
    denom = np.sum(raw_a, axis=0, keepdims=True)
    alpha = np.where(denom > 1e-12, raw_a / np.maximum(denom, 1e-12), 1.0 / float(M))
    reb = max(int(rebalance_bars), 1)
    if reb > 1:
        # Strictly causal piecewise-constant allocation cadence (eliminates every-hour micro-churn)
        anchor_idx = (np.arange(T) // reb) * reb
        alpha = alpha[:, anchor_idx]

    w_stack = np.stack(mats, axis=0)  # [M, T, N]
    w_raw = np.einsum('mt,mtn->tn', alpha, w_stack)
    out = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        if np.any(bundle.alive[t]) and np.max(np.abs(w_raw[t])) > 0.0:
            out[t] = _project_c0_1h_np(
                w_raw[t],
                bundle.alive[t],
                max_coin=max_coin,
                max_net=max_net,
                max_gross=max_gross,
                zero_center=zero_center,
            ).astype(np.float32)
    return out
