"""Strictly Causal Dynamic-Timing vs Static-Coin-Drift Decomposer, Audit Metric,
and Sign-Odd / C0-Preserving Causal Coin-Drift Shrinkage Layer.

Agent 15 (`Opt-15`: Static-Coin-Bias Neutralization & Dynamic-Timing Lab).
Strictly isolated inside `roles/rsi_20261115/rl_crypto_next/opt_lab/agent15_static_bias_decomposer/`.

Mathematical guarantees verified by unit tests:
  1. Exact `0.00e+00` prefix causality: corrupting `W[t0:]` (or `alive[t0:]`) changes
     `w_static[:t0 + lag]` and `w_out[:t0]` by exact `0.00e+00`.
  2. Exact `0.00e+00` sign-odd symmetry in FP32 and FP64: `f(-W) == -f(W)` for all
     estimators, shrinkage modes, and C0 projections; training penalties are exact
     `0.00e+00` sign-even `L(-W) == L(W)`.
  3. Exact `0.00e+00` zero-output on constant-weight synthetic portfolios (`W[t] = c * alive[t]`)
     at `shrink_strength = 1.0` (`cold_start_mode = 'shrink_to_zero'`), across all
     estimators (`ewma`, `sma`, `expanding`, `multi_ewma`) and all shrinkage modes
     (`additive`, `coin_aligned_cap`, `orthogonal_aligned`, `adaptive`).
  4. Exact hard C0 preservation (`max_coin <= 0.18`, `max_gross <= 2.0`,
     `|net| <= max_net`, `dead_coin == 0.0`, `pre_oos == 0.0`).
  5. Exact additive return, Sharpe-contribution, and Euler variance decompositions
     for both 2-way (`static + dyn`) and 3-way orthogonal (`static + scale + ortho`)
     attribution, plus Risk-Layer Static-Drift Sharpe Inflation diagnostics.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn

BARS_PER_YEAR_4H = 365 * 6  # 2190 4h bars/year


# ---------------------------------------------------------------------------
# Configuration & Result Dataclasses
# ---------------------------------------------------------------------------

EstimatorName = Literal['ewma', 'sma', 'expanding', 'multi_ewma']
ShrinkMode = Literal['additive', 'coin_aligned_cap', 'orthogonal_aligned', 'adaptive']
ColdStartMode = Literal['shrink_to_zero', 'pass_through']
NetProjectionMode = Literal['heavy_side', 'uniform']


@dataclass(frozen=True)
class StaticBiasConfig:
    """Configuration for strictly causal static-coin-bias estimation and shrinkage."""

    estimator: EstimatorName = 'ewma'
    halflife: float = 126.0  # 126 x 4h = 21 days
    halflives: tuple[float, ...] = (84.0, 252.0)
    multi_weights: tuple[float, ...] = (0.5, 0.5)
    window: int = 252  # 252 x 4h = 42 days (for 'sma')
    lag: int = 1  # Strictly >= 1: estimate at bar t reads ONLY bars <= t - lag
    min_obs: int = 1  # Minimum strictly past active+alive observations before ready
    shrink_strength: float = 1.0  # lambda in [0, 1]
    mode: ShrinkMode = 'additive'
    cold_start_mode: ColdStartMode = 'shrink_to_zero'
    rho_free: float = 0.25  # Persistence deadzone for 'adaptive' mode in [0, 1)
    rho_power: float = 2.0  # Smooth exponent >= 1.0 for 'adaptive' mode
    apply_c0: bool = True
    max_coin: float = 0.18
    max_net: float = 0.05
    max_gross: float = 2.0
    exact_zero_center: bool = False
    net_projection: NetProjectionMode = 'heavy_side'
    rel_share_cap: float | None = None
    respect_inactive_bars: bool = True

    def validate(self) -> None:
        if self.estimator not in ('ewma', 'sma', 'expanding', 'multi_ewma'):
            raise ValueError(f'Unknown estimator: {self.estimator!r}')
        if self.mode not in ('additive', 'coin_aligned_cap', 'orthogonal_aligned', 'adaptive'):
            raise ValueError(f'Unknown shrinkage mode: {self.mode!r}')
        if self.cold_start_mode not in ('shrink_to_zero', 'pass_through'):
            raise ValueError(f'Unknown cold_start_mode: {self.cold_start_mode!r}')
        if self.net_projection not in ('heavy_side', 'uniform'):
            raise ValueError(f'Unknown net_projection: {self.net_projection!r}')
        if int(self.lag) < 1:
            raise ValueError(f'Strict causal lag must be >= 1, got {self.lag}')
        if int(self.min_obs) < 1:
            raise ValueError(f'min_obs must be >= 1, got {self.min_obs}')
        if not (0.0 <= float(self.shrink_strength) <= 1.0):
            raise ValueError(f'shrink_strength must be in [0, 1], got {self.shrink_strength}')
        if float(self.halflife) <= 0.0:
            raise ValueError(f'halflife must be > 0, got {self.halflife}')
        if int(self.window) < 1:
            raise ValueError(f'window must be >= 1, got {self.window}')
        if not (0.0 <= float(self.rho_free) < 1.0):
            raise ValueError(f'rho_free must be in [0, 1), got {self.rho_free}')
        if float(self.rho_power) < 1.0:
            raise ValueError(f'rho_power must be >= 1.0, got {self.rho_power}')
        if self.estimator == 'multi_ewma':
            if len(self.halflives) == 0 or len(self.halflives) != len(self.multi_weights):
                raise ValueError('multi_ewma requires non-empty halflives and matching multi_weights')
            if any(float(h) <= 0.0 for h in self.halflives):
                raise ValueError('All halflives must be > 0')
            if any(float(w) < 0.0 for w in self.multi_weights) or sum(float(w) for w in self.multi_weights) <= 0.0:
                raise ValueError('multi_weights must be non-negative with positive sum')
        if float(self.max_coin) <= 0.0 or float(self.max_gross) <= 0.0 or float(self.max_net) < 0.0:
            raise ValueError('Invalid C0 risk caps')

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CausalStaticBiasResult:
    """Output of strictly causal static bias estimation (NumPy arrays `[T, N]`)."""

    w_static: np.ndarray        # [T, N] strictly lagged causal rolling static weight bias
    w_var: np.ndarray           # [T, N] strictly lagged causal non-negative variance (>= 0, sign-even)
    w_rms: np.ndarray           # [T, N] strictly lagged causal RMS magnitude (sign-even)
    persistence_rho: np.ndarray # [T, N] in [0, 1], exact 1.0 on constant non-zero weight (sign-even)
    n_obs: np.ndarray           # [T, N] int32 strictly lagged active+alive observation count
    ready_mask: np.ndarray      # [T, N] bool (n_obs >= min_obs)
    active_bar: np.ndarray      # [T] bool


@dataclass
class OnlineStaticBiasState:
    """Strictly causal O(N) online state for step-by-step PyTorch rollouts."""

    mu: torch.Tensor            # [M, B, N] or [1, B, N]
    var: torch.Tensor           # [M, B, N] or [1, B, N]
    z: torch.Tensor             # [M, B, N] or [1, B, N]
    cnt: torch.Tensor           # [B, N] int64/float
    # FIFO ring buffer of length `lag`: each entry is (mu_mix [B, N], var_mix [B, N], cnt [B, N])
    lag_queue: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


# ---------------------------------------------------------------------------
# Internal Helpers (Alpha, Mask Normalization, Persistence Ratio)
# ---------------------------------------------------------------------------

def _ewma_alpha(halflife: float) -> float:
    return 1.0 - math.exp(-math.log(2.0) / max(float(halflife), 1e-12))


def _normalize_multi_weights(weights: tuple[float, ...]) -> tuple[float, ...]:
    s = float(sum(float(w) for w in weights))
    return tuple(float(w) / s for w in weights)


def _compute_persistence_np(
    mu: np.ndarray,
    var: np.ndarray,
    ready: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly sign-even RMS and persistence ratio rho in [0, 1].

    Exact fixed point: when `var == 0` and `|mu| > 0`, `rho == 1.0` bit-exact!
    """
    abs_mu = np.abs(mu)
    var_pos = np.maximum(var, 0.0)
    m2 = mu * mu + var_pos
    rms = np.where(ready & (m2 > 0.0), np.sqrt(np.where(m2 > 0.0, m2, 1.0)), 0.0)
    rho_raw = np.where(
        ready & (abs_mu > 0.0),
        np.where(var_pos <= 0.0, 1.0, abs_mu / np.where(rms > 0.0, rms, 1.0)),
        0.0,
    )
    rho = np.clip(rho_raw, 0.0, 1.0)
    return rms, rho


def _compute_persistence_torch(
    mu: torch.Tensor,
    var: torch.Tensor,
    ready: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable, NaN-free, bit-exact sign-even RMS and persistence ratio."""
    abs_mu = torch.abs(mu)
    var_pos = torch.relu(var)
    m2 = mu * mu + var_pos
    safe_m2 = torch.where(m2 > 0.0, m2, torch.ones_like(m2))
    rms_all = torch.sqrt(safe_m2)
    rms = torch.where(ready & (m2 > 0.0), rms_all, torch.zeros_like(mu))
    safe_rms = torch.where(rms_all > 0.0, rms_all, torch.ones_like(mu))
    ratio = abs_mu / safe_rms
    exact_one = torch.ones_like(mu)
    zero = torch.zeros_like(mu)
    rho_raw = torch.where(
        ready & (abs_mu > 0.0),
        torch.where(var_pos <= 0.0, exact_one, ratio),
        zero,
    )
    rho = torch.clamp(rho_raw, 0.0, 1.0)
    return rms, rho


def _prepare_masks_np(
    W: np.ndarray,
    alive: np.ndarray | None,
    active_mask: np.ndarray | None,
    respect_inactive_bars: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate shapes and build `(alive_bool [T, N], active_bar [T], upd_mask [T, N])`."""
    if W.ndim != 2:
        raise ValueError(f'Expected 2D weight matrix [T, N], got shape {W.shape}')
    T, N = W.shape
    if alive is None:
        al = np.ones((T, N), dtype=bool)
    else:
        al = np.asarray(alive, dtype=bool)
        if al.shape != (T, N):
            raise ValueError(f'alive shape {al.shape} does not match W shape {(T, N)}')

    w_alive = np.where(al, W, 0.0)
    nonzero_bar = np.sum(np.abs(w_alive), axis=1) > 0.0

    if active_mask is None:
        act = nonzero_bar if respect_inactive_bars else np.ones(T, dtype=bool)
    else:
        am = np.asarray(active_mask, dtype=bool)
        if am.shape == (T,):
            act = am & nonzero_bar if respect_inactive_bars else am
        elif am.shape == (T, N):
            act = np.any(am, axis=1)
            al = al & am
            if respect_inactive_bars:
                act = act & (np.sum(np.abs(np.where(al, W, 0.0)), axis=1) > 0.0)
        else:
            raise ValueError(f'active_mask must have shape {(T,)} or {(T, N)}, got {am.shape}')
    upd = al & act[:, None]
    return al, act, upd


# ---------------------------------------------------------------------------
# Strictly Causal Static Bias Estimators — NumPy (Bit-Exact Fixed Point & Sign-Odd)
# ---------------------------------------------------------------------------

def _run_ewma_stream_np(
    W: np.ndarray,
    upd: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run incremental Welford/Finch bias-corrected EWMA stream over `[T, N]`.

    Returns contemporaneous post-update `(mu_post, var_post, cnt_post)` at each bar `s`.
    Caller MUST apply strict causal shift `lag >= 1`!
    """
    T, N = W.shape
    dtype = W.dtype
    mu = np.zeros(N, dtype=dtype)
    var = np.zeros(N, dtype=dtype)
    z = np.zeros(N, dtype=dtype)
    cnt = np.zeros(N, dtype=np.int32)

    mu_hist = np.zeros((T, N), dtype=dtype)
    var_hist = np.zeros((T, N), dtype=dtype)
    cnt_hist = np.zeros((T, N), dtype=np.int32)

    a_val = dtype.type(alpha)
    one_m_a = dtype.type(1.0 - alpha)
    one = dtype.type(1.0)

    for s in range(T):
        u = upd[s]
        if np.any(u):
            z_new = one_m_a * z[u] + a_val
            # On first valid obs (z == 0): z_new == a_val -> beta == 1.0 bit-exact!
            beta = a_val / z_new
            d = W[s, u] - mu[u]
            mu[u] = mu[u] + beta * d
            # Finch/West exact non-negative incremental EWMA variance:
            # exact 0.0 on first obs (1 - 1.0 == 0.0) and exact 0.0 whenever W == const!
            var[u] = (one - beta) * (var[u] + beta * (d * d))
            z[u] = z_new
            cnt[u] = cnt[u] + 1
        mu_hist[s] = mu
        var_hist[s] = var
        cnt_hist[s] = cnt
    return mu_hist, var_hist, cnt_hist


def _run_expanding_stream_np(
    W: np.ndarray,
    upd: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run incremental Welford expanding mean & variance over `[T, N]`."""
    T, N = W.shape
    dtype = W.dtype
    mu = np.zeros(N, dtype=dtype)
    var = np.zeros(N, dtype=dtype)
    cnt = np.zeros(N, dtype=np.int32)

    mu_hist = np.zeros((T, N), dtype=dtype)
    var_hist = np.zeros((T, N), dtype=dtype)
    cnt_hist = np.zeros((T, N), dtype=np.int32)

    one = dtype.type(1.0)
    for s in range(T):
        u = upd[s]
        if np.any(u):
            cnt_new = cnt[u] + 1
            beta = one / cnt_new.astype(dtype)
            d = W[s, u] - mu[u]
            mu[u] = mu[u] + beta * d
            var[u] = (one - beta) * (var[u] + beta * (d * d))
            cnt[u] = cnt_new
        mu_hist[s] = mu
        var_hist[s] = var
        cnt_hist[s] = cnt
    return mu_hist, var_hist, cnt_hist


def _run_sma_stream_np(
    W: np.ndarray,
    upd: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Anchored rolling SMA over `[max(0, s - window + 1), s]` with bit-exact constant fixed point."""
    T, N = W.shape
    dtype = W.dtype
    mu_hist = np.zeros((T, N), dtype=dtype)
    var_hist = np.zeros((T, N), dtype=dtype)
    cnt_hist = np.zeros((T, N), dtype=np.int32)
    win = int(window)

    last_valid_w = np.zeros(N, dtype=dtype)
    has_valid = np.zeros(N, dtype=bool)

    for s in range(T):
        u_s = upd[s]
        if np.any(u_s):
            last_valid_w[u_s] = W[s, u_s]
            has_valid[u_s] = True
        lo = max(0, s - win + 1)
        u_win = upd[lo : s + 1]  # [L, N]
        cnt = np.sum(u_win, axis=0, dtype=np.int32)
        cnt_hist[s] = cnt
        pos = cnt > 0
        if np.any(pos):
            # Most recent valid weight inside the window as anchor (strictly sign-odd!)
            w_sub = W[lo : s + 1, pos]
            u_sub = u_win[:, pos]
            # Find last True row per coin in window
            rev_idx = np.argmax(u_sub[::-1], axis=0)
            anc_row = (u_sub.shape[0] - 1) - rev_idx
            anchor = w_sub[anc_row, np.arange(w_sub.shape[1])]
            diff = np.where(u_sub, w_sub - anchor[None, :], dtype.type(0.0))
            cnt_f = cnt[pos].astype(dtype)
            mu_s = anchor + np.sum(diff, axis=0, dtype=dtype) / cnt_f
            dev = np.where(u_sub, w_sub - mu_s[None, :], dtype.type(0.0))
            var_s = np.sum(dev * dev, axis=0, dtype=dtype) / cnt_f
            mu_hist[s, pos] = mu_s
            var_hist[s, pos] = var_s
    return mu_hist, var_hist, cnt_hist


def estimate_causal_static_bias_np(
    W: np.ndarray,
    *,
    alive: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
    cfg: StaticBiasConfig | None = None,
) -> CausalStaticBiasResult:
    """Strictly causal rolling per-coin static weight bias estimator (NumPy).

    At bar `t`, `w_static[t]` depends ONLY on `{W[s], alive[s] : s <= t - cfg.lag}`!
    """
    cfg = cfg or StaticBiasConfig()
    cfg.validate()

    w_arr = np.asarray(W)
    if w_arr.dtype not in (np.float32, np.float64):
        w_arr = w_arr.astype(np.float64)
    dtype = w_arr.dtype
    T, N = w_arr.shape

    al, act, upd = _prepare_masks_np(w_arr, alive, active_mask, cfg.respect_inactive_bars)
    w_clean = np.where(upd, w_arr, dtype.type(0.0))

    if cfg.estimator == 'ewma':
        mu_post, var_post, cnt_post = _run_ewma_stream_np(w_clean, upd, _ewma_alpha(cfg.halflife))
    elif cfg.estimator == 'expanding':
        mu_post, var_post, cnt_post = _run_expanding_stream_np(w_clean, upd)
    elif cfg.estimator == 'sma':
        mu_post, var_post, cnt_post = _run_sma_stream_np(w_clean, upd, cfg.window)
    else:  # multi_ewma
        omegas = _normalize_multi_weights(cfg.multi_weights)
        streams = [_run_ewma_stream_np(w_clean, upd, _ewma_alpha(h)) for h in cfg.halflives]
        mu0, var0, cnt_post = streams[0]
        # Anchored convex combination preserves bit-exact constant fixed point!
        mu_post = mu0.copy()
        for m in range(1, len(streams)):
            mu_post = mu_post + dtype.type(omegas[m]) * (streams[m][0] - mu0)
        # Exact law-of-total-variance mixture (exact 0.0 when constant!)
        var_post = np.zeros_like(var0)
        for m, (mu_m, var_m, _) in enumerate(streams):
            d_m = mu_m - mu_post
            var_post = var_post + dtype.type(omegas[m]) * (var_m + d_m * d_m)

    # Strict causal lag shift: bar t reads post-update state at bar t - lag
    lag = int(cfg.lag)
    w_static = np.zeros((T, N), dtype=dtype)
    w_var = np.zeros((T, N), dtype=dtype)
    n_obs = np.zeros((T, N), dtype=np.int32)
    if lag < T:
        w_static[lag:] = mu_post[:-lag]
        w_var[lag:] = var_post[:-lag]
        n_obs[lag:] = cnt_post[:-lag]

    ready_mask = n_obs >= int(cfg.min_obs)
    # Zero out unready, dead, or inactive bars cleanly
    emit_mask = ready_mask & al & act[:, None]
    w_static = np.where(emit_mask, w_static, dtype.type(0.0))
    w_var = np.where(emit_mask, np.maximum(w_var, dtype.type(0.0)), dtype.type(0.0))
    w_rms, rho = _compute_persistence_np(w_static, w_var, emit_mask)

    return CausalStaticBiasResult(
        w_static=w_static.astype(dtype, copy=False),
        w_var=w_var.astype(dtype, copy=False),
        w_rms=w_rms.astype(dtype, copy=False),
        persistence_rho=rho.astype(dtype, copy=False),
        n_obs=n_obs,
        ready_mask=ready_mask,
        active_bar=act,
    )


# ---------------------------------------------------------------------------
# Strictly Causal Static Bias Estimators — PyTorch Differentiable Mirror
# ---------------------------------------------------------------------------

def _prepare_masks_torch(
    W: torch.Tensor,
    alive: torch.Tensor | None,
    active_mask: torch.Tensor | None,
    respect_inactive_bars: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(alive_b [B, T, N], active_bar [B, T], upd [B, T, N])` bool tensors."""
    B, T, N = W.shape
    device = W.device
    if alive is None:
        al = torch.ones((B, T, N), dtype=torch.bool, device=device)
    else:
        al = alive.to(dtype=torch.bool, device=device)
        if al.ndim == 2:
            al = al.unsqueeze(0).expand(B, T, N)

    w_al = torch.where(al, W, torch.zeros_like(W))
    nonzero_bar = torch.abs(w_al).sum(dim=-1) > 0.0  # [B, T]

    if active_mask is None:
        act = nonzero_bar if respect_inactive_bars else torch.ones((B, T), dtype=torch.bool, device=device)
    else:
        am = active_mask.to(dtype=torch.bool, device=device)
        if am.ndim == 1:
            am = am.unsqueeze(0).expand(B, T)
            act = (am & nonzero_bar) if respect_inactive_bars else am
        elif am.ndim == 2 and am.shape == (B, T):
            act = (am & nonzero_bar) if respect_inactive_bars else am
        elif am.ndim == 2 and am.shape == (T, N):
            am3 = am.unsqueeze(0).expand(B, T, N)
            al = al & am3
            act = am3.any(dim=-1)
            if respect_inactive_bars:
                act = act & (torch.abs(torch.where(al, W, torch.zeros_like(W))).sum(dim=-1) > 0.0)
        elif am.ndim == 3 and am.shape == (B, T, N):
            al = al & am
            act = am.any(dim=-1)
            if respect_inactive_bars:
                act = act & (torch.abs(torch.where(al, W, torch.zeros_like(W))).sum(dim=-1) > 0.0)
        else:
            raise ValueError(f'Unsupported active_mask shape {tuple(am.shape)} for W shape {(B, T, N)}')

    upd = al & act.unsqueeze(-1)
    return al, act, upd


def _run_ewma_stream_torch(
    W: torch.Tensor,
    upd: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable incremental Welford/Finch bias-corrected EWMA over `[B, T, N]`."""
    B, T, N = W.shape
    dtype = W.dtype
    device = W.device

    mu = torch.zeros((B, N), dtype=dtype, device=device)
    var = torch.zeros((B, N), dtype=dtype, device=device)
    z = torch.zeros((B, N), dtype=dtype, device=device)
    cnt = torch.zeros((B, N), dtype=torch.int64, device=device)

    a_t = torch.tensor(float(alpha), dtype=dtype, device=device)
    one_m_a = torch.tensor(1.0 - float(alpha), dtype=dtype, device=device)
    one_t = torch.tensor(1.0, dtype=dtype, device=device)

    mu_list: list[torch.Tensor] = []
    var_list: list[torch.Tensor] = []
    cnt_list: list[torch.Tensor] = []

    for s in range(T):
        u = upd[:, s, :]
        w_s = W[:, s, :]
        z_cand = one_m_a * z + a_t
        beta = a_t / z_cand
        d = w_s - mu
        mu_cand = mu + beta * d
        var_cand = (one_t - beta) * (var + beta * (d * d))
        mu = torch.where(u, mu_cand, mu)
        var = torch.where(u, var_cand, var)
        z = torch.where(u, z_cand, z)
        cnt = torch.where(u, cnt + 1, cnt)
        mu_list.append(mu)
        var_list.append(var)
        cnt_list.append(cnt)

    return torch.stack(mu_list, dim=1), torch.stack(var_list, dim=1), torch.stack(cnt_list, dim=1)


def _run_expanding_stream_torch(
    W: torch.Tensor,
    upd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable incremental Welford expanding mean & variance over `[B, T, N]`."""
    B, T, N = W.shape
    dtype = W.dtype
    device = W.device

    mu = torch.zeros((B, N), dtype=dtype, device=device)
    var = torch.zeros((B, N), dtype=dtype, device=device)
    cnt = torch.zeros((B, N), dtype=torch.int64, device=device)
    one_t = torch.tensor(1.0, dtype=dtype, device=device)

    mu_list: list[torch.Tensor] = []
    var_list: list[torch.Tensor] = []
    cnt_list: list[torch.Tensor] = []

    for s in range(T):
        u = upd[:, s, :]
        w_s = W[:, s, :]
        cnt_cand = cnt + 1
        beta = one_t / cnt_cand.to(dtype)
        d = w_s - mu
        mu_cand = mu + beta * d
        var_cand = (one_t - beta) * (var + beta * (d * d))
        mu = torch.where(u, mu_cand, mu)
        var = torch.where(u, var_cand, var)
        cnt = torch.where(u, cnt_cand, cnt)
        mu_list.append(mu)
        var_list.append(var)
        cnt_list.append(cnt)

    return torch.stack(mu_list, dim=1), torch.stack(var_list, dim=1), torch.stack(cnt_list, dim=1)


def _run_sma_stream_torch(
    W: torch.Tensor,
    upd: torch.Tensor,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable anchored rolling SMA over `[B, T, N]` with exact constant fixed point."""
    B, T, N = W.shape
    dtype = W.dtype
    device = W.device
    win = int(window)

    mu_list: list[torch.Tensor] = []
    var_list: list[torch.Tensor] = []
    cnt_list: list[torch.Tensor] = []
    zero_bn = torch.zeros((B, N), dtype=dtype, device=device)

    for s in range(T):
        lo = max(0, s - win + 1)
        u_win = upd[:, lo : s + 1, :]       # [B, L, N]
        w_win = W[:, lo : s + 1, :]         # [B, L, N]
        L = u_win.shape[1]
        cnt = u_win.to(torch.int64).sum(dim=1)  # [B, N]
        pos = cnt > 0

        # Anchor = most recent valid value in window (strictly sign-odd!)
        idx_grid = torch.arange(L, device=device, dtype=torch.int64).view(1, L, 1)
        valid_idx = torch.where(u_win, idx_grid, torch.full_like(idx_grid, -1))
        anc_idx = valid_idx.max(dim=1, keepdim=True).values.clamp(min=0)  # [B, 1, N]
        anchor = torch.gather(w_win, dim=1, index=anc_idx).squeeze(1)     # [B, N]
        anchor = torch.where(pos, anchor, zero_bn)

        diff = torch.where(u_win, w_win - anchor.unsqueeze(1), torch.zeros_like(w_win))
        cnt_safe = cnt.clamp(min=1).to(dtype)
        mu_s = torch.where(pos, anchor + diff.sum(dim=1) / cnt_safe, zero_bn)
        dev = torch.where(u_win, w_win - mu_s.unsqueeze(1), torch.zeros_like(w_win))
        var_s = torch.where(pos, (dev * dev).sum(dim=1) / cnt_safe, zero_bn)

        mu_list.append(mu_s)
        var_list.append(var_s)
        cnt_list.append(cnt)

    return torch.stack(mu_list, dim=1), torch.stack(var_list, dim=1), torch.stack(cnt_list, dim=1)


def estimate_causal_static_bias_torch(
    W: torch.Tensor,
    *,
    alive: torch.Tensor | None = None,
    active_mask: torch.Tensor | None = None,
    cfg: StaticBiasConfig | None = None,
) -> dict[str, torch.Tensor]:
    """Differentiable strictly causal static bias estimator for `[T, N]` or `[B, T, N]` tensors."""
    cfg = cfg or StaticBiasConfig()
    cfg.validate()

    squeeze_b = False
    if W.ndim == 2:
        W3 = W.unsqueeze(0)
        squeeze_b = True
    elif W.ndim == 3:
        W3 = W
    else:
        raise ValueError(f'Expected 2D [T, N] or 3D [B, T, N] tensor, got shape {tuple(W.shape)}')

    B, T, N = W3.shape
    dtype = W3.dtype
    device = W3.device
    al, act, upd = _prepare_masks_torch(W3, alive, active_mask, cfg.respect_inactive_bars)
    w_clean = torch.where(upd, W3, torch.zeros_like(W3))

    if cfg.estimator == 'ewma':
        mu_post, var_post, cnt_post = _run_ewma_stream_torch(w_clean, upd, _ewma_alpha(cfg.halflife))
    elif cfg.estimator == 'expanding':
        mu_post, var_post, cnt_post = _run_expanding_stream_torch(w_clean, upd)
    elif cfg.estimator == 'sma':
        mu_post, var_post, cnt_post = _run_sma_stream_torch(w_clean, upd, cfg.window)
    else:
        omegas = _normalize_multi_weights(cfg.multi_weights)
        streams = [_run_ewma_stream_torch(w_clean, upd, _ewma_alpha(h)) for h in cfg.halflives]
        mu0, var0, cnt_post = streams[0]
        mu_post = mu0
        for m in range(1, len(streams)):
            mu_post = mu_post + torch.tensor(omegas[m], dtype=dtype, device=device) * (streams[m][0] - mu0)
        var_post = torch.zeros_like(var0)
        for m, (mu_m, var_m, _) in enumerate(streams):
            d_m = mu_m - mu_post
            var_post = var_post + torch.tensor(omegas[m], dtype=dtype, device=device) * (var_m + d_m * d_m)

    lag = int(cfg.lag)
    if lag >= T:
        w_static = torch.zeros_like(W3)
        w_var = torch.zeros_like(W3)
        n_obs = torch.zeros((B, T, N), dtype=torch.int64, device=device)
    else:
        pad_f = torch.zeros((B, lag, N), dtype=dtype, device=device)
        pad_i = torch.zeros((B, lag, N), dtype=torch.int64, device=device)
        w_static = torch.cat([pad_f, mu_post[:, :-lag, :]], dim=1)
        w_var = torch.cat([pad_f, var_post[:, :-lag, :]], dim=1)
        n_obs = torch.cat([pad_i, cnt_post[:, :-lag, :]], dim=1)

    ready_mask = n_obs >= int(cfg.min_obs)
    emit_mask = ready_mask & al & act.unsqueeze(-1)
    w_static = torch.where(emit_mask, w_static, torch.zeros_like(W3))
    w_var = torch.where(emit_mask, torch.relu(w_var), torch.zeros_like(W3))
    w_rms, rho = _compute_persistence_torch(w_static, w_var, emit_mask)

    out = {
        'w_static': w_static,
        'w_var': w_var,
        'w_rms': w_rms,
        'persistence_rho': rho,
        'n_obs': n_obs,
        'ready_mask': ready_mask,
        'active_bar': act,
        'alive_mask': al,
    }
    if squeeze_b:
        return {k: v.squeeze(0) for k, v in out.items()}
    return out


# ---------------------------------------------------------------------------
# Hard C0 Projection (Bit-Exact Sign-Odd, NumPy + Differentiable PyTorch)
# ---------------------------------------------------------------------------

def project_c0_heavy_side_np(
    W: np.ndarray,
    alive: np.ndarray | None = None,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    exact_zero_center: bool = False,
    rel_share_cap: float | None = None,
) -> np.ndarray:
    """Strictly sign-odd, vectorized Heavy-Side Hard C0 projection (`[N]` or `[T, N]`)."""
    w_in = np.asarray(W)
    orig_dtype = w_in.dtype if w_in.dtype in (np.float32, np.float64) else np.float64
    squeeze = w_in.ndim == 1
    w = (w_in[None, :] if squeeze else w_in).astype(np.float64, copy=True)
    T, N = w.shape
    if alive is None:
        al = np.ones((T, N), dtype=bool)
    else:
        al_in = np.asarray(alive, dtype=bool)
        al = al_in[None, :] if squeeze else al_in

    lim_net = 0.0 if exact_zero_center else max(float(max_net), 0.0)
    use_rel = (rel_share_cap is not None) and (float(rel_share_cap) > 0.0)
    n_alive = np.sum(al, axis=1, keepdims=True)  # [T, 1]

    w = np.where(al, w, 0.0)
    for _ in range(4):
        w = np.clip(np.where(al, w, 0.0), -float(max_coin), float(max_coin))
        if use_rel:
            gc = np.sum(np.abs(w), axis=1, keepdims=True)
            cap_v = np.minimum(
                float(max_coin),
                float(rel_share_cap) * (16.0 / np.maximum(n_alive, 1.0)) * gc,
            )
            cap_v = np.where(gc > 1e-12, cap_v, float(max_coin))
            w = np.clip(w, -cap_v, cap_v)
        w_pos = np.maximum(w, 0.0)
        w_neg = np.maximum(-w, 0.0)
        sp = np.sum(w_pos, axis=1, keepdims=True)
        sn = np.sum(w_neg, axis=1, keepdims=True)
        target_p = np.minimum(sp, sn + lim_net)
        target_n = np.minimum(sn, sp + lim_net)
        scale_p = np.where(sp > 1e-12, target_p / np.where(sp > 1e-12, sp, 1.0), 1.0)
        scale_n = np.where(sn > 1e-12, target_n / np.where(sn > 1e-12, sn, 1.0), 1.0)
        w = w_pos * scale_p - w_neg * scale_n

    # Final exact box + heavy-side net clamp (only shrinks -> never violates max_coin!)
    w = np.clip(np.where(al, w, 0.0), -float(max_coin), float(max_coin))
    w_pos = np.maximum(w, 0.0)
    w_neg = np.maximum(-w, 0.0)
    sp = np.sum(w_pos, axis=1, keepdims=True)
    sn = np.sum(w_neg, axis=1, keepdims=True)
    target_p = np.minimum(sp, sn + lim_net)
    target_n = np.minimum(sn, sp + lim_net)
    scale_p = np.where(sp > 1e-12, target_p / np.where(sp > 1e-12, sp, 1.0), 1.0)
    scale_n = np.where(sn > 1e-12, target_n / np.where(sn > 1e-12, sn, 1.0), 1.0)
    w = w_pos * scale_p - w_neg * scale_n

    gross = np.sum(np.abs(w), axis=1, keepdims=True)
    g_scale = np.where(gross > float(max_gross), float(max_gross) / np.where(gross > 1e-12, gross, 1.0), 1.0)
    w = np.where(al, w * g_scale, 0.0)
    out = w.astype(orig_dtype, copy=False)
    return out[0] if squeeze else out


def project_c0_uniform_np(
    W: np.ndarray,
    alive: np.ndarray | None = None,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    exact_zero_center: bool = False,
) -> np.ndarray:
    """Strictly sign-odd Uniform-Shift Hard C0 projection (`[N]` or `[T, N]`)."""
    w_in = np.asarray(W)
    orig_dtype = w_in.dtype if w_in.dtype in (np.float32, np.float64) else np.float64
    squeeze = w_in.ndim == 1
    w = (w_in[None, :] if squeeze else w_in).astype(np.float64, copy=True)
    T, N = w.shape
    if alive is None:
        al = np.ones((T, N), dtype=bool)
    else:
        al_in = np.asarray(alive, dtype=bool)
        al = al_in[None, :] if squeeze else al_in

    lim_net = 0.0 if exact_zero_center else max(float(max_net), 0.0)
    n_alive = np.maximum(np.sum(al, axis=1, keepdims=True).astype(np.float64), 1.0)

    w = np.where(al, w, 0.0)
    for _ in range(6):
        w = np.clip(np.where(al, w, 0.0), -float(max_coin), float(max_coin))
        net = np.sum(w, axis=1, keepdims=True)
        excess = net - np.clip(net, -lim_net, lim_net)
        w = np.where(al, w - excess / n_alive, 0.0)

    # Guarantee hard box cap and hard net cap simultaneously via final heavy-side pass
    w = project_c0_heavy_side_np(
        w,
        al,
        max_coin=max_coin,
        max_net=lim_net,
        max_gross=max_gross,
        exact_zero_center=exact_zero_center,
    )
    out = w.astype(orig_dtype, copy=False)
    return out[0] if squeeze else out


def project_c0_heavy_side_torch(
    W: torch.Tensor,
    alive: torch.Tensor | None = None,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    exact_zero_center: bool = False,
    rel_share_cap: float | None = None,
) -> torch.Tensor:
    """Differentiable, branchless, bit-exact `0.00e+00` sign-odd Heavy-Side Hard C0 projection."""
    dtype = W.dtype
    device = W.device
    if alive is None:
        al = torch.ones_like(W, dtype=torch.bool)
    else:
        al = alive.to(dtype=torch.bool, device=device)
        if al.ndim < W.ndim:
            al = al.expand_as(W)

    zero = torch.zeros_like(W)
    one_s = torch.ones_like(W[..., :1])
    w = torch.where(al, W, zero)
    lim_net = 0.0 if exact_zero_center else max(float(max_net), 0.0)
    use_rel = (rel_share_cap is not None) and (float(rel_share_cap) > 0.0)
    n_alive = al.to(dtype).sum(dim=-1, keepdim=True).clamp(min=1.0)

    for _ in range(4):
        w = torch.clamp(torch.where(al, w, zero), -float(max_coin), float(max_coin))
        if use_rel:
            gc = torch.abs(w).sum(dim=-1, keepdim=True)
            cap_v = torch.clamp(
                float(rel_share_cap) * (16.0 / n_alive) * gc,
                max=float(max_coin),
            )
            cap_v = torch.where(gc > 1e-12, cap_v, torch.full_like(cap_v, float(max_coin)))
            w = torch.clamp(w, -cap_v, cap_v)
        w_pos = torch.relu(w)
        w_neg = torch.relu(-w)
        sp = w_pos.sum(dim=-1, keepdim=True)
        sn = w_neg.sum(dim=-1, keepdim=True)
        target_p = torch.minimum(sp, sn + lim_net)
        target_n = torch.minimum(sn, sp + lim_net)
        scale_p = torch.where(sp > 1e-12, target_p / sp.clamp(min=1e-12), one_s)
        scale_n = torch.where(sn > 1e-12, target_n / sn.clamp(min=1e-12), one_s)
        w = w_pos * scale_p - w_neg * scale_n

    # Final exact box + heavy-side net clamp
    w = torch.clamp(torch.where(al, w, zero), -float(max_coin), float(max_coin))
    w_pos = torch.relu(w)
    w_neg = torch.relu(-w)
    sp = w_pos.sum(dim=-1, keepdim=True)
    sn = w_neg.sum(dim=-1, keepdim=True)
    target_p = torch.minimum(sp, sn + lim_net)
    target_n = torch.minimum(sn, sp + lim_net)
    scale_p = torch.where(sp > 1e-12, target_p / sp.clamp(min=1e-12), one_s)
    scale_n = torch.where(sn > 1e-12, target_n / sn.clamp(min=1e-12), one_s)
    w = w_pos * scale_p - w_neg * scale_n

    gross = torch.abs(w).sum(dim=-1, keepdim=True)
    g_scale = torch.where(
        gross > float(max_gross),
        float(max_gross) / gross.clamp(min=1e-12),
        one_s,
    )
    return torch.where(al, w * g_scale, zero)


def project_c0_uniform_torch(
    W: torch.Tensor,
    alive: torch.Tensor | None = None,
    *,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    exact_zero_center: bool = False,
) -> torch.Tensor:
    """Differentiable, bit-exact `0.00e+00` sign-odd Uniform-Shift Hard C0 projection."""
    dtype = W.dtype
    device = W.device
    if alive is None:
        al = torch.ones_like(W, dtype=torch.bool)
    else:
        al = alive.to(dtype=torch.bool, device=device)
        if al.ndim < W.ndim:
            al = al.expand_as(W)

    zero = torch.zeros_like(W)
    lim_net = 0.0 if exact_zero_center else max(float(max_net), 0.0)
    n_alive = al.to(dtype).sum(dim=-1, keepdim=True).clamp(min=1.0)
    w = torch.where(al, W, zero)
    for _ in range(6):
        w = torch.clamp(torch.where(al, w, zero), -float(max_coin), float(max_coin))
        net = w.sum(dim=-1, keepdim=True)
        excess = net - torch.clamp(net, -lim_net, lim_net)
        w = torch.where(al, w - excess / n_alive, zero)

    return project_c0_heavy_side_torch(
        w,
        al,
        max_coin=max_coin,
        max_net=lim_net,
        max_gross=max_gross,
        exact_zero_center=exact_zero_center,
    )


def check_c0_compliance_np(
    W: np.ndarray,
    *,
    alive: np.ndarray | None = None,
    oos_mask: np.ndarray | None = None,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Verify hard C0 portfolio constraints on a `[T, N]` weight matrix."""
    w = np.asarray(W, dtype=np.float64)
    T, N = w.shape
    al = np.ones((T, N), dtype=bool) if alive is None else np.asarray(alive, dtype=bool)
    dead_max = float(np.max(np.abs(w[~al]))) if np.any(~al) else 0.0
    if oos_mask is not None:
        om = np.asarray(oos_mask, dtype=bool)
        pre_oos_max = float(np.max(np.abs(w[~om]))) if np.any(~om) else 0.0
    else:
        pre_oos_max = 0.0

    max_coin_abs = float(np.max(np.abs(w))) if w.size > 0 else 0.0
    gross_s = np.sum(np.abs(w), axis=1)
    net_s = np.abs(np.sum(w, axis=1))
    max_gross_obs = float(np.max(gross_s)) if len(gross_s) > 0 else 0.0
    max_abs_net_obs = float(np.max(net_s)) if len(net_s) > 0 else 0.0

    c0_pass = bool(
        (max_coin_abs <= float(max_coin) + tol)
        and (max_gross_obs <= float(max_gross) + tol)
        and (max_abs_net_obs <= float(max_net) + tol)
        and (dead_max == 0.0)
        and (pre_oos_max == 0.0)
    )
    return {
        'max_coin_abs': max_coin_abs,
        'max_gross': max_gross_obs,
        'max_abs_net': max_abs_net_obs,
        'dead_coin_max_abs_w': dead_max,
        'pre_oos_max_abs_w': pre_oos_max,
        'c0_pass': c0_pass,
    }


# ---------------------------------------------------------------------------
# Causal Coin-Drift Shrinkage Layer (Post-Hoc NumPy + Differentiable PyTorch)
# ---------------------------------------------------------------------------

def _shrink_core_np(
    w_clean: np.ndarray,
    w_static: np.ndarray,
    rho: np.ndarray,
    ready: np.ndarray,
    emit: np.ndarray,
    cfg: StaticBiasConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply shrinkage rule before C0 projection. Returns `(w_shrunk, lambda_eff)`."""
    dtype = w_clean.dtype
    lam = dtype.type(cfg.shrink_strength)
    one = dtype.type(1.0)
    zero = dtype.type(0.0)

    if cfg.cold_start_mode == 'shrink_to_zero':
        w_cold = (one - lam) * w_clean
    else:
        w_cold = w_clean

    if cfg.mode == 'additive':
        w_ready = w_clean - lam * w_static
        lam_eff = np.where(ready, lam, zero)
    elif cfg.mode == 'coin_aligned_cap':
        # overlap(x, a) = ReLU(min(x, a)) - ReLU(min(-x, -a))
        # Exact 0.00e+00 sign-odd, exact c on constant weights, never flips sign or inflates!
        overlap = np.maximum(zero, np.minimum(w_clean, w_static)) - np.maximum(
            zero, np.minimum(-w_clean, -w_static)
        )
        w_ready = w_clean - lam * overlap
        lam_eff = np.where(ready, lam, zero)
    elif cfg.mode == 'orthogonal_aligned':
        # Project ready coins onto trailing static vector; shrink positive alignment only
        wr = np.where(ready & emit, w_clean, zero)
        ws = np.where(ready & emit, w_static, zero)
        dot = np.sum(wr * ws, axis=-1, keepdims=True)
        norm2 = np.sum(ws * ws, axis=-1, keepdims=True)
        gamma = np.where(norm2 > zero, dot / np.where(norm2 > zero, norm2, one), zero)
        gamma_pos = np.maximum(gamma, zero)
        w_ready = w_clean - lam * (gamma_pos * w_static)
        lam_eff = np.where(ready, lam * np.minimum(gamma_pos, one), zero)
    else:  # adaptive
        r_free = dtype.type(cfg.rho_free)
        denom = dtype.type(1.0 - float(cfg.rho_free))
        excess = np.clip((rho - r_free) / denom, zero, one)
        gate = np.power(excess, dtype.type(cfg.rho_power))
        lam_eff = np.where(ready, lam * gate, zero)
        w_ready = w_clean - lam_eff * w_static

    w_shrunk = np.where(emit, np.where(ready, w_ready, w_cold), zero)
    return w_shrunk.astype(dtype, copy=False), lam_eff.astype(dtype, copy=False)


def apply_causal_static_shrinkage_np(
    W: np.ndarray,
    *,
    alive: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
    cfg: StaticBiasConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply strictly causal, sign-odd, C0-preserving Coin-Drift Shrinkage Layer (NumPy)."""
    cfg = cfg or StaticBiasConfig()
    cfg.validate()

    w_in = np.asarray(W)
    if w_in.dtype not in (np.float32, np.float64):
        w_in = w_in.astype(np.float64)
    dtype = w_in.dtype

    bias = estimate_causal_static_bias_np(w_in, alive=alive, active_mask=active_mask, cfg=cfg)
    al = np.ones_like(w_in, dtype=bool) if alive is None else np.asarray(alive, dtype=bool)
    emit = al & bias.active_bar[:, None]
    w_clean = np.where(emit, w_in, dtype.type(0.0))

    w_shrunk, lam_eff = _shrink_core_np(
        w_clean,
        bias.w_static,
        bias.persistence_rho,
        bias.ready_mask,
        emit,
        cfg,
    )

    if cfg.apply_c0:
        if cfg.net_projection == 'heavy_side':
            w_out = project_c0_heavy_side_np(
                w_shrunk,
                emit,
                max_coin=cfg.max_coin,
                max_net=cfg.max_net,
                max_gross=cfg.max_gross,
                exact_zero_center=cfg.exact_zero_center,
                rel_share_cap=cfg.rel_share_cap,
            )
        else:
            w_out = project_c0_uniform_np(
                w_shrunk,
                emit,
                max_coin=cfg.max_coin,
                max_net=cfg.max_net,
                max_gross=cfg.max_gross,
                exact_zero_center=cfg.exact_zero_center,
            )
    else:
        w_out = w_shrunk

    # Ensure inactive / dead bars remain strictly 0.0
    w_out = np.where(emit, w_out, dtype.type(0.0)).astype(dtype, copy=False)

    w_in_f = np.asarray(w_clean, dtype=np.float64)
    w_out_f = np.asarray(w_out, dtype=np.float64)
    act_rows = bias.active_bar
    gross_in = float(np.mean(np.sum(np.abs(w_in_f[act_rows]), axis=1))) if np.any(act_rows) else 0.0
    gross_out = float(np.mean(np.sum(np.abs(w_out_f[act_rows]), axis=1))) if np.any(act_rows) else 0.0
    c0_audit = check_c0_compliance_np(
        w_out,
        alive=al,
        oos_mask=bias.active_bar if cfg.respect_inactive_bars else None,
        max_coin=cfg.max_coin,
        max_net=0.0 if cfg.exact_zero_center else cfg.max_net,
        max_gross=cfg.max_gross,
    )
    diag = {
        'bias_result': bias,
        'lambda_eff_mean': float(np.mean(lam_eff[emit & bias.ready_mask])) if np.any(emit & bias.ready_mask) else 0.0,
        'mean_persistence_rho': float(np.mean(bias.persistence_rho[emit & bias.ready_mask])) if np.any(emit & bias.ready_mask) else 0.0,
        'mean_gross_in': gross_in,
        'mean_gross_out': gross_out,
        'gross_retention_ratio': float(gross_out / max(gross_in, 1e-12)) if gross_in > 1e-12 else 0.0,
        'c0_audit': c0_audit,
    }
    return w_out, diag


def _shrink_core_torch(
    w_clean: torch.Tensor,
    w_static: torch.Tensor,
    rho: torch.Tensor,
    ready: torch.Tensor,
    emit: torch.Tensor,
    cfg: StaticBiasConfig,
) -> torch.Tensor:
    """Differentiable shrinkage core supporting `[B, N]`, `[T, N]`, or `[B, T, N]`."""
    dtype = w_clean.dtype
    device = w_clean.device
    lam = torch.tensor(float(cfg.shrink_strength), dtype=dtype, device=device)
    one = torch.tensor(1.0, dtype=dtype, device=device)
    zero = torch.zeros_like(w_clean)

    w_cold = (one - lam) * w_clean if cfg.cold_start_mode == 'shrink_to_zero' else w_clean

    if cfg.mode == 'additive':
        w_ready = w_clean - lam * w_static
    elif cfg.mode == 'coin_aligned_cap':
        overlap = torch.relu(torch.minimum(w_clean, w_static)) - torch.relu(
            torch.minimum(-w_clean, -w_static)
        )
        w_ready = w_clean - lam * overlap
    elif cfg.mode == 'orthogonal_aligned':
        mask_r = ready & emit
        wr = torch.where(mask_r, w_clean, zero)
        ws = torch.where(mask_r, w_static, zero)
        dot = (wr * ws).sum(dim=-1, keepdim=True)
        norm2 = (ws * ws).sum(dim=-1, keepdim=True)
        safe_n2 = torch.where(norm2 > 0.0, norm2, torch.ones_like(norm2))
        gamma = torch.where(norm2 > 0.0, dot / safe_n2, torch.zeros_like(dot))
        gamma_pos = torch.relu(gamma)
        w_ready = w_clean - lam * (gamma_pos * w_static)
    else:  # adaptive
        r_free = torch.tensor(float(cfg.rho_free), dtype=dtype, device=device)
        denom = torch.tensor(1.0 - float(cfg.rho_free), dtype=dtype, device=device)
        excess = torch.clamp((rho - r_free) / denom, 0.0, 1.0)
        # Safe power avoiding zero-base NaN gradients when rho_power == 1.0 or > 1.0
        gate = torch.pow(excess, float(cfg.rho_power))
        w_ready = w_clean - (lam * gate) * w_static

    return torch.where(emit, torch.where(ready, w_ready, w_cold), zero)


class CausalStaticBiasShrinkageLayer(nn.Module):
    """Differentiable, strictly causal, `0.00e+00` sign-odd & C0-preserving Shrinkage Layer.

    Supports:
      - Full-sequence batched forward: `forward(W)` for `[T, N]` or `[B, T, N]`
      - Exact bit-identical O(N) online rollout: `init_state(B, N)` + `step(w_t, alive_t, state)`
        for `ewma`, `expanding`, and `multi_ewma` estimators.
    """

    def __init__(self, cfg: StaticBiasConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or StaticBiasConfig()
        self.cfg.validate()

    def _apply_c0_torch(self, w: torch.Tensor, emit: torch.Tensor) -> torch.Tensor:
        if not self.cfg.apply_c0:
            return torch.where(emit, w, torch.zeros_like(w))
        if self.cfg.net_projection == 'heavy_side':
            w_out = project_c0_heavy_side_torch(
                w,
                emit,
                max_coin=self.cfg.max_coin,
                max_net=self.cfg.max_net,
                max_gross=self.cfg.max_gross,
                exact_zero_center=self.cfg.exact_zero_center,
                rel_share_cap=self.cfg.rel_share_cap,
            )
        else:
            w_out = project_c0_uniform_torch(
                w,
                emit,
                max_coin=self.cfg.max_coin,
                max_net=self.cfg.max_net,
                max_gross=self.cfg.max_gross,
                exact_zero_center=self.cfg.exact_zero_center,
            )
        return torch.where(emit, w_out, torch.zeros_like(w))

    def forward(
        self,
        W: torch.Tensor,
        alive: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
        *,
        return_components: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        est = estimate_causal_static_bias_torch(W, alive=alive, active_mask=active_mask, cfg=self.cfg)
        al = est['alive_mask']
        act = est['active_bar']
        emit = al & act.unsqueeze(-1)
        w_clean = torch.where(emit, W, torch.zeros_like(W))

        w_shrunk = _shrink_core_torch(
            w_clean,
            est['w_static'],
            est['persistence_rho'],
            est['ready_mask'],
            emit,
            self.cfg,
        )
        w_out = self._apply_c0_torch(w_shrunk, emit)
        if return_components:
            est = dict(est)
            est['w_shrunk_pre_c0'] = w_shrunk
            est['w_out'] = w_out
            return w_out, est
        return w_out

    def init_state(
        self,
        batch_size: int,
        num_coins: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = 'cpu',
    ) -> OnlineStaticBiasState:
        """Initialize strictly causal O(N) online state for step-by-step rollouts."""
        if self.cfg.estimator == 'sma':
            raise ValueError("Online O(N) step() supports 'ewma', 'expanding', 'multi_ewma'; use forward() for 'sma'")
        dev = torch.device(device)
        M = len(self.cfg.halflives) if self.cfg.estimator == 'multi_ewma' else 1
        mu = torch.zeros((M, batch_size, num_coins), dtype=dtype, device=dev)
        var = torch.zeros((M, batch_size, num_coins), dtype=dtype, device=dev)
        z = torch.zeros((M, batch_size, num_coins), dtype=dtype, device=dev)
        cnt = torch.zeros((batch_size, num_coins), dtype=torch.int64, device=dev)
        zero_bn = torch.zeros((batch_size, num_coins), dtype=dtype, device=dev)
        lag_queue = [(zero_bn.clone(), zero_bn.clone(), cnt.clone()) for _ in range(int(self.cfg.lag))]
        return OnlineStaticBiasState(mu=mu, var=var, z=z, cnt=cnt, lag_queue=lag_queue)

    def step(
        self,
        w_t: torch.Tensor,
        state: OnlineStaticBiasState,
        *,
        alive_t: torch.Tensor | None = None,
        active_t: torch.Tensor | None = None,
        detach_state: bool = False,
    ) -> tuple[torch.Tensor, OnlineStaticBiasState, dict[str, torch.Tensor]]:
        """Execute ONE strictly causal online bar `[B, N]` matching `forward()` bit-for-bit."""
        if w_t.ndim != 2:
            raise ValueError(f'step() expects [B, N] tensor, got {tuple(w_t.shape)}')
        B, N = w_t.shape
        dtype = w_t.dtype
        device = w_t.device

        al = torch.ones((B, N), dtype=torch.bool, device=device) if alive_t is None else alive_t.to(dtype=torch.bool, device=device)
        w_al = torch.where(al, w_t, torch.zeros_like(w_t))
        nonzero_b = torch.abs(w_al).sum(dim=-1) > 0.0
        if active_t is None:
            act = nonzero_b if self.cfg.respect_inactive_bars else torch.ones((B,), dtype=torch.bool, device=device)
        else:
            at = active_t.to(dtype=torch.bool, device=device)
            act = (at & nonzero_b) if self.cfg.respect_inactive_bars else at

        emit = al & act.unsqueeze(-1)
        w_clean = torch.where(emit, w_t, torch.zeros_like(w_t))

        # 1. Read strictly lagged snapshot from FIFO head (depends ONLY on <= t - lag!)
        lag_mu, lag_var, lag_cnt = state.lag_queue[0]
        ready = lag_cnt >= int(self.cfg.min_obs)
        emit_ready = ready & emit
        w_static_t = torch.where(emit_ready, lag_mu, torch.zeros_like(w_t))
        w_var_t = torch.where(emit_ready, torch.relu(lag_var), torch.zeros_like(w_t))
        w_rms_t, rho_t = _compute_persistence_torch(w_static_t, w_var_t, emit_ready)

        w_shrunk = _shrink_core_torch(w_clean, w_static_t, rho_t, ready, emit, self.cfg)
        w_out = self._apply_c0_torch(w_shrunk, emit)

        # 2. Update running causal state with bar t and push to FIFO tail for t + lag
        one_t = torch.tensor(1.0, dtype=dtype, device=device)
        w_upd = w_clean.detach() if detach_state else w_clean
        cnt_new = torch.where(emit, state.cnt + 1, state.cnt)

        if self.cfg.estimator == 'expanding':
            beta = one_t / (state.cnt + 1).to(dtype)
            d = w_upd - state.mu[0]
            mu_cand = state.mu[0] + beta * d
            var_cand = (one_t - beta) * (state.var[0] + beta * (d * d))
            mu_next = torch.where(emit, mu_cand, state.mu[0]).unsqueeze(0)
            var_next = torch.where(emit, var_cand, state.var[0]).unsqueeze(0)
            z_next = state.z
            mu_mix = mu_next[0]
            var_mix = var_next[0]
        else:
            hls = self.cfg.halflives if self.cfg.estimator == 'multi_ewma' else (self.cfg.halflife,)
            omegas = _normalize_multi_weights(self.cfg.multi_weights) if self.cfg.estimator == 'multi_ewma' else (1.0,)
            mu_rows: list[torch.Tensor] = []
            var_rows: list[torch.Tensor] = []
            z_rows: list[torch.Tensor] = []
            for m, h in enumerate(hls):
                a_f = _ewma_alpha(h)
                a_t = torch.tensor(a_f, dtype=dtype, device=device)
                one_m_a = torch.tensor(1.0 - a_f, dtype=dtype, device=device)
                z_c = one_m_a * state.z[m] + a_t
                beta = a_t / z_c
                d = w_upd - state.mu[m]
                mu_c = state.mu[m] + beta * d
                var_c = (one_t - beta) * (state.var[m] + beta * (d * d))
                mu_rows.append(torch.where(emit, mu_c, state.mu[m]))
                var_rows.append(torch.where(emit, var_c, state.var[m]))
                z_rows.append(torch.where(emit, z_c, state.z[m]))
            mu_next = torch.stack(mu_rows, dim=0)
            var_next = torch.stack(var_rows, dim=0)
            z_next = torch.stack(z_rows, dim=0)

            mu_mix = mu_rows[0]
            for m in range(1, len(mu_rows)):
                mu_mix = mu_mix + torch.tensor(omegas[m], dtype=dtype, device=device) * (mu_rows[m] - mu_rows[0])
            var_mix = torch.zeros_like(var_rows[0])
            for m in range(len(mu_rows)):
                dm = mu_rows[m] - mu_mix
                var_mix = var_mix + torch.tensor(omegas[m], dtype=dtype, device=device) * (var_rows[m] + dm * dm)

        if detach_state:
            mu_next = mu_next.detach()
            var_next = var_next.detach()
            z_next = z_next.detach()
            mu_mix = mu_mix.detach()
            var_mix = var_mix.detach()

        next_queue = list(state.lag_queue[1:]) + [(mu_mix, var_mix, cnt_new)]
        next_state = OnlineStaticBiasState(
            mu=mu_next,
            var=var_next,
            z=z_next,
            cnt=cnt_new,
            lag_queue=next_queue,
        )
        info = {
            'w_static': w_static_t,
            'w_var': w_var_t,
            'w_rms': w_rms_t,
            'persistence_rho': rho_t,
            'ready_mask': ready,
        }
        return w_out, next_state, info


# ---------------------------------------------------------------------------
# Differentiable Strictly Sign-Even Training Regularizer
# ---------------------------------------------------------------------------

def causal_static_bias_loss_torch(
    W: torch.Tensor,
    *,
    alive: torch.Tensor | None = None,
    active_mask: torch.Tensor | None = None,
    cfg: StaticBiasConfig | None = None,
    w_static_l2: float = 1.0,
    w_static_ratio: float = 0.25,
    w_persist_hinge: float = 0.25,
    w_online_align: float = 0.50,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Strictly sign-even, strictly causal training regularizer penalizing static coin drift.

    Every loss term satisfies `L(-W) == L(W)` to `0.00e+00`:
      - `static_l2`: mean squared causal static bias `E[w_static^2]`
      - `static_ratio`: scale-free energy share `E[||w_static||_2^2 / (||W||_2^2 + eps)]`
      - `persist_hinge`: deadzoned persistence penalty `E[ReLU(rho - rho_free)^2]`
      - `online_align`: immediate-step gradient opposing static continuation `E[ReLU(sg(w_static) * W)]`
    """
    cfg = cfg or StaticBiasConfig()
    est = estimate_causal_static_bias_torch(W, alive=alive, active_mask=active_mask, cfg=cfg)
    ws = est['w_static']
    rho = est['persistence_rho']
    mask = est['ready_mask'] & est['alive_mask'] & est['active_bar'].unsqueeze(-1)
    m_f = mask.to(W.dtype)
    denom_m = m_f.sum().clamp(min=1.0)

    static_l2 = ((ws * ws) * m_f).sum() / denom_m

    ws_e = ((ws * ws) * m_f).sum(dim=-1)
    w_e = ((W * W) * m_f).sum(dim=-1)
    bar_ready = mask.any(dim=-1).to(W.dtype)
    bar_denom = bar_ready.sum().clamp(min=1.0)
    static_ratio = ((ws_e / (w_e + float(eps))) * bar_ready).sum() / bar_denom

    excess_rho = torch.relu(rho - float(cfg.rho_free))
    persist_hinge = ((excess_rho * excess_rho) * m_f).sum() / denom_m

    # Strictly sign-even alignment: (-sg(ws)) * (-W) == +sg(ws) * W!
    align_pos = torch.relu(ws.detach() * W)
    online_align = (align_pos * m_f).sum() / denom_m

    total = (
        float(w_static_l2) * static_l2
        + float(w_static_ratio) * static_ratio
        + float(w_persist_hinge) * persist_hinge
        + float(w_online_align) * online_align
    )
    comps = {
        'total_static_loss': total,
        'static_l2': static_l2,
        'static_ratio': static_ratio,
        'persist_hinge': persist_hinge,
        'online_align': online_align,
    }
    return total, comps


class CausalStaticBiasRegularizer(nn.Module):
    """Module wrapper around `causal_static_bias_loss_torch` for RL/policy training."""

    def __init__(
        self,
        cfg: StaticBiasConfig | None = None,
        *,
        w_static_l2: float = 1.0,
        w_static_ratio: float = 0.25,
        w_persist_hinge: float = 0.25,
        w_online_align: float = 0.50,
    ) -> None:
        super().__init__()
        self.cfg = cfg or StaticBiasConfig()
        self.cfg.validate()
        self.w_static_l2 = float(w_static_l2)
        self.w_static_ratio = float(w_static_ratio)
        self.w_persist_hinge = float(w_persist_hinge)
        self.w_online_align = float(w_online_align)

    def forward(
        self,
        W: torch.Tensor,
        alive: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return causal_static_bias_loss_torch(
            W,
            alive=alive,
            active_mask=active_mask,
            cfg=self.cfg,
            w_static_l2=self.w_static_l2,
            w_static_ratio=self.w_static_ratio,
            w_persist_hinge=self.w_persist_hinge,
            w_online_align=self.w_online_align,
        )


# ---------------------------------------------------------------------------
# Strictly Causal Directional Dynamic Energy & Risk-Layer Shield Wrapper
# ---------------------------------------------------------------------------

def compute_directional_dynamic_energy_np(
    W: np.ndarray,
    *,
    alive: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
    halflife: float = 126.0,
    lag: int = 1,
    min_dir_obs: int = 2,
    e_floor: float = 0.05,
    e_knee: float = 0.35,
    gate_power: float = 1.0,
    cold_start_gate: float = 0.0,
    respect_inactive_bars: bool = True,
) -> dict[str, np.ndarray]:
    """Strictly causal, scale-invariant, `0.00e+00` sign-even Directional Dynamic Energy.

    Normalizes active weight vectors to unit sphere `u_s = W_s / ||W_s||_2` (exact sign-odd,
    invariant to arbitrary positive scalar risk-layer multiplier `m_s > 0`!) and tracks
    Welford-Finch EWMA variance `v_dir`. By identity `sum_i (mu_i^2 + v_dir_i) == 1`:
        `E_dir[t] = sum_i v_dir[t, i] = 1 - ||mu_dir[t]||_2^2 in [0, 1]`
      - Exact `0.0` on constant-weight `W_t = c` AND on risk-scaled static `W_t = m_t * c`!
      - Approaches `1.0` on orthogonal dynamic cross-sectional timing!
    """
    if int(lag) < 1:
        raise ValueError(f'lag must be >= 1, got {lag}')
    if int(min_dir_obs) < 2:
        raise ValueError(f'min_dir_obs must be >= 2, got {min_dir_obs}')
    if float(e_knee) <= float(e_floor) or float(e_floor) < 0.0 or float(e_knee) > 1.0:
        raise ValueError(f'Require 0 <= e_floor < e_knee <= 1, got ({e_floor}, {e_knee})')

    w_arr = np.asarray(W)
    if w_arr.dtype not in (np.float32, np.float64):
        w_arr = w_arr.astype(np.float64)
    dtype = w_arr.dtype
    T, N = w_arr.shape
    al, act, upd = _prepare_masks_np(w_arr, alive, active_mask, respect_inactive_bars)
    w_clean = np.where(upd, w_arr, dtype.type(0.0))

    # Unit-normalize per active bar (exact sign-odd, exact scale-invariant under m_t > 0!)
    sq_norm = np.sum(w_clean * w_clean, axis=1, keepdims=True)
    has_norm = (sq_norm > dtype.type(0.0)) & act[:, None]
    norm = np.sqrt(np.where(has_norm, sq_norm, dtype.type(1.0)))
    u_vec = np.where(has_norm, w_clean / norm, dtype.type(0.0))
    bar_upd = has_norm[:, 0]

    # Run bar-level Welford-Finch EWMA on unit vectors u_s
    alpha = _ewma_alpha(halflife)
    a_val = dtype.type(alpha)
    one_m_a = dtype.type(1.0 - alpha)
    one = dtype.type(1.0)
    zero = dtype.type(0.0)

    mu = np.zeros(N, dtype=dtype)
    var = np.zeros(N, dtype=dtype)
    z = zero
    cnt = 0

    e_post = np.zeros(T, dtype=dtype)
    cnt_post = np.zeros(T, dtype=np.int32)
    for s in range(T):
        if bar_upd[s]:
            z_new = one_m_a * z + a_val
            beta = a_val / z_new
            d = u_vec[s] - mu
            mu = mu + beta * d
            var = (one - beta) * (var + beta * (d * d))
            z = z_new
            cnt += 1
        e_post[s] = np.clip(np.sum(np.maximum(var, zero), dtype=dtype), zero, one)
        cnt_post[s] = cnt

    # Strict causal lag shift
    e_dir = np.zeros(T, dtype=dtype)
    n_dir = np.zeros(T, dtype=np.int32)
    if int(lag) < T:
        e_dir[int(lag):] = e_post[:-int(lag)]
        n_dir[int(lag):] = cnt_post[:-int(lag)]

    ready = (n_dir >= int(min_dir_obs)) & act
    ramp = np.clip(
        (e_dir - dtype.type(e_floor)) / dtype.type(float(e_knee) - float(e_floor)),
        zero,
        one,
    )
    gate_ready = np.power(ramp, dtype.type(gate_power))
    gate_cold = np.full(T, dtype.type(cold_start_gate), dtype=dtype)
    dir_gate = np.where(act, np.where(ready, gate_ready, gate_cold), zero)

    return {
        'dir_dynamic_energy': np.where(ready, e_dir, zero).astype(dtype, copy=False),
        'dir_gate': dir_gate.astype(dtype, copy=False),
        'n_dir_obs': n_dir,
        'ready_dir': ready,
    }


def compute_directional_dynamic_energy_torch(
    W: torch.Tensor,
    *,
    alive: torch.Tensor | None = None,
    active_mask: torch.Tensor | None = None,
    halflife: float = 126.0,
    lag: int = 1,
    min_dir_obs: int = 2,
    e_floor: float = 0.05,
    e_knee: float = 0.35,
    gate_power: float = 1.0,
    cold_start_gate: float = 0.0,
    respect_inactive_bars: bool = True,
) -> dict[str, torch.Tensor]:
    """Differentiable PyTorch mirror of `compute_directional_dynamic_energy_np` (`[T, N]` or `[B, T, N]`)."""
    if int(lag) < 1:
        raise ValueError(f'lag must be >= 1, got {lag}')
    if int(min_dir_obs) < 2:
        raise ValueError(f'min_dir_obs must be >= 2, got {min_dir_obs}')
    if float(e_knee) <= float(e_floor) or float(e_floor) < 0.0 or float(e_knee) > 1.0:
        raise ValueError(f'Require 0 <= e_floor < e_knee <= 1, got ({e_floor}, {e_knee})')

    squeeze_b = False
    if W.ndim == 2:
        W3 = W.unsqueeze(0)
        squeeze_b = True
    elif W.ndim == 3:
        W3 = W
    else:
        raise ValueError(f'Expected [T, N] or [B, T, N], got {tuple(W.shape)}')

    B, T, N = W3.shape
    dtype = W3.dtype
    device = W3.device
    al, act, upd = _prepare_masks_torch(W3, alive, active_mask, respect_inactive_bars)
    w_clean = torch.where(upd, W3, torch.zeros_like(W3))

    sq_norm = (w_clean * w_clean).sum(dim=-1, keepdim=True)
    has_norm = (sq_norm > 0.0) & act.unsqueeze(-1)
    safe_sq = torch.where(has_norm, sq_norm, torch.ones_like(sq_norm))
    u_vec = torch.where(has_norm, w_clean / torch.sqrt(safe_sq), torch.zeros_like(w_clean))
    bar_upd = has_norm.squeeze(-1)  # [B, T]

    alpha = _ewma_alpha(halflife)
    a_t = torch.tensor(alpha, dtype=dtype, device=device)
    one_m_a = torch.tensor(1.0 - alpha, dtype=dtype, device=device)
    one_t = torch.tensor(1.0, dtype=dtype, device=device)

    mu = torch.zeros((B, N), dtype=dtype, device=device)
    var = torch.zeros((B, N), dtype=dtype, device=device)
    z = torch.zeros((B, 1), dtype=dtype, device=device)
    cnt = torch.zeros((B,), dtype=torch.int64, device=device)

    e_list: list[torch.Tensor] = []
    cnt_list: list[torch.Tensor] = []
    for s in range(T):
        bu = bar_upd[:, s]
        bu_col = bu.unsqueeze(-1)
        z_cand = one_m_a * z + a_t
        beta = a_t / z_cand
        d = u_vec[:, s, :] - mu
        mu_c = mu + beta * d
        var_c = (one_t - beta) * (var + beta * (d * d))
        mu = torch.where(bu_col, mu_c, mu)
        var = torch.where(bu_col, var_c, var)
        z = torch.where(bu_col, z_cand, z)
        cnt = torch.where(bu, cnt + 1, cnt)
        e_list.append(torch.clamp(torch.relu(var).sum(dim=-1), 0.0, 1.0))
        cnt_list.append(cnt)

    e_post = torch.stack(e_list, dim=1)
    cnt_post = torch.stack(cnt_list, dim=1)

    lag_i = int(lag)
    if lag_i >= T:
        e_dir = torch.zeros((B, T), dtype=dtype, device=device)
        n_dir = torch.zeros((B, T), dtype=torch.int64, device=device)
    else:
        e_dir = torch.cat([torch.zeros((B, lag_i), dtype=dtype, device=device), e_post[:, :-lag_i]], dim=1)
        n_dir = torch.cat([torch.zeros((B, lag_i), dtype=torch.int64, device=device), cnt_post[:, :-lag_i]], dim=1)

    ready = (n_dir >= int(min_dir_obs)) & act
    ramp = torch.clamp(
        (e_dir - float(e_floor)) / float(float(e_knee) - float(e_floor)),
        0.0,
        1.0,
    )
    gate_ready = torch.pow(ramp, float(gate_power))
    gate_cold = torch.full((B, T), float(cold_start_gate), dtype=dtype, device=device)
    zero_bt = torch.zeros((B, T), dtype=dtype, device=device)
    dir_gate = torch.where(act, torch.where(ready, gate_ready, gate_cold), zero_bt)

    out = {
        'dir_dynamic_energy': torch.where(ready, e_dir, zero_bt),
        'dir_gate': dir_gate,
        'n_dir_obs': n_dir,
        'ready_dir': ready,
    }
    if squeeze_b:
        return {k: v.squeeze(0) for k, v in out.items()}
    return out


@dataclass
class OnlineDirEnergyState:
    """Strictly causal O(N) online state for step-by-step Directional Dynamic Energy `E_dir`."""

    mu: torch.Tensor            # [B, N]
    var: torch.Tensor           # [B, N]
    z: torch.Tensor             # [B, 1]
    cnt: torch.Tensor           # [B] int64
    lag_queue: list[tuple[torch.Tensor, torch.Tensor]]  # length `lag`: (e_dir [B], cnt [B])


def init_dir_energy_state(
    batch_size: int,
    num_coins: int,
    *,
    lag: int = 1,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = 'cpu',
) -> OnlineDirEnergyState:
    """Initialize strictly causal O(N) online state for `step_directional_dynamic_energy_torch`."""
    if int(lag) < 1:
        raise ValueError(f'lag must be >= 1, got {lag}')
    dev = torch.device(device)
    mu = torch.zeros((batch_size, num_coins), dtype=dtype, device=dev)
    var = torch.zeros((batch_size, num_coins), dtype=dtype, device=dev)
    z = torch.zeros((batch_size, 1), dtype=dtype, device=dev)
    cnt = torch.zeros((batch_size,), dtype=torch.int64, device=dev)
    zero_b = torch.zeros((batch_size,), dtype=dtype, device=dev)
    lag_queue = [(zero_b.clone(), cnt.clone()) for _ in range(int(lag))]
    return OnlineDirEnergyState(mu=mu, var=var, z=z, cnt=cnt, lag_queue=lag_queue)


def step_directional_dynamic_energy_torch(
    w_t: torch.Tensor,
    state: OnlineDirEnergyState,
    *,
    alive_t: torch.Tensor | None = None,
    active_t: torch.Tensor | None = None,
    halflife: float = 126.0,
    min_dir_obs: int = 2,
    e_floor: float = 0.05,
    e_knee: float = 0.35,
    gate_power: float = 1.0,
    cold_start_gate: float = 0.0,
    respect_inactive_bars: bool = True,
    detach_state: bool = False,
) -> tuple[dict[str, torch.Tensor], OnlineDirEnergyState]:
    """Execute ONE strictly causal online bar `[B, N]` matching batch `compute_directional_dynamic_energy_torch` bit-for-bit."""
    if w_t.ndim != 2:
        raise ValueError(f'Expected [B, N], got {tuple(w_t.shape)}')
    B, N = w_t.shape
    dtype = w_t.dtype
    device = w_t.device

    al = torch.ones((B, N), dtype=torch.bool, device=device) if alive_t is None else alive_t.to(dtype=torch.bool, device=device)
    w_al = torch.where(al, w_t, torch.zeros_like(w_t))
    nonzero_b = torch.abs(w_al).sum(dim=-1) > 0.0
    if active_t is None:
        act = nonzero_b if respect_inactive_bars else torch.ones((B,), dtype=torch.bool, device=device)
    else:
        at = active_t.to(dtype=torch.bool, device=device)
        act = (at & nonzero_b) if respect_inactive_bars else at

    emit = al & act.unsqueeze(-1)
    w_clean = torch.where(emit, w_t, torch.zeros_like(w_t))

    # 1. Emit strictly lagged E_dir & gate from FIFO head (<= t - lag)
    lag_e, lag_cnt = state.lag_queue[0]
    ready = (lag_cnt >= int(min_dir_obs)) & act
    ramp = torch.clamp((lag_e - float(e_floor)) / float(float(e_knee) - float(e_floor)), 0.0, 1.0)
    gate_ready = torch.pow(ramp, float(gate_power))
    gate_cold = torch.full((B,), float(cold_start_gate), dtype=dtype, device=device)
    zero_b = torch.zeros((B,), dtype=dtype, device=device)
    dir_gate = torch.where(act, torch.where(ready, gate_ready, gate_cold), zero_b)
    e_out = torch.where(ready, lag_e, zero_b)

    # 2. Update unit-direction Welford-Finch EWMA with bar t
    w_upd = w_clean.detach() if detach_state else w_clean
    sq_norm = (w_upd * w_upd).sum(dim=-1, keepdim=True)
    has_norm = (sq_norm > 0.0) & act.unsqueeze(-1)
    safe_sq = torch.where(has_norm, sq_norm, torch.ones_like(sq_norm))
    u_vec = torch.where(has_norm, w_upd / torch.sqrt(safe_sq), torch.zeros_like(w_upd))
    bu = has_norm.squeeze(-1)
    bu_col = has_norm

    alpha = _ewma_alpha(halflife)
    a_t = torch.tensor(alpha, dtype=dtype, device=device)
    one_m_a = torch.tensor(1.0 - alpha, dtype=dtype, device=device)
    one_t = torch.tensor(1.0, dtype=dtype, device=device)

    z_cand = one_m_a * state.z + a_t
    beta = a_t / z_cand
    d = u_vec - state.mu
    mu_next = torch.where(bu_col, state.mu + beta * d, state.mu)
    var_next = torch.where(bu_col, (one_t - beta) * (state.var + beta * (d * d)), state.var)
    z_next = torch.where(bu_col, z_cand, state.z)
    cnt_next = torch.where(bu, state.cnt + 1, state.cnt)
    e_post = torch.clamp(torch.relu(var_next).sum(dim=-1), 0.0, 1.0)

    if detach_state:
        mu_next = mu_next.detach()
        var_next = var_next.detach()
        z_next = z_next.detach()
        e_post = e_post.detach()

    next_queue = list(state.lag_queue[1:]) + [(e_post, cnt_next)]
    next_state = OnlineDirEnergyState(
        mu=mu_next, var=var_next, z=z_next, cnt=cnt_next, lag_queue=next_queue
    )
    info = {
        'dir_dynamic_energy': e_out,
        'dir_gate': dir_gate,
        'n_dir_obs': lag_cnt,
        'ready_dir': ready,
    }
    return info, next_state


PlacementMode = Literal['pre', 'post', 'sandwich']


@dataclass(frozen=True)
class StaticDriftShieldConfig:
    """Configuration for wrapping ANY downstream risk layer against static-drift Sharpe inflation."""

    placement: PlacementMode = 'sandwich'
    pre_cfg: StaticBiasConfig = StaticBiasConfig(
        estimator='ewma', halflife=126.0, lag=1, shrink_strength=0.75, mode='coin_aligned_cap', apply_c0=True
    )
    post_cfg: StaticBiasConfig = StaticBiasConfig(
        estimator='ewma', halflife=126.0, lag=1, shrink_strength=0.50, mode='orthogonal_aligned', apply_c0=True
    )
    use_dir_energy_gate: bool = True
    dir_halflife: float = 126.0
    dir_lag: int = 1
    min_dir_obs: int = 2
    e_floor: float = 0.05
    e_knee: float = 0.35
    gate_power: float = 1.0
    cold_start_gate: float = 0.0
    apply_final_c0: bool = True
    max_coin: float = 0.18
    max_net: float = 0.05
    max_gross: float = 2.0
    exact_zero_center: bool = False
    net_projection: NetProjectionMode = 'heavy_side'

    def validate(self) -> None:
        if self.placement not in ('pre', 'post', 'sandwich'):
            raise ValueError(f'Unknown placement: {self.placement!r}')
        self.pre_cfg.validate()
        self.post_cfg.validate()
        if int(self.dir_lag) < 1 or int(self.min_dir_obs) < 2:
            raise ValueError('dir_lag must be >= 1 and min_dir_obs must be >= 2')
        if not (0.0 <= float(self.e_floor) < float(self.e_knee) <= 1.0):
            raise ValueError('Require 0 <= e_floor < e_knee <= 1')


def shield_risk_layer_np(
    W: np.ndarray,
    risk_fn: Any,
    *,
    alive: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
    shield_cfg: StaticDriftShieldConfig | None = None,
    risk_kwargs: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Wrap any causal risk overlay `risk_fn(W, **risk_kwargs)` to prevent static-drift Sharpe inflation.

    Combines:
      - Pre-risk and/or post-risk causal static bias shrinkage
      - Strictly causal, scale-invariant, sign-even Directional Dynamic Energy Gate `psi_t`
        (computed from input `W` so constant or risk-scaled static portfolios are gated to `0.00e+00`,
        while dynamic timing portfolios with `E_dir >= e_knee` pass through at `1.000000`)
      - Final Hard C0 enforcement.
    """
    scfg = shield_cfg or StaticDriftShieldConfig()
    scfg.validate()
    rkw = dict(risk_kwargs or {})

    w_in = np.asarray(W)
    orig_dtype = w_in.dtype if w_in.dtype in (np.float32, np.float64) else np.float64
    al, act, emit = _prepare_masks_np(w_in, alive, active_mask, True)

    dir_info = compute_directional_dynamic_energy_np(
        w_in,
        alive=al,
        active_mask=active_mask,
        halflife=scfg.dir_halflife,
        lag=scfg.dir_lag,
        min_dir_obs=scfg.min_dir_obs,
        e_floor=scfg.e_floor,
        e_knee=scfg.e_knee,
        gate_power=scfg.gate_power,
        cold_start_gate=scfg.cold_start_gate,
    )

    if scfg.placement in ('pre', 'sandwich'):
        w_pre, pre_diag = apply_causal_static_shrinkage_np(w_in, alive=al, active_mask=active_mask, cfg=scfg.pre_cfg)
    else:
        w_pre, pre_diag = np.where(emit, w_in, orig_dtype.type(0.0)), None

    w_risk = np.asarray(risk_fn(w_pre, **rkw), dtype=orig_dtype)

    if scfg.placement in ('post', 'sandwich'):
        w_post, post_diag = apply_causal_static_shrinkage_np(w_risk, alive=al, active_mask=active_mask, cfg=scfg.post_cfg)
    else:
        w_post, post_diag = np.where(emit, w_risk, orig_dtype.type(0.0)), None

    if scfg.use_dir_energy_gate:
        w_gated = w_post * dir_info['dir_gate'][:, None].astype(orig_dtype, copy=False)
    else:
        w_gated = w_post

    if scfg.apply_final_c0:
        if scfg.net_projection == 'heavy_side':
            w_out = project_c0_heavy_side_np(
                w_gated,
                emit,
                max_coin=scfg.max_coin,
                max_net=scfg.max_net,
                max_gross=scfg.max_gross,
                exact_zero_center=scfg.exact_zero_center,
            )
        else:
            w_out = project_c0_uniform_np(
                w_gated,
                emit,
                max_coin=scfg.max_coin,
                max_net=scfg.max_net,
                max_gross=scfg.max_gross,
                exact_zero_center=scfg.exact_zero_center,
            )
    else:
        w_out = w_gated

    w_out = np.where(emit, w_out, orig_dtype.type(0.0)).astype(orig_dtype, copy=False)
    r_dir = dir_info['ready_dir']
    diag = {
        'placement': scfg.placement,
        'mean_dir_dynamic_energy': float(np.mean(dir_info['dir_dynamic_energy'][r_dir])) if np.any(r_dir) else 0.0,
        'mean_dir_gate': float(np.mean(dir_info['dir_gate'][act])) if np.any(act) else 0.0,
        'frac_bars_gate_zero': float(np.mean(dir_info['dir_gate'][act] <= 1e-12)) if np.any(act) else 0.0,
        'frac_bars_gate_full': float(np.mean(dir_info['dir_gate'][act] >= 1.0 - 1e-9)) if np.any(act) else 0.0,
        'pre_diag': pre_diag,
        'post_diag': post_diag,
        'c0_audit': check_c0_compliance_np(
            w_out,
            alive=al,
            oos_mask=act,
            max_coin=scfg.max_coin,
            max_net=0.0 if scfg.exact_zero_center else scfg.max_net,
            max_gross=scfg.max_gross,
        ),
    }
    return w_out, diag


@dataclass
class OnlineShieldState:
    """Strictly causal O(N) online state for `StaticDriftShieldedRiskWrapper.step()`."""

    pre_state: OnlineStaticBiasState
    post_state: OnlineStaticBiasState
    dir_state: OnlineDirEnergyState


class StaticDriftShieldedRiskWrapper(nn.Module):
    """Differentiable PyTorch wrapper protecting any causal risk module against static-drift inflation."""

    def __init__(
        self,
        risk_module: nn.Module | Any,
        shield_cfg: StaticDriftShieldConfig | None = None,
    ) -> None:
        super().__init__()
        self.shield_cfg = shield_cfg or StaticDriftShieldConfig()
        self.shield_cfg.validate()
        self.risk_module = risk_module
        self.pre_layer = CausalStaticBiasShrinkageLayer(self.shield_cfg.pre_cfg)
        self.post_layer = CausalStaticBiasShrinkageLayer(self.shield_cfg.post_cfg)

    def _project_final_c0(self, w: torch.Tensor, alive: torch.Tensor | None) -> torch.Tensor:
        scfg = self.shield_cfg
        if not scfg.apply_final_c0:
            return w
        if scfg.net_projection == 'heavy_side':
            return project_c0_heavy_side_torch(
                w,
                alive,
                max_coin=scfg.max_coin,
                max_net=scfg.max_net,
                max_gross=scfg.max_gross,
                exact_zero_center=scfg.exact_zero_center,
            )
        return project_c0_uniform_torch(
            w,
            alive,
            max_coin=scfg.max_coin,
            max_net=scfg.max_net,
            max_gross=scfg.max_gross,
            exact_zero_center=scfg.exact_zero_center,
        )

    def forward(
        self,
        W: torch.Tensor,
        alive: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
        **risk_kwargs: Any,
    ) -> torch.Tensor:
        scfg = self.shield_cfg
        dir_info = compute_directional_dynamic_energy_torch(
            W,
            alive=alive,
            active_mask=active_mask,
            halflife=scfg.dir_halflife,
            lag=scfg.dir_lag,
            min_dir_obs=scfg.min_dir_obs,
            e_floor=scfg.e_floor,
            e_knee=scfg.e_knee,
            gate_power=scfg.gate_power,
            cold_start_gate=scfg.cold_start_gate,
        )
        w_pre = self.pre_layer(W, alive=alive, active_mask=active_mask) if scfg.placement in ('pre', 'sandwich') else W
        w_risk = self.risk_module(w_pre, **risk_kwargs)
        w_post = self.post_layer(w_risk, alive=alive, active_mask=active_mask) if scfg.placement in ('post', 'sandwich') else w_risk

        w_gated = (w_post * dir_info['dir_gate'].unsqueeze(-1)) if scfg.use_dir_energy_gate else w_post
        return self._project_final_c0(w_gated, alive)

    def init_shield_state(
        self,
        batch_size: int,
        num_coins: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = 'cpu',
    ) -> OnlineShieldState:
        """Initialize strictly causal O(N) online state for step-by-step rollouts."""
        return OnlineShieldState(
            pre_state=self.pre_layer.init_state(batch_size, num_coins, dtype=dtype, device=device),
            post_state=self.post_layer.init_state(batch_size, num_coins, dtype=dtype, device=device),
            dir_state=init_dir_energy_state(
                batch_size, num_coins, lag=self.shield_cfg.dir_lag, dtype=dtype, device=device
            ),
        )

    def step(
        self,
        w_t: torch.Tensor,
        state: OnlineShieldState,
        *,
        alive_t: torch.Tensor | None = None,
        active_t: torch.Tensor | None = None,
        risk_step_fn: Any | None = None,
        detach_state: bool = False,
        **risk_kwargs: Any,
    ) -> tuple[torch.Tensor, OnlineShieldState, dict[str, torch.Tensor]]:
        """Execute ONE strictly causal online bar `[B, N]` matching batch `forward()` bit-for-bit."""
        scfg = self.shield_cfg
        dir_info, next_dir = step_directional_dynamic_energy_torch(
            w_t,
            state.dir_state,
            alive_t=alive_t,
            active_t=active_t,
            halflife=scfg.dir_halflife,
            min_dir_obs=scfg.min_dir_obs,
            e_floor=scfg.e_floor,
            e_knee=scfg.e_knee,
            gate_power=scfg.gate_power,
            cold_start_gate=scfg.cold_start_gate,
            detach_state=detach_state,
        )
        if scfg.placement in ('pre', 'sandwich'):
            w_pre, next_pre, _ = self.pre_layer.step(
                w_t, state.pre_state, alive_t=alive_t, active_t=active_t, detach_state=detach_state
            )
        else:
            w_pre, next_pre = w_t, state.pre_state

        rf = risk_step_fn if risk_step_fn is not None else self.risk_module
        w_risk = rf(w_pre, **risk_kwargs)

        if scfg.placement in ('post', 'sandwich'):
            w_post, next_post, _ = self.post_layer.step(
                w_risk, state.post_state, alive_t=alive_t, active_t=active_t, detach_state=detach_state
            )
        else:
            w_post, next_post = w_risk, state.post_state

        w_gated = (w_post * dir_info['dir_gate'].unsqueeze(-1)) if scfg.use_dir_energy_gate else w_post
        w_out = self._project_final_c0(w_gated, alive_t)
        next_state = OnlineShieldState(pre_state=next_pre, post_state=next_post, dir_state=next_dir)
        return w_out, next_state, dir_info


# ---------------------------------------------------------------------------
# Drop-In V18 Integration Hooks (Matches Opt-11 `models_v18_gpu.py` Signature)
# ---------------------------------------------------------------------------

def apply_static_bias_neutralizer_causal(
    weights_4h: np.ndarray,
    alive: np.ndarray,
    *,
    window: int = 168,
    strength: float = 0.25,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    mode: ShrinkMode = 'coin_aligned_cap',
    estimator: EstimatorName = 'ewma',
    lag: int = 1,
    min_obs: int = 1,
    exact_zero_center: bool = False,
) -> np.ndarray:
    """Drop-in causal static-bias neutralizer matching `Opt-11` (`models_v18_gpu.py`) contract.

    Fixes pre-OOS zero dilution and cumulative-sum drift present in naive rolling-mean fallbacks.
    Returns `float32` `[T, N]` weights with `0.00e+00` prefix causality, `0.00e+00` sign-oddness,
    exact `0.00e+00` constant-weight zero-output at `strength=1.0`, and Hard C0 compliance.
    """
    w = np.asarray(weights_4h, dtype=np.float64)
    al = np.asarray(alive, dtype=bool)
    lam = float(np.clip(strength, 0.0, 1.0))
    win = max(int(window), 2)
    hl = max(float(win) * 0.5, 1.0)
    cfg = StaticBiasConfig(
        estimator=estimator,
        halflife=hl,
        window=win,
        lag=max(int(lag), 1),
        min_obs=max(int(min_obs), 1),
        shrink_strength=lam,
        mode=mode,
        cold_start_mode='shrink_to_zero',
        apply_c0=True,
        max_coin=float(max_coin),
        max_net=float(max_net),
        max_gross=float(max_gross),
        exact_zero_center=bool(exact_zero_center),
        net_projection='heavy_side',
        respect_inactive_bars=True,
    )
    w_out, _ = apply_causal_static_shrinkage_np(w, alive=al, cfg=cfg)
    return w_out.astype(np.float32)


def neutralize_static_bias_causal(
    weights_4h: np.ndarray,
    alive: np.ndarray,
    *,
    window: int = 168,
    strength: float = 0.25,
    max_coin: float = 0.18,
    max_net: float = 0.05,
    max_gross: float = 2.0,
    **kwargs: Any,
) -> np.ndarray:
    """Alias for `apply_static_bias_neutralizer_causal` (V18 auto-discovery compatibility)."""
    return apply_static_bias_neutralizer_causal(
        weights_4h,
        alive,
        window=window,
        strength=strength,
        max_coin=max_coin,
        max_net=max_net,
        max_gross=max_gross,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Exact Dynamic-Timing vs Static-Coin-Drift Audit Decomposer
# ---------------------------------------------------------------------------

def _standalone_portfolio_stats(
    W: np.ndarray,
    ret: np.ndarray,
    funding: np.ndarray,
    vol_ref: np.ndarray,
    *,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
    bars_per_year: int = BARS_PER_YEAR_4H,
) -> dict[str, float]:
    """Compute exact 0x/1x/2x Sharpe, Ann Ret, Ann Vol, MDD, Calmar, TO/yr for component W."""
    w = np.asarray(W, dtype=np.float64)
    r = np.asarray(ret, dtype=np.float64)
    f = np.asarray(funding, dtype=np.float64)
    sig = np.asarray(vol_ref, dtype=np.float64)
    T = len(w)
    if T == 0:
        return {k: 0.0 for k in (
            'sr_0x', 'sr_1x', 'sr_2x', 'cum_gross_ret', 'cum_price_ret', 'cum_funding_ret',
            'ann_mean_0x', 'ann_vol_0x', 'ann_ret_1x', 'mdd_1x', 'calmar_1x', 'ann_to_x', 'mean_gross',
        )}

    wp = np.vstack([np.zeros((1, w.shape[1]), dtype=np.float64), w[:-1]])
    dw = np.abs(w - wp)
    price_bar = np.sum(w * r, axis=1)
    fund_bar = -np.sum(w * f, axis=1)
    gross_bar = price_bar + fund_bar
    cost_1x = float(fee_rate) * np.sum(dw, axis=1) + float(impact_coef) * np.sum(sig * (dw ** 1.5), axis=1)
    nr_1x = gross_bar - cost_1x
    nr_2x = gross_bar - 2.0 * cost_1x

    def _sr(x: np.ndarray) -> float:
        sd = float(np.std(x, ddof=1)) if len(x) > 2 else 0.0
        return float(np.mean(x) / sd * math.sqrt(float(bars_per_year))) if sd > 1e-12 else 0.0

    sd0 = float(np.std(gross_bar, ddof=1)) if T > 2 else 0.0
    years = float(T) / float(bars_per_year)
    eq1 = np.cumprod(np.maximum(1.0 + nr_1x, 1e-6))
    pk1 = np.maximum.accumulate(eq1)
    mdd1 = float(np.min(eq1 / pk1 - 1.0))
    ann_ret_1x = float((eq1[-1] ** (1.0 / max(years, 1e-6))) - 1.0)
    calmar_1x = float(ann_ret_1x / max(-mdd1, 1e-6)) if mdd1 < -1e-9 else 0.0
    ann_to = float(np.sum(dw) / max(years, 1e-6))

    return {
        'sr_0x': _sr(gross_bar),
        'sr_1x': _sr(nr_1x),
        'sr_2x': _sr(nr_2x),
        'cum_gross_ret': float(np.sum(gross_bar)),
        'cum_price_ret': float(np.sum(price_bar)),
        'cum_funding_ret': float(np.sum(fund_bar)),
        'ann_mean_0x': float(np.mean(gross_bar) * float(bars_per_year)),
        'ann_vol_0x': float(sd0 * math.sqrt(float(bars_per_year))),
        'ann_ret_1x': ann_ret_1x,
        'mdd_1x': mdd1,
        'calmar_1x': calmar_1x,
        'ann_to_x': ann_to,
        'mean_gross': float(np.mean(np.sum(np.abs(w), axis=1))),
    }


def _safe_signed_share(num: float, den: float) -> float:
    return float(num / den) if abs(den) > 1e-12 else 0.0


def _safe_abs_shares(*parts: float) -> list[float]:
    tot = float(sum(abs(x) for x in parts))
    if tot <= 1e-12:
        return [0.0 for _ in parts]
    return [float(abs(x) / tot) for x in parts]


def audit_static_vs_dynamic_np(
    W_exec: np.ndarray,
    ret: np.ndarray,
    *,
    funding: np.ndarray | None = None,
    vol_ref: np.ndarray | None = None,
    alive: np.ndarray | None = None,
    symbols: list[str] | None = None,
    cfg: StaticBiasConfig | None = None,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
    bars_per_year: int = BARS_PER_YEAR_4H,
    eval_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact strictly causal Dynamic-Timing vs Static-Coin-Drift Audit Decomposer.

    Given executed weights `W_exec[T, N]` earning `ret[T, N]` (and paying `funding[T, N]`):
      - 2-Way Exact Identity: `W_exec == W_static + W_dyn`
      - 3-Way Exact Orthogonal Identity: `W_exec == W_static + W_scale + W_ortho`
        where:
          * `W_static`: strictly causal lagged rolling static weight bias
          * `W_scale = (gamma_t - 1) * W_static`: risk-layer / gross-scaling along static direction
          * `W_ortho = W_exec - gamma_t * W_static`: pure orthogonal cross-sectional dynamic timing
      - Aligned vs Contrarian split of `W_scale`: `W_scale = W_scale_aligned + W_scale_contrarian`
      - Exact bar-by-bar return identity residual `< 1e-14`, exact additive Sharpe contributions,
        and exact Euler variance attribution summing to `1.0`.
    """
    cfg = cfg or StaticBiasConfig()
    cfg.validate()

    w = np.asarray(W_exec, dtype=np.float64)
    r = np.asarray(ret, dtype=np.float64)
    if w.ndim != 2 or r.shape != w.shape:
        raise ValueError(f'W_exec {w.shape} and ret {r.shape} must be matching 2D [T, N] arrays')
    T, N = w.shape
    f = np.zeros_like(w) if funding is None else np.asarray(funding, dtype=np.float64)
    sig = np.full_like(w, 0.02) if vol_ref is None else np.asarray(vol_ref, dtype=np.float64)
    al = np.ones((T, N), dtype=bool) if alive is None else np.asarray(alive, dtype=bool)
    syms = list(symbols) if symbols is not None else [f'C{i:02d}' for i in range(N)]

    w = np.where(al, w, 0.0)
    bias = estimate_causal_static_bias_np(w, alive=al, cfg=cfg)
    ready_emit = bias.ready_mask & al & bias.active_bar[:, None]
    w_unready = np.where((~ready_emit) & al & bias.active_bar[:, None], w, 0.0)
    w_ready = np.where(ready_emit, w, 0.0)

    w_static = np.asarray(bias.w_static, dtype=np.float64)
    w_dyn = w_ready - w_static

    # Split static bias into static net market tilt + static cross-sectional coin bias (exact sum == w_static!)
    al_ready_cnt = np.maximum(np.sum(ready_emit, axis=1, keepdims=True).astype(np.float64), 1.0)
    w_static_net_val = np.sum(w_static, axis=1, keepdims=True) / al_ready_cnt
    w_static_net = np.where(ready_emit, w_static_net_val, 0.0)
    w_static_xs = w_static - w_static_net

    # 3-way orthogonal projection onto w_static direction (strictly on ready coins so cold-start never leaks!)
    dot = np.sum(w_ready * w_static, axis=1, keepdims=True)
    norm2 = np.sum(w_static * w_static, axis=1, keepdims=True)
    has_static = norm2 > 1e-18
    gamma = np.where(has_static, dot / np.where(has_static, norm2, 1.0), 0.0)
    w_parallel = np.where(has_static, gamma * w_static, 0.0)
    w_scale = w_parallel - w_static
    w_ortho = w_ready - w_parallel

    # Separate static-aligned scaling (gamma >= 0) vs contrarian flips against static bias (gamma < 0)
    gamma_pos = np.maximum(gamma, 0.0)
    gamma_neg = np.minimum(gamma, 0.0)
    w_scale_aligned = np.where(has_static, (gamma_pos - 1.0) * w_static, 0.0)
    w_scale_contrarian = np.where(has_static, gamma_neg * w_static, 0.0)

    # Apply optional evaluation mask (e.g., OOS slice or post-warmup slice)
    if eval_mask is None:
        m = bias.active_bar if np.any(bias.active_bar) else np.ones(T, dtype=bool)
    else:
        m = np.asarray(eval_mask, dtype=bool)
        if m.shape != (T,):
            raise ValueError(f'eval_mask shape {m.shape} must match T={T}')

    wm, rm, fm, sigm = w[m], r[m], f[m], sig[m]
    wu_m = w_unready[m]
    ws_m, wd_m = w_static[m], w_dyn[m]
    ws_net_m, ws_xs_m = w_static_net[m], w_static_xs[m]
    wsc_m, wo_m = w_scale[m], w_ortho[m]
    wsa_m, wscont_m = w_scale_aligned[m], w_scale_contrarian[m]

    eff_r = rm - fm  # price return minus funding cost
    g_tot = np.sum(wm * eff_r, axis=1)
    g_unready = np.sum(wu_m * eff_r, axis=1)
    g_stat = np.sum(ws_m * eff_r, axis=1)
    g_stat_net = np.sum(ws_net_m * eff_r, axis=1)
    g_stat_xs = np.sum(ws_xs_m * eff_r, axis=1)
    g_dyn = np.sum(wd_m * eff_r, axis=1)
    g_scale = np.sum(wsc_m * eff_r, axis=1)
    g_ortho = np.sum(wo_m * eff_r, axis=1)
    g_scale_al = np.sum(wsa_m * eff_r, axis=1)
    g_scale_ct = np.sum(wscont_m * eff_r, axis=1)

    p_tot = np.sum(wm * rm, axis=1)
    p_stat = np.sum(ws_m * rm, axis=1)
    p_dyn = np.sum(wd_m * rm, axis=1)

    f_tot = -np.sum(wm * fm, axis=1)
    f_stat = -np.sum(ws_m * fm, axis=1)
    f_dyn = -np.sum(wd_m * fm, axis=1)

    # Exact identity residuals (W == W_unready + W_static + W_dyn == W_unready + W_static + W_scale + W_ortho)
    max_weight_resid_2way = float(np.max(np.abs(wm - (wu_m + ws_m + wd_m)))) if len(wm) > 0 else 0.0
    max_weight_resid_3way = float(np.max(np.abs(wm - (wu_m + ws_m + wsc_m + wo_m)))) if len(wm) > 0 else 0.0
    max_ret_resid_2way = float(np.max(np.abs(g_tot - (g_unready + g_stat + g_dyn)))) if len(g_tot) > 0 else 0.0
    max_ret_resid_3way = float(np.max(np.abs(g_tot - (g_unready + g_stat + g_scale + g_ortho)))) if len(g_tot) > 0 else 0.0

    # Cumulative returns and exact signed / abs-normalized shares
    sum_tot = float(np.sum(g_tot))
    sum_unready = float(np.sum(g_unready))
    sum_stat = float(np.sum(g_stat))
    sum_stat_net = float(np.sum(g_stat_net))
    sum_stat_xs = float(np.sum(g_stat_xs))
    sum_dyn = float(np.sum(g_dyn))
    sum_scale = float(np.sum(g_scale))
    sum_ortho = float(np.sum(g_ortho))
    sum_scale_al = float(np.sum(g_scale_al))
    sum_scale_ct = float(np.sum(g_scale_ct))
    sum_ready_tot = sum_stat + sum_dyn

    abs_2way = _safe_abs_shares(sum_stat, sum_dyn)
    abs_3way = _safe_abs_shares(sum_stat, sum_scale, sum_ortho)

    # Exact additive Sharpe contributions (sum + unready == sr_0x_total!)
    sd_tot = float(np.std(g_tot, ddof=1)) if len(g_tot) > 2 else 0.0
    ann_scale = math.sqrt(float(bars_per_year))
    sr_tot_0x = float(np.mean(g_tot) / sd_tot * ann_scale) if sd_tot > 1e-12 else 0.0
    sr_c_unready = float(np.mean(g_unready) / sd_tot * ann_scale) if sd_tot > 1e-12 else 0.0
    sr_c_stat = float(np.mean(g_stat) / sd_tot * ann_scale) if sd_tot > 1e-12 else 0.0
    sr_c_stat_net = float(np.mean(g_stat_net) / sd_tot * ann_scale) if sd_tot > 1e-12 else 0.0
    sr_c_stat_xs = float(np.mean(g_stat_xs) / sd_tot * ann_scale) if sd_tot > 1e-12 else 0.0
    sr_c_dyn = float(np.mean(g_dyn) / sd_tot * ann_scale) if sd_tot > 1e-12 else 0.0
    sr_c_scale = float(np.mean(g_scale) / sd_tot * ann_scale) if sd_tot > 1e-12 else 0.0
    sr_c_ortho = float(np.mean(g_ortho) / sd_tot * ann_scale) if sd_tot > 1e-12 else 0.0
    sr_c_scale_al = float(np.mean(g_scale_al) / sd_tot * ann_scale) if sd_tot > 1e-12 else 0.0
    sr_c_scale_ct = float(np.mean(g_scale_ct) / sd_tot * ann_scale) if sd_tot > 1e-12 else 0.0

    # Exact Euler variance shares (unready + static + dyn == 1.0!)
    var_tot = float(np.var(g_tot, ddof=1)) if len(g_tot) > 2 else 0.0
    if var_tot > 1e-18:
        vs_unready = float(np.cov(g_unready, g_tot, ddof=1)[0, 1] / var_tot)
        vs_stat = float(np.cov(g_stat, g_tot, ddof=1)[0, 1] / var_tot)
        vs_dyn = float(np.cov(g_dyn, g_tot, ddof=1)[0, 1] / var_tot)
        vs_scale = float(np.cov(g_scale, g_tot, ddof=1)[0, 1] / var_tot)
        vs_ortho = float(np.cov(g_ortho, g_tot, ddof=1)[0, 1] / var_tot)
    else:
        vs_unready = vs_stat = vs_dyn = vs_scale = vs_ortho = 0.0

    # Weight-space geometry diagnostics
    l2_tot = float(np.sum(wm * wm))
    l2_stat = float(np.sum(ws_m * ws_m))
    l2_dyn = float(np.sum(wd_m * wd_m))
    l2_scale = float(np.sum(wsc_m * wsc_m))
    l2_ortho = float(np.sum(wo_m * wo_m))
    l1_tot = float(np.sum(np.abs(wm)))
    l1_stat = float(np.sum(np.abs(ws_m)))
    l1_dyn = float(np.sum(np.abs(wd_m)))

    norm_w = np.sqrt(np.sum(wm * wm, axis=1))
    norm_ws = np.sqrt(np.sum(ws_m * ws_m, axis=1))
    cos_valid = (norm_w > 1e-12) & (norm_ws > 1e-12)
    cos_vals = np.sum(wm[cos_valid] * ws_m[cos_valid], axis=1) / (norm_w[cos_valid] * norm_ws[cos_valid])
    mean_cos = float(np.mean(cos_vals)) if len(cos_vals) > 0 else 0.0

    # Strictly causal scale-invariant Directional Dynamic Energy E_dir in [0, 1]
    dir_hl = float(cfg.halflife) if cfg.estimator != 'sma' else max(float(cfg.window) * 0.5, 1.0)
    dir_e_res = compute_directional_dynamic_energy_np(
        w,
        alive=al,
        halflife=dir_hl,
        lag=cfg.lag,
        min_dir_obs=max(int(cfg.min_obs), 2),
    )
    e_dir_m = dir_e_res['dir_dynamic_energy'][m]
    e_dir_ready_m = dir_e_res['ready_dir'][m]
    mean_e_dir = float(np.mean(e_dir_m[e_dir_ready_m])) if np.any(e_dir_ready_m) else 0.0
    p10_e_dir = float(np.percentile(e_dir_m[e_dir_ready_m], 10.0)) if np.any(e_dir_ready_m) else 0.0
    frac_dir_locked = float(np.mean(e_dir_m[e_dir_ready_m] < 0.10)) if np.any(e_dir_ready_m) else 0.0

    # Shapley-exact 1x & 2x Net-Return + Turnover-Cost Attribution on ready bars
    def _bar_cost_1x(w_mat: np.ndarray) -> np.ndarray:
        if len(w_mat) == 0:
            return np.zeros(0, dtype=np.float64)
        wp_mat = np.vstack([np.zeros((1, w_mat.shape[1]), dtype=np.float64), w_mat[:-1]])
        dw_mat = np.abs(w_mat - wp_mat)
        return float(fee_rate) * np.sum(dw_mat, axis=1) + float(impact_coef) * np.sum(sigm * (dw_mat ** 1.5), axis=1)

    wr_m = ws_m + wd_m
    c1_ready = _bar_cost_1x(wr_m)
    c1_stat = _bar_cost_1x(ws_m)
    c1_dyn = _bar_cost_1x(wd_m)
    # Exact 2-player Shapley cost split: phi_stat + phi_dyn == c1_ready identically!
    shap_c1_stat = 0.5 * (c1_stat + c1_ready - c1_dyn)
    shap_c1_dyn = 0.5 * (c1_dyn + c1_ready - c1_stat)
    cost_netting_1x = float(np.sum(c1_stat + c1_dyn - c1_ready))

    net1_ready = (g_stat + g_dyn) - c1_ready
    net1_stat = g_stat - shap_c1_stat
    net1_dyn = g_dyn - shap_c1_dyn
    net2_ready = (g_stat + g_dyn) - 2.0 * c1_ready
    net2_stat = g_stat - 2.0 * shap_c1_stat
    net2_dyn = g_dyn - 2.0 * shap_c1_dyn
    max_shap_net1_resid = float(np.max(np.abs(net1_ready - (net1_stat + net1_dyn)))) if len(net1_ready) > 0 else 0.0

    # Per-coin static bias & attribution breakdown
    per_coin: dict[str, dict[str, float]] = {}
    rho_m = bias.persistence_rho[m]
    ready_m = bias.ready_mask[m] & al[m]
    for j, sym in enumerate(syms):
        rj_mask = ready_m[:, j]
        c_tot_r = float(np.sum(wm[:, j] * eff_r[:, j]))
        c_stat_r = float(np.sum(ws_m[:, j] * eff_r[:, j]))
        c_dyn_r = float(np.sum(wd_m[:, j] * eff_r[:, j]))
        per_coin[sym] = {
            'mean_w': float(np.mean(wm[:, j])) if len(wm) > 0 else 0.0,
            'mean_abs_w': float(np.mean(np.abs(wm[:, j]))) if len(wm) > 0 else 0.0,
            'mean_persistence_rho': float(np.mean(rho_m[rj_mask, j])) if np.any(rj_mask) else 0.0,
            'cum_gross_ret': c_tot_r,
            'cum_static_ret': c_stat_r,
            'cum_dyn_ret': c_dyn_r,
            'static_ret_share_signed': _safe_signed_share(c_stat_r, c_tot_r),
        }

    top_static_coins = sorted(
        per_coin.items(),
        key=lambda kv: abs(kv[1]['cum_static_ret']),
        reverse=True,
    )[:5]

    return {
        'config': cfg.to_dict(),
        'n_eval_bars': int(np.sum(m)),
        'n_ready_bars': int(np.sum(np.any(ready_m, axis=1))),
        'identity_residuals': {
            'max_weight_resid_2way': max_weight_resid_2way,
            'max_weight_resid_3way': max_weight_resid_3way,
            'max_ret_resid_2way': max_ret_resid_2way,
            'max_ret_resid_3way': max_ret_resid_3way,
        },
        'return_decomposition': {
            'cum_total_ret': sum_tot,
            'cum_unready_ret': sum_unready,
            'cum_ready_total_ret': sum_ready_tot,
            'cum_static_ret': sum_stat,
            'cum_static_net_ret': sum_stat_net,
            'cum_static_xs_ret': sum_stat_xs,
            'cum_dyn_ret': sum_dyn,
            'cum_scale_ret': sum_scale,
            'cum_scale_aligned_ret': sum_scale_al,
            'cum_scale_contrarian_ret': sum_scale_ct,
            'cum_ortho_ret': sum_ortho,
            'unready_return_fraction_signed': _safe_signed_share(sum_unready, sum_tot),
            'static_return_fraction_signed': _safe_signed_share(sum_stat, sum_ready_tot),
            'static_net_return_fraction_signed': _safe_signed_share(sum_stat_net, sum_ready_tot),
            'static_xs_return_fraction_signed': _safe_signed_share(sum_stat_xs, sum_ready_tot),
            'dyn_return_fraction_signed': _safe_signed_share(sum_dyn, sum_ready_tot),
            'scale_return_fraction_signed': _safe_signed_share(sum_scale, sum_ready_tot),
            'ortho_return_fraction_signed': _safe_signed_share(sum_ortho, sum_ready_tot),
            'static_plus_aligned_scale_fraction_signed': _safe_signed_share(sum_stat + sum_scale_al, sum_ready_tot),
            'static_return_fraction_abs': abs_2way[0],
            'dyn_return_fraction_abs': abs_2way[1],
            'static_3way_fraction_abs': abs_3way[0],
            'scale_3way_fraction_abs': abs_3way[1],
            'ortho_3way_fraction_abs': abs_3way[2],
            'price_static_fraction_signed': _safe_signed_share(float(np.sum(p_stat)), float(np.sum(p_tot))),
            'price_dyn_fraction_signed': _safe_signed_share(float(np.sum(p_dyn)), float(np.sum(p_tot))),
            'funding_static_fraction_signed': _safe_signed_share(float(np.sum(f_stat)), float(np.sum(f_tot))),
            'funding_dyn_fraction_signed': _safe_signed_share(float(np.sum(f_dyn)), float(np.sum(f_tot))),
        },
        'sharpe_contribution': {
            'sr_0x_total': sr_tot_0x,
            'sr_contrib_unready': sr_c_unready,
            'sr_contrib_static': sr_c_stat,
            'sr_contrib_static_net': sr_c_stat_net,
            'sr_contrib_static_xs': sr_c_stat_xs,
            'sr_contrib_dyn': sr_c_dyn,
            'sr_contrib_scale': sr_c_scale,
            'sr_contrib_scale_aligned': sr_c_scale_al,
            'sr_contrib_scale_contrarian': sr_c_scale_ct,
            'sr_contrib_ortho': sr_c_ortho,
            'sr_contrib_static_plus_aligned_scale': sr_c_stat + sr_c_scale_al,
            'sr_contrib_pure_timing': sr_c_ortho + sr_c_scale_ct,
        },
        'variance_attribution': {
            'var_share_unready': vs_unready,
            'var_share_static': vs_stat,
            'var_share_dyn': vs_dyn,
            'var_share_scale': vs_scale,
            'var_share_ortho': vs_ortho,
        },
        'weight_geometry': {
            'static_l2_energy_share': float(l2_stat / max(l2_tot, 1e-18)) if l2_tot > 1e-18 else 0.0,
            'dyn_l2_energy_share': float(l2_dyn / max(l2_tot, 1e-18)) if l2_tot > 1e-18 else 0.0,
            'scale_l2_energy_share': float(l2_scale / max(l2_tot, 1e-18)) if l2_tot > 1e-18 else 0.0,
            'ortho_l2_energy_share': float(l2_ortho / max(l2_tot, 1e-18)) if l2_tot > 1e-18 else 0.0,
            'static_l1_exposure_ratio': float(l1_stat / max(l1_tot, 1e-18)) if l1_tot > 1e-18 else 0.0,
            'dyn_l1_exposure_ratio': float(l1_dyn / max(l1_tot, 1e-18)) if l1_tot > 1e-18 else 0.0,
            'mean_cosine_to_static': mean_cos,
            'mean_persistence_rho': float(np.mean(rho_m[ready_m])) if np.any(ready_m) else 0.0,
            'mean_dir_dynamic_energy': mean_e_dir,
            'p10_dir_dynamic_energy': p10_e_dir,
            'frac_bars_dir_locked_lt_0p10': frac_dir_locked,
        },
        'shapley_net_attribution': {
            'max_net1_identity_resid': max_shap_net1_resid,
            'cum_cost_1x_ready': float(np.sum(c1_ready)),
            'shapley_cost_1x_static': float(np.sum(shap_c1_stat)),
            'shapley_cost_1x_dyn': float(np.sum(shap_c1_dyn)),
            'cost_netting_benefit_1x': cost_netting_1x,
            'cum_net1_ready': float(np.sum(net1_ready)),
            'cum_net1_static': float(np.sum(net1_stat)),
            'cum_net1_dyn': float(np.sum(net1_dyn)),
            'net1_static_fraction_signed': _safe_signed_share(float(np.sum(net1_stat)), float(np.sum(net1_ready))),
            'net1_dyn_fraction_signed': _safe_signed_share(float(np.sum(net1_dyn)), float(np.sum(net1_ready))),
            'cum_net2_ready': float(np.sum(net2_ready)),
            'cum_net2_static': float(np.sum(net2_stat)),
            'cum_net2_dyn': float(np.sum(net2_dyn)),
            'net2_static_fraction_signed': _safe_signed_share(float(np.sum(net2_stat)), float(np.sum(net2_ready))),
            'net2_dyn_fraction_signed': _safe_signed_share(float(np.sum(net2_dyn)), float(np.sum(net2_ready))),
        },
        'standalone_components': {
            'total': _standalone_portfolio_stats(wm, rm, fm, sigm, fee_rate=fee_rate, impact_coef=impact_coef, bars_per_year=bars_per_year),
            'static': _standalone_portfolio_stats(ws_m, rm, fm, sigm, fee_rate=fee_rate, impact_coef=impact_coef, bars_per_year=bars_per_year),
            'dyn': _standalone_portfolio_stats(wd_m, rm, fm, sigm, fee_rate=fee_rate, impact_coef=impact_coef, bars_per_year=bars_per_year),
            'scale': _standalone_portfolio_stats(wsc_m, rm, fm, sigm, fee_rate=fee_rate, impact_coef=impact_coef, bars_per_year=bars_per_year),
            'ortho': _standalone_portfolio_stats(wo_m, rm, fm, sigm, fee_rate=fee_rate, impact_coef=impact_coef, bars_per_year=bars_per_year),
        },
        'c0_audit': check_c0_compliance_np(
            wm,
            alive=al[m],
            max_coin=cfg.max_coin,
            max_net=0.0 if cfg.exact_zero_center else cfg.max_net,
            max_gross=cfg.max_gross,
        ),
        'top_static_bias_coins': [
            {'symbol': sym, **vals} for sym, vals in top_static_coins
        ],
        'per_coin': per_coin,
    }


def audit_risk_layer_inflation_np(
    W_base: np.ndarray,
    W_risk: np.ndarray,
    ret: np.ndarray,
    *,
    funding: np.ndarray | None = None,
    vol_ref: np.ndarray | None = None,
    alive: np.ndarray | None = None,
    symbols: list[str] | None = None,
    cfg: StaticBiasConfig | None = None,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
    bars_per_year: int = BARS_PER_YEAR_4H,
    eval_mask: np.ndarray | None = None,
    inflation_share_threshold: float = 0.50,
) -> dict[str, Any]:
    """Diagnose whether a risk layer (`W_base -> W_risk`) artificially inflates Sharpe on static coin drift.

    Also evaluates the Causal Static-Scaling Placebo: applies `W_risk`'s implied gross multiplier
    `m_t = ||W_risk[t]||_1 / ||W_base[t]||_1` to `W_base_static[t]` alone to quantify how much
    Sharpe can be manufactured by risk-scaling pure static coin drift.
    """
    cfg = cfg or StaticBiasConfig()
    cfg.validate()

    base_audit = audit_static_vs_dynamic_np(
        W_base, ret, funding=funding, vol_ref=vol_ref, alive=alive,
        symbols=symbols, cfg=cfg, fee_rate=fee_rate, impact_coef=impact_coef,
        bars_per_year=bars_per_year, eval_mask=eval_mask,
    )
    risk_audit = audit_static_vs_dynamic_np(
        W_risk, ret, funding=funding, vol_ref=vol_ref, alive=alive,
        symbols=symbols, cfg=cfg, fee_rate=fee_rate, impact_coef=impact_coef,
        bars_per_year=bars_per_year, eval_mask=eval_mask,
    )

    wb = np.asarray(W_base, dtype=np.float64)
    wr = np.asarray(W_risk, dtype=np.float64)
    r = np.asarray(ret, dtype=np.float64)
    f = np.zeros_like(wb) if funding is None else np.asarray(funding, dtype=np.float64)
    sig = np.full_like(wb, 0.02) if vol_ref is None else np.asarray(vol_ref, dtype=np.float64)
    al = np.ones_like(wb, dtype=bool) if alive is None else np.asarray(alive, dtype=bool)

    bias_b = estimate_causal_static_bias_np(np.where(al, wb, 0.0), alive=al, cfg=cfg)
    g_b = np.sum(np.abs(np.where(al, wb, 0.0)), axis=1, keepdims=True)
    g_r = np.sum(np.abs(np.where(al, wr, 0.0)), axis=1, keepdims=True)
    m_risk = np.where(g_b > 1e-12, g_r / np.where(g_b > 1e-12, g_b, 1.0), 0.0)
    w_placebo_static_unscaled = bias_b.w_static
    w_placebo_static_risk_scaled = bias_b.w_static * m_risk

    m_eval = bias_b.active_bar if eval_mask is None else np.asarray(eval_mask, dtype=bool)
    placebo_unscaled = _standalone_portfolio_stats(
        w_placebo_static_unscaled[m_eval], r[m_eval], f[m_eval], sig[m_eval],
        fee_rate=fee_rate, impact_coef=impact_coef, bars_per_year=bars_per_year,
    )
    placebo_risk_scaled = _standalone_portfolio_stats(
        w_placebo_static_risk_scaled[m_eval], r[m_eval], f[m_eval], sig[m_eval],
        fee_rate=fee_rate, impact_coef=impact_coef, bars_per_year=bars_per_year,
    )

    sb = base_audit['sharpe_contribution']
    sr = risk_audit['sharpe_contribution']
    delta_sr_0x = float(sr['sr_0x_total'] - sb['sr_0x_total'])
    delta_sr_1x = float(
        risk_audit['standalone_components']['total']['sr_1x']
        - base_audit['standalone_components']['total']['sr_1x']
    )
    delta_static = float(sr['sr_contrib_static'] - sb['sr_contrib_static'])
    delta_scale_al = float(sr['sr_contrib_scale_aligned'] - sb['sr_contrib_scale_aligned'])
    delta_static_bundle = float(sr['sr_contrib_static_plus_aligned_scale'] - sb['sr_contrib_static_plus_aligned_scale'])
    delta_pure_timing = float(sr['sr_contrib_pure_timing'] - sb['sr_contrib_pure_timing'])

    static_inflation_share = (
        float(delta_static_bundle / delta_sr_0x) if delta_sr_0x > 1e-6 else 0.0
    )
    placebo_sr_lift_0x = float(placebo_risk_scaled['sr_0x'] - placebo_unscaled['sr_0x'])
    placebo_sr_lift_1x = float(placebo_risk_scaled['sr_1x'] - placebo_unscaled['sr_1x'])

    # Flag if risk layer boosted total 0x Sharpe primarily via static drift + aligned scaling
    inflation_flag = bool(
        (delta_sr_0x > 0.05)
        and (static_inflation_share > float(inflation_share_threshold))
        and (delta_pure_timing <= 0.5 * delta_static_bundle)
    )

    return {
        'delta_sr_0x': delta_sr_0x,
        'delta_sr_1x': delta_sr_1x,
        'delta_sr_contrib_static': delta_static,
        'delta_sr_contrib_scale_aligned': delta_scale_al,
        'delta_sr_contrib_static_plus_aligned_scale': delta_static_bundle,
        'delta_sr_contrib_pure_timing': delta_pure_timing,
        'static_plus_aligned_scale_inflation_share': static_inflation_share,
        'placebo_static_unscaled_sr_0x': placebo_unscaled['sr_0x'],
        'placebo_static_risk_scaled_sr_0x': placebo_risk_scaled['sr_0x'],
        'placebo_static_sr_lift_0x': placebo_sr_lift_0x,
        'placebo_static_sr_lift_1x': placebo_sr_lift_1x,
        'static_drift_inflation_flag': inflation_flag,
        'base_summary': {
            'sr_0x': sb['sr_0x_total'],
            'sr_1x': base_audit['standalone_components']['total']['sr_1x'],
            'static_ret_frac_signed': base_audit['return_decomposition']['static_return_fraction_signed'],
            'ortho_ret_frac_signed': base_audit['return_decomposition']['ortho_return_fraction_signed'],
            'mean_persistence_rho': base_audit['weight_geometry']['mean_persistence_rho'],
        },
        'risk_summary': {
            'sr_0x': sr['sr_0x_total'],
            'sr_1x': risk_audit['standalone_components']['total']['sr_1x'],
            'static_ret_frac_signed': risk_audit['return_decomposition']['static_return_fraction_signed'],
            'ortho_ret_frac_signed': risk_audit['return_decomposition']['ortho_return_fraction_signed'],
            'mean_persistence_rho': risk_audit['weight_geometry']['mean_persistence_rho'],
            'mean_dir_dynamic_energy': risk_audit['weight_geometry']['mean_dir_dynamic_energy'],
        },
    }


def audit_multi_horizon_spectrum_np(
    W_exec: np.ndarray,
    ret: np.ndarray,
    *,
    funding: np.ndarray | None = None,
    vol_ref: np.ndarray | None = None,
    alive: np.ndarray | None = None,
    halflives: tuple[float, ...] = (24.0, 42.0, 84.0, 126.0, 252.0, 504.0),
    lag: int = 1,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
    bars_per_year: int = BARS_PER_YEAR_4H,
    eval_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Compute static-vs-dynamic decay curve across a spectrum of causal EWMA halflives.

    Distinguishes short-horizon trend persistence (fast decay as halflife grows) from
    chronic secular coin drift (flat / stubborn static share even at H=252..504 bars).
    """
    rows: list[dict[str, Any]] = []
    for hl in halflives:
        cfg = StaticBiasConfig(estimator='ewma', halflife=float(hl), lag=int(lag), min_obs=1)
        aud = audit_static_vs_dynamic_np(
            W_exec,
            ret,
            funding=funding,
            vol_ref=vol_ref,
            alive=alive,
            cfg=cfg,
            fee_rate=fee_rate,
            impact_coef=impact_coef,
            bars_per_year=bars_per_year,
            eval_mask=eval_mask,
        )
        rows.append({
            'halflife_bars': float(hl),
            'halflife_days_4h': round(float(hl) / 6.0, 2),
            'static_ret_frac_signed': aud['return_decomposition']['static_return_fraction_signed'],
            'ortho_ret_frac_signed': aud['return_decomposition']['ortho_return_fraction_signed'],
            'net1_static_frac_signed': aud['shapley_net_attribution']['net1_static_fraction_signed'],
            'sr_contrib_static': aud['sharpe_contribution']['sr_contrib_static'],
            'sr_contrib_pure_timing': aud['sharpe_contribution']['sr_contrib_pure_timing'],
            'static_l2_energy_share': aud['weight_geometry']['static_l2_energy_share'],
            'mean_persistence_rho': aud['weight_geometry']['mean_persistence_rho'],
            'mean_dir_dynamic_energy': aud['weight_geometry']['mean_dir_dynamic_energy'],
        })
    return rows


# ---------------------------------------------------------------------------
# Colab CPU Benchmark Runner (Dispatched by Opt-16 on Colab — NEVER run on Mac!)
# ---------------------------------------------------------------------------

def _load_weight_matrix_from_npz(npz_path: Path, expected_T: int, expected_N: int) -> np.ndarray:
    """Load `[T, N]` weight matrix from standard opt_lab candidate `.npz` artifact."""
    with np.load(npz_path, allow_pickle=False) as z:
        for key in ('weights_4h', 'weights', 'W', 'w_oos', 'w'):
            if key in z:
                arr = np.asarray(z[key], dtype=np.float64)
                if arr.shape == (expected_T, expected_N):
                    return arr
        # Fallback: first 2D array with matching shape
        for key in z.files:
            arr = np.asarray(z[key])
            if arr.ndim == 2 and arr.shape == (expected_T, expected_N):
                return arr.astype(np.float64)
        raise KeyError(f'No weight array of shape {(expected_T, expected_N)} found in {npz_path}; keys={z.files}')


def run_colab_bench_from_spec(
    spec_path: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the historical Colab CPU benchmark defined in `colab_bench_spec.json`.

    Designed to be called by `Opt-16` on Colab CPU. Evaluates:
      1. Exact causal static-vs-dynamic audit across frozen `<= 2026-09-01` candidate matrices
      2. Risk-layer static-drift Sharpe inflation diagnostics on `(Unscaled -> Risk-Layered)` pairs
      3. Shrinkage layer grid across `(mode, halflife, shrink_strength, lag, exact_zero_center)`
         scored with canonical `eval_crypto_weight_matrix` (0x/1x/2x/3x, BE, Ret, MDD, Calmar,
         TO/yr, exTRX, XRP, Bear, JulAug, PosC, MaxNet) + post-shrinkage static audit.
    """
    import pandas as pd
    from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
    from roles.rsi_20261115.rl_crypto_next.core_env import (
        eval_crypto_weight_matrix,
        load_crypto_bundle,
    )

    spec_p = Path(spec_path).resolve()
    spec = json.loads(spec_p.read_text(encoding='utf-8'))
    repo_root = Path(spec.get('repo_root_relative_to_spec', '../../../../..'))
    base_dir = (spec_p.parent / repo_root).resolve()

    bundle_rel = spec['bundle']['cache_relpath']
    bundle_path = (base_dir / bundle_rel) if not Path(bundle_rel).is_absolute() else Path(bundle_rel)
    if not bundle_path.is_file():
        bundle_path = BUNDLE_CACHE_DIR / Path(bundle_rel).name
    bundle = load_crypto_bundle(cache_path=bundle_path)
    T, N = bundle.ret1.shape

    oos_start = str(spec['bundle'].get('oos_start', '2024-01-01'))
    oos_end = str(spec['bundle'].get('oos_end', '2026-09-01'))
    ts = bundle.timestamps
    oix = np.flatnonzero((ts >= pd.Timestamp(oos_start)) & (ts < pd.Timestamp(oos_end)))
    prev_idx = np.maximum(oix - 1, 0)
    oos_bar_mask = np.asarray((ts >= pd.Timestamp(oos_start)) & (ts < pd.Timestamp(oos_end)), dtype=bool)

    def _exec_slice(w_full: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        we = np.asarray(w_full[prev_idx], dtype=np.float64)
        if oix[0] == 0:
            we[0] = 0.0
        return (
            we,
            np.asarray(bundle.ret1[oix], dtype=np.float64),
            np.asarray(bundle.funding[oix], dtype=np.float64),
            np.asarray(bundle.vol_ref[prev_idx], dtype=np.float64),
            np.asarray(bundle.alive[prev_idx], dtype=bool),
        )

    loaded_weights: dict[str, np.ndarray] = {}
    missing_artifacts: list[str] = []
    for item in spec.get('candidates', []):
        cand_path = (base_dir / item['relpath']).resolve()
        if not cand_path.is_file():
            missing_artifacts.append(item['id'])
            continue
        loaded_weights[item['id']] = _load_weight_matrix_from_npz(cand_path, T, N)

    # 1. Baseline causal static-vs-dynamic audit across multiple horizons + 6 subperiods + spectrum
    ts_oos = ts[oix]
    subperiods_spec = [
        ('24H1', '2024-01-01', '2024-07-01'),
        ('24H2', '2024-07-01', '2025-01-01'),
        ('25H1', '2025-01-01', '2025-07-01'),
        ('25H2', '2025-07-01', '2026-01-01'),
        ('26H1', '2026-01-01', '2026-07-01'),
        ('26JulAug', '2026-07-01', '2026-09-01'),
        ('Bear_25Sep_26Sep', '2025-09-01', '2026-09-01'),
    ]
    spectrum_hls = tuple(float(h) for h in spec.get('spectrum_halflives', [24.0, 42.0, 84.0, 126.0, 252.0, 504.0]))
    audit_ref_cfg = StaticBiasConfig(**spec.get('post_shrink_audit_cfg', {'estimator': 'ewma', 'halflife': 126.0, 'lag': 1}))

    audit_results: dict[str, Any] = {}
    for cid, w_full in loaded_weights.items():
        we, r_o, f_o, sig_o, al_o = _exec_slice(w_full)
        sub_audits: dict[str, Any] = {}
        for sp_name, s0, s1 in subperiods_spec:
            sp_m = np.asarray((ts_oos >= pd.Timestamp(s0)) & (ts_oos < pd.Timestamp(s1)), dtype=bool)
            if np.any(sp_m):
                sa = audit_static_vs_dynamic_np(
                    we, r_o, funding=f_o, vol_ref=sig_o, alive=al_o,
                    symbols=bundle.symbols, cfg=audit_ref_cfg, eval_mask=sp_m,
                )
                sub_audits[sp_name] = {
                    'static_ret_frac_signed': sa['return_decomposition']['static_return_fraction_signed'],
                    'ortho_ret_frac_signed': sa['return_decomposition']['ortho_return_fraction_signed'],
                    'net1_static_frac_signed': sa['shapley_net_attribution']['net1_static_fraction_signed'],
                    'sr_0x': sa['sharpe_contribution']['sr_0x_total'],
                    'sr_contrib_static': sa['sharpe_contribution']['sr_contrib_static'],
                    'sr_contrib_pure_timing': sa['sharpe_contribution']['sr_contrib_pure_timing'],
                    'mean_dir_dynamic_energy': sa['weight_geometry']['mean_dir_dynamic_energy'],
                }
        audit_results[cid] = {
            'canonical_eval': eval_crypto_weight_matrix(bundle, w_full, start=oos_start, end=oos_end),
            'by_audit_cfg': {},
            'subperiods_static_audit': sub_audits,
            'horizon_spectrum': audit_multi_horizon_spectrum_np(
                we, r_o, funding=f_o, vol_ref=sig_o, alive=al_o, halflives=spectrum_hls, lag=1,
            ),
        }
        for acfg_dict in spec.get('audit_configs', []):
            acfg = StaticBiasConfig(**acfg_dict['params'])
            audit_results[cid]['by_audit_cfg'][acfg_dict['name']] = audit_static_vs_dynamic_np(
                we, r_o, funding=f_o, vol_ref=sig_o, alive=al_o,
                symbols=bundle.symbols, cfg=acfg,
            )

    # 2. Risk-layer static-drift Sharpe inflation pairs
    pair_results: dict[str, Any] = {}
    for pair in spec.get('risk_layer_pairs', []):
        b_id, r_id = pair['base_id'], pair['risk_id']
        if b_id not in loaded_weights or r_id not in loaded_weights:
            continue
        wb, r_o, f_o, sig_o, al_o = _exec_slice(loaded_weights[b_id])
        wr, _, _, _, _ = _exec_slice(loaded_weights[r_id])
        pair_results[pair['pair_id']] = {}
        for acfg_dict in spec.get('audit_configs', []):
            acfg = StaticBiasConfig(**acfg_dict['params'])
            pair_results[pair['pair_id']][acfg_dict['name']] = audit_risk_layer_inflation_np(
                wb, wr, r_o, funding=f_o, vol_ref=sig_o, alive=al_o,
                symbols=bundle.symbols, cfg=acfg,
            )

    # 3. Shrinkage layer ablation grid on target candidates
    shrink_results: list[dict[str, Any]] = []
    for cid in spec.get('shrinkage_targets', []):
        if cid not in loaded_weights:
            continue
        w_full = loaded_weights[cid]
        for g_item in spec.get('shrinkage_grid', []):
            scfg = StaticBiasConfig(**g_item['params'])
            w_shrunk_full, s_diag = apply_causal_static_shrinkage_np(
                w_full,
                alive=bundle.alive,
                active_mask=oos_bar_mask,
                cfg=scfg,
            )
            ev = eval_crypto_weight_matrix(bundle, w_shrunk_full, start=oos_start, end=oos_end)
            we_s, r_o, f_o, sig_o, al_o = _exec_slice(w_shrunk_full)
            post_aud = audit_static_vs_dynamic_np(
                we_s, r_o, funding=f_o, vol_ref=sig_o, alive=al_o,
                symbols=bundle.symbols, cfg=audit_ref_cfg,
            )
            shrink_results.append({
                'candidate_id': cid,
                'grid_name': g_item['name'],
                'params': scfg.to_dict(),
                'canonical_eval': ev,
                'shrinkage_diag': {
                    'lambda_eff_mean': s_diag['lambda_eff_mean'],
                    'mean_persistence_rho_in': s_diag['mean_persistence_rho'],
                    'gross_retention_ratio': s_diag['gross_retention_ratio'],
                    'c0_audit': s_diag['c0_audit'],
                },
                'post_shrink_static_audit': {
                    'static_ret_frac_signed': post_aud['return_decomposition']['static_return_fraction_signed'],
                    'ortho_ret_frac_signed': post_aud['return_decomposition']['ortho_return_fraction_signed'],
                    'static_l2_energy_share': post_aud['weight_geometry']['static_l2_energy_share'],
                    'mean_persistence_rho_out': post_aud['weight_geometry']['mean_persistence_rho'],
                    'sr_contrib_static': post_aud['sharpe_contribution']['sr_contrib_static'],
                    'sr_contrib_pure_timing': post_aud['sharpe_contribution']['sr_contrib_pure_timing'],
                },
            })

    # 4. Shielded risk-layer placement comparison (pre vs post vs sandwich + E_dir gate) on risk pairs
    shield_pair_results: dict[str, Any] = {}
    for pair in spec.get('risk_layer_pairs', []):
        b_id, r_id = pair['base_id'], pair['risk_id']
        if b_id not in loaded_weights or r_id not in loaded_weights:
            continue
        wb_full = loaded_weights[b_id]
        wr_full = loaded_weights[r_id]
        gb = np.sum(np.abs(np.where(bundle.alive, wb_full, 0.0)), axis=1, keepdims=True)
        gr = np.sum(np.abs(np.where(bundle.alive, wr_full, 0.0)), axis=1, keepdims=True)
        m_emp = np.where(gb > 1e-12, gr / np.where(gb > 1e-12, gb, 1.0), 0.0)
        emp_risk_fn = lambda w, m=m_emp: w * m

        per_place: dict[str, Any] = {}
        for pl in ('pre', 'post', 'sandwich'):
            scfg = StaticDriftShieldConfig(
                placement=pl,
                pre_cfg=StaticBiasConfig(estimator='ewma', halflife=126.0, lag=1, shrink_strength=0.50, mode='coin_aligned_cap', apply_c0=True),
                post_cfg=StaticBiasConfig(estimator='ewma', halflife=126.0, lag=1, shrink_strength=0.35, mode='orthogonal_aligned', apply_c0=True),
                use_dir_energy_gate=True,
                dir_halflife=126.0,
                dir_lag=1,
                e_floor=0.05,
                e_knee=0.35,
                cold_start_gate=0.0,
            )
            w_sh_full, s_diag = shield_risk_layer_np(
                wb_full, emp_risk_fn, alive=bundle.alive, active_mask=oos_bar_mask, shield_cfg=scfg
            )
            ev_sh = eval_crypto_weight_matrix(bundle, w_sh_full, start=oos_start, end=oos_end)
            we_sh, r_o, f_o, sig_o, al_o = _exec_slice(w_sh_full)
            aud_sh = audit_static_vs_dynamic_np(
                we_sh, r_o, funding=f_o, vol_ref=sig_o, alive=al_o, symbols=bundle.symbols, cfg=audit_ref_cfg
            )
            per_place[pl] = {
                'canonical_eval': ev_sh,
                'mean_dir_dynamic_energy': s_diag['mean_dir_dynamic_energy'],
                'mean_dir_gate': s_diag['mean_dir_gate'],
                'c0_audit': s_diag['c0_audit'],
                'post_static_ret_frac_signed': aud_sh['return_decomposition']['static_return_fraction_signed'],
                'post_sr_contrib_pure_timing': aud_sh['sharpe_contribution']['sr_contrib_pure_timing'],
            }
        shield_pair_results[pair['pair_id']] = per_place

    report = {
        'spec_id': spec.get('spec_id', 'agent15_static_bias_bench'),
        'bundle_sha256': bundle.data_sha256,
        'oos_window': [oos_start, oos_end],
        'missing_artifacts': missing_artifacts,
        'baseline_audits': audit_results,
        'risk_layer_inflation_pairs': pair_results,
        'shrinkage_ablation_grid': shrink_results,
        'shielded_risk_placement_ablation': shield_pair_results,
    }
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def _cli_main(argv: list[str] | None = None) -> int:
    """Colab CPU CLI entrypoint dispatched by Opt-16 (`python3 -m ... --spec ... --output ...`)."""
    import argparse
    import os

    parser = argparse.ArgumentParser(
        description='Opt-15 Colab CPU Benchmark Runner (Static-Coin-Bias Neutralizer)'
    )
    parser.add_argument('--spec', required=True, help='Path to colab_bench_spec.json')
    parser.add_argument('--output', default=None, help='Path to write JSON benchmark report')
    parser.add_argument(
        '--allow-non-colab',
        action='store_true',
        help='Override OPTLAB_REMOTE_COLAB guard (do NOT pass on Mac!).',
    )
    args = parser.parse_args(argv)
    if os.environ.get('OPTLAB_REMOTE_COLAB') != '1' and not args.allow_non_colab:
        raise RuntimeError(
            'Refusing to run historical bundle benchmark outside Colab (OPTLAB_REMOTE_COLAB!=1). '
            'Dispatch via Opt-16 on Colab CPU.'
        )
    report = run_colab_bench_from_spec(args.spec, output_path=args.output)
    print(
        json.dumps({
            'spec_id': report['spec_id'],
            'bundle_sha256': report['bundle_sha256'],
            'n_baseline_audits': len(report['baseline_audits']),
            'n_risk_pairs': len(report['risk_layer_inflation_pairs']),
            'n_shrinkage_runs': len(report['shrinkage_ablation_grid']),
            'missing_artifacts': report['missing_artifacts'],
        }),
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(_cli_main())

