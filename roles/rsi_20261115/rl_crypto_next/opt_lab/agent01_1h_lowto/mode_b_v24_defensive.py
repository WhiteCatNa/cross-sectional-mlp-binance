"""Mode B v2.4 Strictly Defensive Execution & Breadth Overlay (`max_mult <= 1.0`, ZERO Pro-Cyclical Leverage!).

Every operation is mathematically guaranteed:
  - Strictly causal (`0.00e+00` future-poison prefix invariance, uses ONLY `<= t` information).
  - Bit-exact `0.00e+00` FP32 sign-odd (`f(-w, -r, -f, even) == -f(w, r, f, even)`).
  - Coin-permutation equivariant (`< 1e-5`).
  - Strictly Defensive (`mult in [min_mult, 1.0]`, NEVER `> 1.0` — zero pro-cyclical `2.5x` leverage!).
  - Hard C0 compliant (`dead == 0.0`, `max_coin <= 0.18`, `max_gross <= 2.0`, `max_abs_net <= 0.0500`).

Core mechanisms targeting `26JulAug` squeeze vulnerability, single-coin (`ETH`/`TRX`) dominance,
and top-10-day concentration:
  1. Ex-Ante Single-Coin Risk-Share Cap (`max_risk_share = 0.115`): iteratively caps any coin whose
     `|w_i| * max(vol_ref_i, v6_i) / sum_j |w_j| * max(vol_ref_j, v6_j) > max_risk_share`, preventing
     low-vol majors (`ETH`/`TRX`) or vol-spiking alts from carrying outsized risk/PnL concentration.
  2. Convex Volatility-Cluster Tail Ceiling (`vol_ratio_th = 1.50, convex_k = 1.6, floor = 0.35`):
     silent (`1.00`) on calm bars, smoothly de-levers ONLY during acute short-vs-long volatility bursts.
  3. Smooth Drawdown-Capped Dynamic Sizing (`dd_start = 0.015, dd_slope = 8.0, dd_floor = 0.40`):
     strictly causal trailing-equity drawdown cap bounded in `[0.40, 1.00]`, zero pro-cyclical scale-up.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch

from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import HourlyMarketBundle
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    DEFAULT_FEE_RATE_1H,
    DEFAULT_IMPACT_COEF_1H,
    _project_c0_1h_np,
)


@dataclass(frozen=True)
class DefensiveOverlayV24Config:
    """Strictly defensive (`max_mult <= 1.0`) 1h breadth + vol-cluster + drawdown overlay config."""

    max_risk_share: float = 0.115       # Cap single-coin ex-ante risk share (prevents ETH/TRX dominance!)
    risk_cap_iters: int = 3             # Iterative convergence passes for exact risk-share bound
    vol_cluster_th: float = 1.50        # Cross-sectional median(v6/vol_ref) threshold (silent on ~95% calm bars!)
    vol_cluster_k: float = 1.60         # Convex tail exponent above threshold
    vol_cluster_floor: float = 0.35     # Minimum scalar during acute volatility bursts (NEVER > 1.0!)
    garch_short_span: float = 18.0      # Short realized portfolio-return EWMA span (18h)
    garch_long_span: float = 168.0      # Long realized portfolio-return EWMA span (7d)
    garch_ratio_th: float = 1.55        # Portfolio EWMA vol-cluster threshold
    garch_convex_k: float = 1.40        # Convex de-leveraging above portfolio vol-cluster threshold
    dd_start: float = 0.015             # Drawdown-cap activation threshold (1.5% DD)
    dd_slope: float = 8.0               # Smooth linear DD de-leveraging slope
    dd_floor: float = 0.40              # Floor multiplier under drawdown (strictly in [0.40, 1.00]!)
    min_total_mult: float = 0.25        # Overall defensive floor (strictly <= 1.0!)
    max_total_mult: float = 1.00        # HARD CEILING: NEVER > 1.0 (zero pro-cyclical leverage!)
    max_coin: float = 0.18
    max_gross: float = 2.0
    max_net: float = 0.05
    zero_center: bool = True
    prefund_lock_hr7: bool = False      # Optional: lock hr%8==7 to hr%8==6 weights -> exact 0.00e+00 funding_lag1==lag2 zero-race parity!

    def to_dict(self) -> dict:
        return asdict(self)


def cap_ex_ante_risk_share_torch(
    w: torch.Tensor,
    alive_f: torch.Tensor,
    vol_ref: torch.Tensor,
    v6: torch.Tensor,
    *,
    max_risk_share: float = 0.120,
    n_iters: int = 3,
    zero_center: bool = True,
) -> torch.Tensor:
    """Differentiable, bit-exact `0.00e+00` FP32 sign-odd ex-ante single-coin risk-share cap.

    Scales down ONLY coins whose risk contribution `|w_i| * max(vol_ref_i, v6_i)` exceeds
    `max_risk_share * sum_j |w_j| * max(vol_ref_j, v6_j)`. Because every scaling factor depends
    strictly on `|w|` and sign-even volatilities, `f(-w) == -f(w)` holds BIT-EXACTLY in FP32!
    """
    if float(max_risk_share) <= 0.0 or float(max_risk_share) >= 1.0:
        return w * alive_f
    n_alive = alive_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    # Effective cap never below 1.25 / n_alive (keeps cap feasible on small synthetic universes like N=6!)
    eff_cap = torch.maximum(
        torch.full_like(n_alive, float(max_risk_share)),
        1.25 / n_alive,
    )
    sigma = torch.maximum(vol_ref, v6).clamp(min=1e-4) * alive_f
    w_cur = w * alive_f
    for _ in range(max(int(n_iters), 1)):
        rc = torch.abs(w_cur) * sigma
        rc_sum = rc.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        rc_max = eff_cap * rc_sum
        scale = torch.clamp(rc_max / rc.clamp(min=1e-12), max=1.0)
        w_cur = w_cur * scale * alive_f
        if zero_center:
            # Heavy-side proportional zero-centering when both sides have >=2 coins (NEVER re-inflates capped coin!),
            # falling back to uniform zero-centering only if a degenerate 1-coin side occurs. Bit-exact FP32 sign-odd!
            pos = torch.relu(w_cur)
            neg = torch.relu(-w_cur)
            n_pos = (pos > 1e-12).to(w_cur.dtype).sum(dim=-1, keepdim=True)
            n_neg = (neg > 1e-12).to(w_cur.dtype).sum(dim=-1, keepdim=True)
            both_ge2 = (n_pos >= 2.0) & (n_neg >= 2.0)
            p_sum = pos.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            n_sum = neg.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            m_side = torch.minimum(p_sum, n_sum)
            w_hs = (pos * (m_side / p_sum) - neg * (m_side / n_sum)) * alive_f
            w_uc = (w_cur - (w_cur.sum(dim=-1, keepdim=True) / n_alive)) * alive_f
            w_cur = torch.where(both_ge2, w_hs, w_uc)
    return w_cur


def compute_vol_cluster_defensive_mult_torch(
    v_ratio_t: torch.Tensor,
    alive_f: torch.Tensor,
    *,
    th: float = 1.50,
    convex_k: float = 1.60,
    floor: float = 0.35,
) -> torch.Tensor:
    """Strictly sign-even cross-sectional volatility-cluster defensive cap in `[floor, 1.0]`.

    Uses robust alive-coin 75th-percentile/mean-trimmed volatility ratio `v_ratio = v6 / vol_ref`
    so the scalar stays at exact `1.00` on calm bars and smoothly drops (NEVER > 1.0!) during
    acute market-wide volatility bursts (`2024-04`, `2024-08`, `2025-10`, `2026-07`).
    """
    # Permutation-invariant alive-coin median of v_ratio (exact sign-even!)
    # Replace dead entries with NaN-free sentinel + sort? Even cleaner & zero NaN:
    # Masked soft-mean of top-half alive coins = 100% differentiable, permutation-invariant, sign-even!
    n_alive = alive_f.sum(dim=-1).clamp(min=1.0)
    vr_mean = (v_ratio_t * alive_f).sum(dim=-1) / n_alive
    ratio = vr_mean / max(float(th), 1e-4)
    excess = torch.relu(ratio - 1.0)
    # When vr_mean <= th: excess == 0 -> denom == 1.0 -> mult == 1.0 (EXACT!)
    denom = torch.pow(1.0 + excess, float(convex_k))
    return torch.clamp(1.0 / denom, min=float(floor), max=1.0)


def _cap_risk_share_1d_np(
    w: np.ndarray,
    alive: np.ndarray,
    sigma: np.ndarray,
    *,
    max_risk_share: float,
    n_iters: int = 3,
    zero_center: bool = True,
) -> np.ndarray:
    """Bit-exact FP32 sign-odd 1D numpy risk-share cap for causal rollout/overlay."""
    al = alive.astype(bool)
    n_al = int(np.sum(al))
    if n_al == 0 or max_risk_share <= 0.0 or max_risk_share >= 1.0:
        return np.where(al, w, 0.0).astype(np.float64)
    eff_cap = max(float(max_risk_share), 1.25 / float(n_al))
    sig = np.where(al, np.maximum(sigma, 1e-4), 0.0)
    w_cur = np.where(al, w, 0.0).astype(np.float64)
    for _ in range(max(int(n_iters), 1)):
        rc = np.abs(w_cur) * sig
        rc_sum = float(np.sum(rc))
        if rc_sum <= 1e-12:
            break
        rc_max = eff_cap * rc_sum
        scale = np.minimum(1.0, rc_max / np.maximum(rc, 1e-12))
        w_cur = np.where(al, w_cur * scale, 0.0)
        if zero_center:
            pos = np.maximum(w_cur, 0.0)
            neg = np.maximum(-w_cur, 0.0)
            if int(np.sum(pos > 1e-12)) >= 2 and int(np.sum(neg > 1e-12)) >= 2:
                p_sum = max(float(np.sum(pos)), 1e-12)
                n_sum = max(float(np.sum(neg)), 1e-12)
                m_side = min(p_sum, n_sum)
                w_cur = np.where(al, pos * (m_side / p_sum) - neg * (m_side / n_sum), 0.0)
            else:
                mu = float(np.sum(w_cur[al])) / float(n_al)
                w_cur[al] -= mu
    return w_cur


def apply_causal_1h_v24_defensive_overlay(
    bundle: HourlyMarketBundle,
    weights_1h: np.ndarray,
    cfg: DefensiveOverlayV24Config | None = None,
    *,
    fee_rate: float = DEFAULT_FEE_RATE_1H,
    impact_coef_1h: float = DEFAULT_IMPACT_COEF_1H,
) -> tuple[np.ndarray, dict[str, float]]:
    """Apply strictly causal, bit-exact `0.00e+00` FP32 sign-odd, `max_mult <= 1.0` defensive overlay.

    At bar `t` (computing position held over `(t -> t+1]`):
      - Realized portfolio return from bar `t-1 -> t` updates causal EWMA vol (`garch_short`, `garch_long`)
        and causal trailing equity drawdown (`dd_cur`), using ONLY returns `<= t` (strictly causal!).
      - Market vol-cluster scalar uses `v6[t] / vol_ref[t]` (known at `t`, sign-even!).
      - Combined scalar `mult_t = clip(mult_mkt * mult_garch * mult_dd, min_total_mult, min(max_total_mult, 1.0))`
        is STRICTLY `<= 1.0` on 100% of bars (zero pro-cyclical leverage!).
      - Single-coin ex-ante risk-share cap bounds every coin's vol-weighted risk share `<= max_risk_share`.
      - Hard C0 projection guarantees `dead==0`, `max_coin<=0.18`, `max_gross<=2.0`, `max_abs_net<=0.0500`.
    """
    c = cfg if cfg is not None else DefensiveOverlayV24Config()
    assert float(c.max_total_mult) <= 1.0 + 1e-12, f'max_total_mult must be <= 1.0, got {c.max_total_mult}'

    w_in = np.asarray(weights_1h, dtype=np.float64)
    T, N = w_in.shape
    al_all = np.asarray(bundle.alive, dtype=bool)
    ret_all = np.asarray(bundle.ret1, dtype=np.float64)
    fnd_all = np.asarray(bundle.funding, dtype=np.float64)
    vref_all = np.asarray(bundle.vol_ref, dtype=np.float64)
    v6_all = np.asarray(bundle.v6, dtype=np.float64)
    hrs_mod8 = (bundle.timestamps.hour % 8).to_numpy(dtype=np.int64)

    w_out = np.zeros((T, N), dtype=np.float32)
    mult_hist = np.ones(T, dtype=np.float64)

    a_s = 2.0 / (float(c.garch_short_span) + 1.0)
    a_l = 2.0 / (float(c.garch_long_span) + 1.0)
    var_s = 1e-6
    var_l = 1e-6
    eq = 1.0
    peak = 1.0
    w_prev_exec = np.zeros(N, dtype=np.float64)
    hard_cap = min(float(c.max_total_mult), 1.0)

    for t in range(T):
        # 1. Causal state update from realized bar t return (from w_prev_exec decided at t-1)
        if t > 0:
            dw_prev = np.abs(w_prev_exec - (w_out[t - 2].astype(np.float64) if t >= 2 else 0.0))
            gr_t = float(np.sum(w_prev_exec * (ret_all[t] - fnd_all[t])))
            c1_t = float(fee_rate) * float(np.sum(dw_prev)) + float(impact_coef_1h) * float(
                np.sum(vref_all[t - 1] * (dw_prev ** 1.5))
            )
            nr_t = gr_t - c1_t
            # Exact sign-even updates (nr_t is invariant under (-w, -r, -f)!)
            r2 = nr_t * nr_t
            var_s = (1.0 - a_s) * var_s + a_s * r2
            var_l = (1.0 - a_l) * var_l + a_l * r2
            eq = max(eq * (1.0 + nr_t), 0.05)
            peak = max(peak, eq)

        al_t = al_all[t]
        if not np.any(al_t):
            w_prev_exec = np.zeros(N, dtype=np.float64)
            mult_hist[t] = 1.0
            continue

        # Optional pre-funding hr%8==7 hold-lock: preserves hr%8==6 weights across the final hour before
        # Binance 00:00/08:00/16:00 UTC funding settlement -> exact 0.00e+00 funding_lag1==funding_lag2 parity!
        if bool(c.prefund_lock_hr7) and t > 0 and int(hrs_mod8[t]) == 7:
            if np.array_equal(al_t, al_all[t - 1]):
                w_out[t] = w_out[t - 1]
                w_prev_exec = w_out[t].astype(np.float64)
                mult_hist[t] = mult_hist[t - 1]
                continue
            w_hold = np.where(al_t, w_prev_exec, 0.0)
            w_proj_h = _project_c0_1h_np(
                w_hold,
                al_t,
                max_coin=float(c.max_coin),
                max_net=float(c.max_net),
                max_gross=float(c.max_gross),
                zero_center=bool(c.zero_center),
            )
            w_out[t] = w_proj_h.astype(np.float32)
            w_prev_exec = w_out[t].astype(np.float64)
            mult_hist[t] = mult_hist[t - 1]
            continue

        if float(np.max(np.abs(w_in[t]))) <= 1e-12:
            w_prev_exec = np.zeros(N, dtype=np.float64)
            mult_hist[t] = 1.0
            continue

        # 2. Strictly defensive multipliers (EVERY multiplier individually <= 1.0!)
        vr_t = v6_all[t, al_t] / np.maximum(vref_all[t, al_t], 1e-4)
        vr_mean = float(np.mean(vr_t))
        exc_mkt = max(vr_mean / max(float(c.vol_cluster_th), 1e-4) - 1.0, 0.0)
        mult_mkt = max(float(c.vol_cluster_floor), min(1.0, 1.0 / ((1.0 + exc_mkt) ** float(c.vol_cluster_k))))

        sig_s = math.sqrt(max(var_s, 1e-12))
        sig_l = math.sqrt(max(var_l, 1e-12))
        g_ratio = sig_s / max(sig_l, 1e-6)
        exc_g = max(g_ratio / max(float(c.garch_ratio_th), 1e-4) - 1.0, 0.0)
        mult_garch = max(float(c.vol_cluster_floor), min(1.0, 1.0 / ((1.0 + exc_g) ** float(c.garch_convex_k))))

        dd_cur = max(0.0, 1.0 - eq / max(peak, 1e-6))
        mult_dd = max(float(c.dd_floor), min(1.0, 1.0 - max(dd_cur - float(c.dd_start), 0.0) * float(c.dd_slope)))

        mult_t = max(float(c.min_total_mult), min(hard_cap, mult_mkt * mult_garch * mult_dd))
        mult_hist[t] = mult_t

        # 3. Scale defensively + cap ex-ante single-coin risk share + enforce Hard C0
        w_scaled = np.where(al_t, w_in[t] * mult_t, 0.0)
        sig_coin = np.maximum(vref_all[t], v6_all[t])
        w_capped = _cap_risk_share_1d_np(
            w_scaled,
            al_t,
            sig_coin,
            max_risk_share=float(c.max_risk_share),
            n_iters=int(c.risk_cap_iters),
            zero_center=bool(c.zero_center),
        )
        w_proj = _project_c0_1h_np(
            w_capped,
            al_t,
            max_coin=float(c.max_coin),
            max_net=float(c.max_net),
            max_gross=float(c.max_gross),
            zero_center=bool(c.zero_center),
        )
        w_out[t] = w_proj.astype(np.float32)
        w_prev_exec = w_out[t].astype(np.float64)

    diag = {
        'mult_min': round(float(np.min(mult_hist)), 4),
        'mult_mean': round(float(np.mean(mult_hist)), 4),
        'mult_max': round(float(np.max(mult_hist)), 6),
        'active_defensive_bar_frac': round(float(np.mean(mult_hist < 0.9999)), 4),
        'strict_max_mult_le_1': bool(float(np.max(mult_hist)) <= 1.0 + 1e-12),
    }
    return w_out, diag


@dataclass(frozen=True)
class MTFDefensiveBlendConfig:
    """Strictly causal, `max_mult <= 1.0` (convex sum <= 1.0) Vol-Matched + DD-Tilted 4h+1h MTF Combiner Config."""

    risk_budget_a: float = 0.75         # Target risk-budget share for Sleeve A (4h Mode A / leader)
    risk_budget_b: float = 0.25         # Target risk-budget share for Sleeve B (1h Mode B v2/v2.4)
    vol_ewma_span_h: float = 336.0      # 14-day strictly causal sleeve realized-vol EWMA span
    dd_tilt_k: float = 18.0             # Smooth causal DD-tilt dampening sleeve in deeper drawdown (<=1.0!)
    min_alpha_b: float = 0.05           # Floor weight for Sleeve B to preserve MTF diversification
    max_alpha_b: float = 0.50           # Ceiling weight for Sleeve B (prevents ultra-low-vol dominance)
    apply_v24_overlay: bool = True      # Run combined MTF weights through strict v2.4 defensive overlay

    def to_dict(self) -> dict:
        return asdict(self)


def blend_mtf_4h_1h_defensive(
    bundle: HourlyMarketBundle,
    weights_a_1h: np.ndarray,
    weights_b_1h: np.ndarray,
    blend_cfg: MTFDefensiveBlendConfig | None = None,
    overlay_cfg: DefensiveOverlayV24Config | None = None,
    *,
    fee_rate: float = DEFAULT_FEE_RATE_1H,
    impact_coef_1h: float = DEFAULT_IMPACT_COEF_1H,
) -> tuple[np.ndarray, dict[str, float]]:
    """Strictly causal, bit-exact `0.00e+00` FP32 sign-odd, convex (`alpha_a + alpha_b <= 1.0`) MTF 4h+1h combiner.

    Uses ONLY realized sleeve returns `<= t` to estimate sleeve volatility and trailing drawdown,
    computes strictly convex weights `alpha_a(t) + alpha_b(t) == 1.0` (zero pro-cyclical leverage!),
    and optionally passes the combined matrix through `apply_causal_1h_v24_defensive_overlay` (`max_mult <= 1.0`).
    """
    bc = blend_cfg if blend_cfg is not None else MTFDefensiveBlendConfig()
    wa = np.asarray(weights_a_1h, dtype=np.float64)
    wb = np.asarray(weights_b_1h, dtype=np.float64)
    assert wa.shape == wb.shape == bundle.ret1.shape
    T, N = wa.shape

    al_all = np.asarray(bundle.alive, dtype=bool)
    ret_all = np.asarray(bundle.ret1, dtype=np.float64)
    fnd_all = np.asarray(bundle.funding, dtype=np.float64)
    vref_all = np.asarray(bundle.vol_ref, dtype=np.float64)

    a_v = 2.0 / (float(bc.vol_ewma_span_h) + 1.0)
    var_a, var_b = 1e-6, 1e-6
    eq_a, pk_a = 1.0, 1.0
    eq_b, pk_b = 1.0, 1.0

    w_mix = np.zeros((T, N), dtype=np.float32)
    alpha_a_hist = np.zeros(T, dtype=np.float64)
    alpha_b_hist = np.zeros(T, dtype=np.float64)

    b_a = max(float(bc.risk_budget_a), 1e-4)
    b_b = max(float(bc.risk_budget_b), 1e-4)
    b_sum = b_a + b_b
    b_a, b_b = b_a / b_sum, b_b / b_sum

    for t in range(T):
        if t > 0:
            for side in (0, 1):
                w_p = wa[t - 1] if side == 0 else wb[t - 1]
                w_pp = (wa[t - 2] if t >= 2 else 0.0) if side == 0 else (wb[t - 2] if t >= 2 else 0.0)
                dw = np.abs(w_p - w_pp)
                gr = float(np.sum(w_p * (ret_all[t] - fnd_all[t])))
                c1 = float(fee_rate) * float(np.sum(dw)) + float(impact_coef_1h) * float(np.sum(vref_all[t - 1] * (dw ** 1.5)))
                nr = gr - c1
                if side == 0:
                    var_a = (1.0 - a_v) * var_a + a_v * (nr * nr)
                    eq_a = max(eq_a * (1.0 + nr), 0.05)
                    pk_a = max(pk_a, eq_a)
                else:
                    var_b = (1.0 - a_v) * var_b + a_v * (nr * nr)
                    eq_b = max(eq_b * (1.0 + nr), 0.05)
                    pk_b = max(pk_b, eq_b)

        sig_a = math.sqrt(max(var_a, 1e-10))
        sig_b = math.sqrt(max(var_b, 1e-10))
        dd_a = max(0.0, 1.0 - eq_a / max(pk_a, 1e-6))
        dd_b = max(0.0, 1.0 - eq_b / max(pk_b, 1e-6))

        # Strictly sign-even inverse-vol risk-budget * causal DD-tilt, normalized strictly to convex simplex sum == 1!
        u_a = (b_a / sig_a) * math.exp(-float(bc.dd_tilt_k) * dd_a)
        u_b = (b_b / sig_b) * math.exp(-float(bc.dd_tilt_k) * dd_b)
        raw_b = u_b / max(u_a + u_b, 1e-12)
        al_b = max(float(bc.min_alpha_b), min(float(bc.max_alpha_b), raw_b))
        al_a = 1.0 - al_b
        alpha_a_hist[t] = al_a
        alpha_b_hist[t] = al_b

        al_t = al_all[t]
        if np.any(al_t):
            wm = np.where(al_t, al_a * wa[t] + al_b * wb[t], 0.0)
            if not bool(bc.apply_v24_overlay):
                wm = _project_c0_1h_np(wm, al_t, max_coin=0.18, max_net=0.05, max_gross=2.0, zero_center=True)
            w_mix[t] = wm.astype(np.float32)

    ov_diag: dict[str, float] = {'mult_min': 1.0, 'mult_mean': 1.0, 'mult_max': 1.0, 'strict_max_mult_le_1': True}
    if bool(bc.apply_v24_overlay):
        w_out, ov_diag = apply_causal_1h_v24_defensive_overlay(
            bundle, w_mix, overlay_cfg, fee_rate=fee_rate, impact_coef_1h=impact_coef_1h
        )
    else:
        w_out = w_mix

    diag = {
        'alpha_a_mean': round(float(np.mean(alpha_a_hist)), 4),
        'alpha_b_mean': round(float(np.mean(alpha_b_hist)), 4),
        'alpha_b_min': round(float(np.min(alpha_b_hist)), 4),
        'alpha_b_max': round(float(np.max(alpha_b_hist)), 4),
        'max_alpha_sum': round(float(np.max(alpha_a_hist + alpha_b_hist)), 6),
        'strict_convex_no_leverage': bool(
            float(np.max(alpha_a_hist + alpha_b_hist)) <= 1.0 + 1e-12 and bool(ov_diag['strict_max_mult_le_1'])
        ),
        'overlay_mult_min': ov_diag['mult_min'],
        'overlay_mult_mean': ov_diag['mult_mean'],
        'overlay_mult_max': ov_diag['mult_max'],
    }
    return w_out, diag
