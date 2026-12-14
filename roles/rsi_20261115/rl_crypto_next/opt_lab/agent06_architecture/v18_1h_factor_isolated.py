"""V18 Native 1-Hour Dynamic-Prefix 4-Stream Factor-Isolated Equivariant Adapter.

Strictly isolated standalone module inside `opt_lab/agent06_architecture/`.
Zero edits to frozen `v17_arch.py`; zero hardcoded column indices!

Dynamically slices 1h `odd_names` / `even_names` via `resolve_1h_stream_spec` into 4 pairwise-disjoint
sealed factor streams reusing `FactorIsolatedV18Actor` + `MonotoneQuantileCriticV18` directly:
  - Stream 0 (`mom`): Pure price / return momentum (`p_ret*`, `p_mom*`, `p_rk_m*`)
  - Stream 1 (`carry_basis`): 1h Funding & Perpetual Basis (`c_fund_*`, `c_basis_*`)
  - Stream 2 (`non_basis`): Intraday Order-Flow / Microstructure / Idio (`p_idio*`, `p_taker*`, `p_vwap*`, `p_cs_rev*`)
  - Stream 3 (`crowd_oi`): Causal-Lagged Crowd & Signed OI (`k_*`) strictly under `DynamicMissingOIGateV18`
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Sequence

import torch

from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import BARS_PER_YEAR_1H
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    EnvConfig1H,
    _compute_1h_squeeze_trigger_torch,
    resolve_1h_stream_spec,
)
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import _project_c0_v15_zc_torch
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent06_architecture.v18_factor_isolated_arch import (
    FactorIsolatedV18Actor,
    MonotoneQuantileCriticV18,
    V18ArchConfig,
    V18StreamLayout,
    enforce_exact_fp32_v18,
)

NONBASIS_1H_KEYWORDS: tuple[str, ...] = (
    'idio', 'taker', 'vwap', 'rev', 'ami', 'jump', 'wyckoff', 'jensen', 'es_', 'rk_id', 'rk_taker',
)


def build_v18_1h_stream_layout(
    odd_names: Sequence[str],
    even_names: Sequence[str],
    *,
    carry_mode: str = 'full',  # 'full' | 'basis_only' | 'fund_only'
) -> V18StreamLayout:
    """Resolve strictly disjoint 4-stream V18 layout dynamically from 1h channel names (ZERO hardcoded indices!)."""
    sp = resolve_1h_stream_spec(odd_names, even_names)

    mom_list: list[int] = []
    nb_list: list[int] = []
    for i in sp.price_idx:
        nm = str(odd_names[i]).lower()
        if any(kw in nm for kw in NONBASIS_1H_KEYWORDS):
            nb_list.append(int(i))
        else:
            mom_list.append(int(i))

    # Safe fallback for tiny synthetic schemas lacking microstructure keywords
    if not nb_list and len(mom_list) >= 2:
        half = len(mom_list) // 2
        nb_list = mom_list[half:]
        mom_list = mom_list[:half]
    if not mom_list and len(nb_list) >= 2:
        half = len(nb_list) // 2
        mom_list = nb_list[:half]
        nb_list = nb_list[half:]

    if carry_mode == 'basis_only':
        idx_carry = tuple(sp.carry_basis_idx or sp.carry_full_idx)
    elif carry_mode == 'fund_only':
        idx_carry = tuple(sp.carry_fund_idx or sp.carry_full_idx)
    else:
        idx_carry = tuple(sp.carry_full_idx)
    idx_crowd = tuple(sp.crowd_idx)

    # Dynamically identify OI-dependent even channels & optional availability flag
    idx_even_oi: list[int] = []
    lsr_avail_idx: int | None = None
    for j, nm_raw in enumerate(even_names):
        nm = str(nm_raw).lower()
        if 'avail' in nm and ('lsr' in nm or 'oi' in nm):
            lsr_avail_idx = int(j)
            idx_even_oi.append(int(j))
        elif 'oi' in nm or 'lsr' in nm or 'ls_' in nm:
            idx_even_oi.append(int(j))

    align_cands: list[int] = [sp.mom6_idx, sp.mom24_idx, sp.port_odd_idx[1]]
    if sp.carry_fund_idx:
        align_cands.append(sp.carry_fund_idx[0])
    if sp.carry_basis_idx:
        align_cands.append(sp.carry_basis_idx[0])
    if nb_list:
        align_cands.append(nb_list[0])
    align_unique = tuple(dict.fromkeys(int(x) for x in align_cands if 0 <= int(x) < sp.state_odd_dim))

    layout = V18StreamLayout(
        odd_dim=sp.state_odd_dim,
        even_dim=sp.state_even_dim,
        idx_mom=tuple(mom_list),
        idx_carry=idx_carry,
        idx_nonbasis=tuple(nb_list),
        idx_crowd=idx_crowd,
        idx_xs_even=tuple(sp.even_xs_idx),
        idx_even_oi=tuple(dict.fromkeys(idx_even_oi)),
        idx_even_carry=tuple(sp.even_carry_idx),
        lsr_avail_even_idx=lsr_avail_idx,
        port_w_prev_idx=int(sp.port_odd_idx[0]),
        port_dw_prev_idx=int(sp.port_odd_idx[1]),
        port_even_start=int(sp.market_even_dim),
        port_even_end=int(sp.state_even_dim),
        align_odd_indices=align_unique,
    )
    layout.validate_disjoint()
    return layout


def build_v18_1h_pair(
    odd_names: Sequence[str],
    even_names: Sequence[str],
    cfg: V18ArchConfig | None = None,
    *,
    carry_mode: str = 'full',
    device: torch.device | str = 'cpu',
) -> tuple[FactorIsolatedV18Actor, MonotoneQuantileCriticV18, V18StreamLayout]:
    """Build native 1h 4-stream factor-isolated V18 actor & monotone non-crossing CVaR critic."""
    enforce_exact_fp32_v18()
    layout = build_v18_1h_stream_layout(odd_names, even_names, carry_mode=carry_mode)
    base_cfg = cfg if cfg is not None else V18ArchConfig(
        odd_dim=layout.odd_dim,
        even_dim=layout.even_dim,
        d_stream=16,
        d_even=40,
        d_critic=48,
        d_temp=12,
        temp_max_len=24,
        cap_mom=0.45,
        # Tighter native 1h anti-fee-death inertia defaults
        inertia_g_min=0.04,
        inertia_g_max=0.50,
        deadzone_min=0.025,
        deadzone_max=0.32,
    )
    eff_cfg = replace(base_cfg, odd_dim=layout.odd_dim, even_dim=layout.even_dim)
    actor = FactorIsolatedV18Actor(cfg=eff_cfg, layout=layout).to(device)
    critic = MonotoneQuantileCriticV18(
        layout=layout,
        d_critic=eff_cfg.d_critic,
        d_odd_sub=max(16, eff_cfg.d_critic // 2),
        n_quantiles=eff_cfg.n_quantiles,
        mono_eps=eff_cfg.mono_eps,
    ).to(device)
    return actor, critic, layout


def project_weights_v18_1h_torch(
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
    actor: FactorIsolatedV18Actor | None = None,
    brake_strength: float = 0.35,
    ema_cover: float = 0.68,
    rel_share_cap: float = 0.105,
    beta_neut: float = 0.75,
    m_mkt_t: torch.Tensor | None = None,
    ema_alpha_override: float | None = None,
    apply_deadband: bool = True,
) -> torch.Tensor:
    """Native 1h V18 differentiable C0 projection with weight-space anti-fee-death inertia (0.00e+00 odd!)."""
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

    use_learned_inertia = (
        actor is not None
        and actor.inertial_head is not None
        and actor.inertial_mode == 'weight_space'
        and actor.last_even_ctx is not None
        and ema_alpha_override is None
        and apply_deadband
    )
    if use_learned_inertia:
        w = actor.apply_weight_space_inertia(
            w_target, w_prev, alive_f,
            max_coin=float(cfg.max_coin),
            is_sq_cover=is_sq_cover,
            a_cov=a_cov,
        )
    else:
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

    return _project_c0_v15_zc_torch(
        w,
        alive_f,
        max_coin=float(cfg.max_coin),
        max_net=float(cfg.max_net) if cfg.zero_center else 0.50,
        max_gross=float(cfg.max_gross),
        rel_share_cap=float(rel_share_cap),
        zero_center=bool(cfg.zero_center),
    )
