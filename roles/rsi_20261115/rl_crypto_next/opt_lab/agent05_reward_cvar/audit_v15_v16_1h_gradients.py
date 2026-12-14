"""Round 1 Exact Mathematical & Autograd Gradient Audit of V15/V16 (4h) and Mode B (1h) CVaR-SHAC Objectives.

Strictly uses ONLY frozen <= 2026-09-01 bundles (`u16_binance_4h_bundle.npz` and `u16_binance_1h_bundle.npz`)
and fold-0 training slices (<= 2024-01-01). Never touches blind lockbox artifacts.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR, NEXT_CKPT_ROOT
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoEnvConfig,
    compute_crypto_fold_splits,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    BARS_PER_YEAR_1H,
    DEFAULT_1H_BUNDLE_PATH,
    compute_hourly_fold_splits,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    CVaRSHACConfig1H,
    EnvConfig1H,
    Fast1HCryptoEnv,
    RewardConfig1H,
    RewardState1H,
    _compute_1h_squeeze_trigger_torch,
    build_1h_actor,
    build_1h_critic,
    project_weights_1h_torch,
    simplex_gate_entropy_loss_1h,
)
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import RewardStateV13
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    CVaRSHACConfigV15,
    FastV15CryptoEnv,
    RewardConfigV15,
    _project_c0_v15_zc_torch,
    build_v15_actor,
    build_v15_critic,
    project_weights_v15_torch,
    simplex_gate_entropy_loss_v15,
)


def _decomposed_reward_v15_step(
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
    detach_eq_state: bool = True,
) -> tuple[dict[str, torch.Tensor], RewardStateV13]:
    """Exact bit-identical decomposition of `reward_step_v15_torch` into all 12 additive reward terms."""
    alive_f = (alive_t > 0.5).to(w_exec.dtype)
    n_alive = alive_f.sum(dim=-1).clamp(min=1.0)
    dw_abs = torch.abs(w_exec - w_prev) * alive_f

    v_ratio = v6_t / vol_ref_t.clamp(min=1e-4)
    sq_disc = 1.0 / (1.0 + float(cfg.sq_fund_k) * torch.pow(torch.relu(v_ratio - 1.25), 2.0))
    raw_fund_coin = -w_exec * funding_t
    fund_coin_eff = float(cfg.funding_reward_mult) * torch.relu(raw_fund_coin) * sq_disc - torch.relu(-raw_fund_coin)

    price_coin = w_exec * ret_t
    price_pnl = torch.sum(price_coin, dim=-1)
    fund_pnl = torch.sum(fund_coin_eff, dim=-1)

    cm = cost_mult_b if cost_mult_b is not None else 1.0
    fee_cost = float(cfg.fee_rate) * torch.sum(dw_abs, dim=-1) * cm
    imp_cost = float(cfg.impact_coef) * torch.sum(vol_ref_t * torch.pow(dw_abs + 1e-12, 1.5), dim=-1) * cm
    tot_cost = fee_cost + imp_cost
    net_ret = price_pnl + fund_pnl - tot_cost

    bar_vol_target = float(cfg.target_vol_ann) / math.sqrt(float(BARS_PER_YEAR))
    bar_var_target = bar_vol_target * bar_vol_target
    r_raw = net_ret / bar_vol_target
    r_bud = torch.where(r_raw > 6.0, 6.0 + 2.0 * torch.tanh((r_raw - 6.0) / 2.0), r_raw.clamp(min=-25.0))
    r_risk = r_raw.clamp(-12.0, 12.0)

    # Also separate pure price/funding/cost pieces inside r_bud for exact gradient attribution
    price_term = price_pnl / bar_vol_target
    fund_term = fund_pnl / bar_vol_target
    base_cost_term = -tot_cost / bar_vol_target

    var_pen = float(cfg.w_var_quad) * (r_risk * r_risk)
    dn_pen = float(cfg.w_dn_quad) * torch.pow(torch.relu(-r_risk - float(cfg.dn_tau)), 2.0)

    new_eq = torch.clamp(state.equity * (1.0 + net_ret), min=0.05)
    new_peak = torch.maximum(state.peak, new_eq)
    prev_dd = torch.clamp(1.0 - state.equity / state.peak.clamp(min=1e-4), min=0.0)
    new_dd = torch.clamp(1.0 - new_eq / new_peak.clamp(min=1e-4), min=0.0)
    dd_inc = torch.relu(new_dd - prev_dd)
    dd_q_pen = float(cfg.w_dd_q) * (dd_inc / bar_vol_target) * (new_dd / 0.04)
    ulcer_pen = float(cfg.w_ulcer) * ((new_dd * new_dd + 2.0 * new_dd * state.ema_dd) / (0.04 * 0.04))
    new_ema_dd = (1.0 - float(cfg.ulcer_eta)) * state.ema_dd + float(cfg.ulcer_eta) * (
        new_dd.detach() if detach_eq_state else new_dd
    )

    coin_pnl_t = (price_coin + fund_coin_eff) * alive_f
    coin_sc2_t = torch.pow(torch.abs(w_exec) * vol_ref_t, 2.0) * alive_f
    ptr = state.hist_ptr % 6
    c_pnl_new = torch.cat([state.c_pnl_hist[:, :ptr], coin_pnl_t.unsqueeze(1), state.c_pnl_hist[:, ptr + 1 :]], dim=1)
    c_sc2_new = torch.cat([state.c_scale2_hist[:, :ptr], coin_sc2_t.unsqueeze(1), state.c_scale2_hist[:, ptr + 1 :]], dim=1)
    sq6_loss = torch.relu(-c_pnl_new.sum(dim=1) - float(cfg.sq6_z) * torch.sqrt(c_sc2_new.sum(dim=1) + 1e-12))
    sq6_pen = float(cfg.w_sq6) * (torch.sum(sq6_loss * sq6_loss, dim=-1) / (6.0 * bar_var_target))
    sq1_loss = torch.relu(-price_coin - float(cfg.sq1_z) * vol_ref_t * torch.abs(w_exec))
    sq1_pen = float(cfg.w_sq1) * (torch.sum(sq1_loss * sq1_loss, dim=-1) / bar_var_target)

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
    vol_band_pen = (
        float(cfg.w_vol_over) * torch.pow(torch.relu(vol_util - 1.05), 2.0)
        + float(cfg.w_vol_under) * torch.pow(torch.relu(float(cfg.vol_under_floor) - vol_util), 2.0)
    )
    beta_exp = torch.sum(w_exec * mkt_beta_t, dim=-1)
    beta_pen = float(cfg.w_beta_v13) * torch.pow(torch.relu(torch.abs(beta_exp) - float(cfg.beta_free_v13)), 2.0)
    net_exp = torch.sum(w_exec, dim=-1)
    net_pen = float(cfg.w_net_v13) * torch.pow(torch.relu(torch.abs(net_exp) - float(cfg.net_free_v13)), 2.0)

    total = r_bud - var_pen - dn_pen - dd_q_pen - ulcer_pen - sq6_pen - sq1_pen - cost_pen - conc_pen - vol_band_pen - beta_pen - net_pen
    terms = {
        'total': total,
        'r_bud': r_bud,
        'price_term': price_term,
        'fund_term': fund_term,
        'base_cost_term': base_cost_term,
        'var_pen': -var_pen,
        'dn_pen': -dn_pen,
        'dd_q_pen': -dd_q_pen,
        'ulcer_pen': -ulcer_pen,
        'sq6_pen': -sq6_pen,
        'sq1_pen': -sq1_pen,
        'cost_pen': -cost_pen,
        'conc_pen': -conc_pen,
        'vol_band_pen': -vol_band_pen,
        'beta_pen': -beta_pen,
        'net_pen': -net_pen,
    }
    next_state = RewardStateV13(
        equity=new_eq.detach() if detach_eq_state else new_eq,
        peak=new_peak.detach() if detach_eq_state else new_peak,
        ema_dd=new_ema_dd.detach() if detach_eq_state else new_ema_dd,
        c_pnl_hist=c_pnl_new,
        c_scale2_hist=c_sc2_new,
        hist_ptr=(ptr + 1) % 6,
    )
    return terms, next_state


def _decomposed_reward_1h_step(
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
    detach_eq_state: bool = True,
) -> tuple[dict[str, torch.Tensor], RewardState1H]:
    """Exact decomposition of `reward_step_1h_torch`."""
    alive_f = (alive_t > 0.5).to(w_exec.dtype)
    n_alive = alive_f.sum(dim=-1).clamp(min=1.0)
    dw_abs = torch.abs(w_exec - w_prev) * alive_f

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
    new_ema_dd = (1.0 - float(cfg.ulcer_eta)) * state.ema_dd + float(cfg.ulcer_eta) * (
        new_dd.detach() if detach_eq_state else new_dd
    )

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
    terms = {
        'total': total,
        'r_bud': r_bud,
        'price_term': price_pnl / bar_vol_target,
        'fund_term': fund_pnl / bar_vol_target,
        'base_cost_term': -tot_cost / bar_vol_target,
        'var_pen': -var_pen,
        'dn_pen': -dn_pen,
        'dd_q_pen': -dd_q_pen,
        'ulcer_pen': -ulcer_pen,
        'sq_roll_pen': -sq_roll_pen,
        'sq1_pen': -sq1_pen,
        'cost_pen': -cost_pen,
        'conc_pen': -conc_pen,
        'vol_band_pen': -vol_band_pen,
        'beta_pen': -beta_pen,
        'net_pen': -net_pen,
    }
    next_state = RewardState1H(
        equity=new_eq.detach() if detach_eq_state else new_eq,
        peak=new_peak.detach() if detach_eq_state else new_peak,
        ema_dd=new_ema_dd.detach() if detach_eq_state else new_ema_dd,
        c_pnl_hist=c_pnl_new,
        c_scale2_hist=c_sc2_new,
        hist_ptr=(ptr + 1) % w_len,
        sq_window=w_len,
    )
    return terms, next_state


def _grad_norm_of(scalar: torch.Tensor, params: list[torch.Tensor]) -> tuple[float, torch.Tensor]:
    grads = torch.autograd.grad(scalar, params, retain_graph=True, allow_unused=True)
    vecs = [g.reshape(-1) for g in grads if g is not None]
    if not vecs:
        return 0.0, torch.zeros(1)
    cat = torch.cat(vecs)
    return float(torch.linalg.norm(cat).item()), cat


def audit_4h_v15_v16(*, env_cache=None, detach_eq_state: bool = True, inject_crash: bool = False) -> dict[str, Any]:
    enforce_exact_fp32_cuda_v14()
    torch.manual_seed(42)
    if env_cache is None:
        b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
        splits = compute_crypto_fold_splits(b16.timestamps, REFITS)
        sp = splits[0]  # Fold 0 train strictly <= 2024-01-01

        env_cfg = CryptoEnvConfig(
            rebalance_bars=6, ema_alpha=0.28, deadband=0.008, vol_floor_rel=0.82, vol_power=0.80,
            corr_lam=0.35, squeeze_v6_mult=0.85, dd_throttle_start=0.018, dd_throttle_slope=8.0,
        )
        rew_cfg = RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00)
        env = FastV15CryptoEnv(b16, env_cfg=env_cfg, reward_cfg=rew_cfg, device='cpu', use_prem42_mkt_vol=True)
    else:
        env, sp, env_cfg, rew_cfg = env_cache
    shac_cfg = CVaRSHACConfigV15(
        d_model=64, d_critic=64, num_envs=32, horizon=24, lambda_cvar=0.32,
        brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75,
    )
    actor = build_v15_actor(shac_cfg, device='cpu').train()
    critic = build_v15_critic(shac_cfg, device='cpu').eval()
    for p in critic.parameters():
        p.requires_grad_(False)

    B, H, reb = shac_cfg.num_envs, shac_cfg.horizon, env_cfg.rebalance_bars
    g = torch.Generator().manual_seed(101)
    t_starts = torch.randint(sp.train_start + 1, sp.train_end - H - 2, (B,), generator=g)
    cost_mult_b = torch.ones(B)
    dd_init = torch.clamp(-0.025 * torch.log(torch.rand(B, generator=g).clamp(min=1e-4)), 0.0, 0.08) * (
        torch.rand(B, generator=g) < 0.65
    ).float()

    w_prev = torch.zeros((B, env.N))
    dw_last_reb = torch.zeros_like(w_prev)
    rw_state = RewardStateV13(
        equity=1.0 - dd_init, peak=torch.ones(B), ema_dd=dd_init,
        c_pnl_hist=torch.zeros((B, 6, env.N)), c_scale2_hist=torch.zeros((B, 6, env.N)), hist_ptr=0,
    )

    acc: dict[str, torch.Tensor] = {}
    gate_reg_acc = torch.tensor(0.0)
    n_reb = 0
    disc = 1.0
    w_exec_list: list[torch.Tensor] = []

    for h in range(H):
        t_obs = t_starts + h
        t_ret = torch.clamp(t_obs + 1, max=env.T - 1)
        eq_dd = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
        cov_t = env.cov_shrunk[t_obs]
        p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
        port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
        s_odd, s_even = env.build_obs_fast(t_obs, w_prev, dw_last_reb, eq_dd, port_vol, h)
        alive_t = env.alive[t_obs].float()

        if (h % reb) == 0:
            mu, _ = actor(s_odd, s_even)
            gate_reg_acc = gate_reg_acc + simplex_gate_entropy_loss_v15(actor.last_simplex_w, actor.last_avail_mask)
            n_reb += 1
            w_exec = project_weights_v15_torch(
                mu, w_prev, alive_t, env.v_eff[t_obs], cov_t, env.p_corr[t_obs], env.mkt_beta[t_obs],
                eq_dd, env.X_odd[t_obs, :, 3], env.X_odd[t_obs, :, 4], env.X_even[t_obs, :, 8],
                env.v_ratio[t_obs], env_cfg,
                brake_strength=shac_cfg.brake_strength, ema_cover=shac_cfg.ema_cover,
                rel_share_cap=shac_cfg.rel_share_cap, beta_neut=shac_cfg.beta_neut,
                m_mkt_t=env.m_mkt[t_obs], ema_alpha_override=1.0 if h == 0 else None, apply_deadband=(h > 0),
            )
            dw_last_reb = (w_exec - w_prev).detach() if h == 0 else (w_exec - w_prev)
        else:
            w_exec = w_prev * alive_t

        w_exec.retain_grad()
        w_exec_list.append(w_exec)
        ret_step = env.ret1[t_ret].clone()
        if inject_crash and h == 8:
            # Inject extreme -30% single-coin adverse crash against current position on half the batch
            for bi in range(B // 2):
                ci = int(torch.argmax(w_exec[bi].abs()).item())
                sgn = 1.0 if float(w_exec[bi, ci].item()) >= 0.0 else -1.0
                ret_step[bi, ci] = -0.30 * sgn

        w_prev_rew = w_exec.detach() if h == 0 else w_prev
        terms, rw_state = _decomposed_reward_v15_step(
            rw_state, w_exec, w_prev_rew, ret_step, env.funding[t_ret], env.vol_ref[t_obs],
            env.v6[t_obs], env.mkt_beta[t_obs], cov_t, alive_t, rew_cfg,
            cost_mult_b=cost_mult_b, m_mkt_t=env.m_mkt[t_obs], detach_eq_state=detach_eq_state,
        )
        for k, v in terms.items():
            acc[k] = acc[k] + disc * v if k in acc else disc * v
        disc *= float(shac_cfg.gamma)
        w_prev = w_exec

    t_term = torch.clamp(t_starts + H, max=env.T - 1)
    eq_dd_t = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
    cov_term = env.cov_shrunk[t_term]
    p_var_t = torch.einsum('bi,bij,bj->b', w_prev, cov_term, w_prev)
    port_vol_t = torch.sqrt(p_var_t.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
    s_odd_t, s_even_t = env.build_obs_fast(t_term, w_prev, dw_last_reb, eq_dd_t, port_vol_t, H)
    term_cvar = disc * critic.cvar_value(s_odd_t, s_even_t, lambda_cvar=shac_cfg.lambda_cvar)

    params = [p for p in actor.parameters() if p.requires_grad]
    term_scalars = {k: v.mean() for k, v in acc.items()}
    term_scalars['term_cvar'] = term_cvar.mean()
    term_scalars['gate_reg'] = -(gate_reg_acc / max(n_reb, 1))
    term_scalars['act_reg'] = -(shac_cfg.action_reg_coef * (w_prev * w_prev).sum(dim=-1).mean())

    gnorms, gvecs, val_stats = {}, {}, {}
    for k, sc in term_scalars.items():
        gn, gv = _grad_norm_of(sc, params)
        gnorms[k] = gn
        gvecs[k] = gv
        if k in acc:
            arr = acc[k].detach().numpy()
            val_stats[k] = {
                'mean': round(float(arr.mean()), 5),
                'std': round(float(arr.std()), 5),
                'min': round(float(arr.min()), 5),
                'max': round(float(arr.max()), 5),
            }

    ref_gn = max(gnorms['r_bud'], 1e-12)
    summary = {}
    for k in gnorms:
        cos_rbud = 0.0
        if gnorms[k] > 1e-12 and gnorms['r_bud'] > 1e-12 and gvecs[k].shape == gvecs['r_bud'].shape:
            cos_rbud = float(torch.dot(gvecs[k], gvecs['r_bud']).item() / (gnorms[k] * gnorms['r_bud']))
        summary[k] = {
            'grad_norm_theta': round(gnorms[k], 6),
            'ratio_vs_r_bud': round(gnorms[k] / ref_gn, 5),
            'cos_vs_r_bud': round(cos_rbud, 4),
            'traj_val': val_stats.get(k),
        }
    return {
        'mode': f'4h_v15_v16_detach={detach_eq_state}_crash={inject_crash}',
        'B': B, 'H': H, 'reb': reb,
        'terms': summary,
    }


def audit_1h_mode_b(*, env_cache=None, detach_eq_state: bool = True) -> dict[str, Any]:
    enforce_exact_fp32_cuda_v14()
    torch.manual_seed(42)
    if env_cache is None:
        b1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH)
        splits = compute_hourly_fold_splits(b1h.timestamps, REFITS)
        sp = splits[0]
        env_cfg = EnvConfig1H(rebalance_bars=6, ema_alpha=0.22, deadband=0.010, vol_floor_rel=0.82, vol_power=0.80)
        rew_cfg = RewardConfig1H(funding_reward_mult=0.85, w_cost_extra=1.20)
        env = Fast1HCryptoEnv(b1h, env_cfg=env_cfg, reward_cfg=rew_cfg, device='cpu', use_prem168_mkt_vol=True)
    else:
        b1h, env, sp, env_cfg, rew_cfg = env_cache
    shac_cfg = CVaRSHACConfig1H(d_model=64, d_critic=64, num_envs=32, horizon=24, lambda_cvar=0.30)
    actor = build_1h_actor(shac_cfg, b1h.odd_names, b1h.even_names, device='cpu').train()
    critic = build_1h_critic(shac_cfg, b1h.odd_names, b1h.even_names, device='cpu').eval()
    for p in critic.parameters():
        p.requires_grad_(False)

    B, H, reb = shac_cfg.num_envs, shac_cfg.horizon, env_cfg.rebalance_bars
    g = torch.Generator().manual_seed(202)
    t_starts = torch.randint(sp.train_start + 1, sp.train_end - H - 2, (B,), generator=g)
    dd_init = torch.clamp(-0.025 * torch.log(torch.rand(B, generator=g).clamp(min=1e-4)), 0.0, 0.08) * (
        torch.rand(B, generator=g) < 0.65
    ).float()

    w_prev = torch.zeros((B, env.N))
    dw_last_reb = torch.zeros_like(w_prev)
    rw_state = RewardState1H(
        equity=1.0 - dd_init, peak=torch.ones(B), ema_dd=dd_init,
        c_pnl_hist=torch.zeros((B, rew_cfg.sq_window_bars, env.N)),
        c_scale2_hist=torch.zeros((B, rew_cfg.sq_window_bars, env.N)),
        hist_ptr=0, sq_window=rew_cfg.sq_window_bars,
    )

    acc: dict[str, torch.Tensor] = {}
    disc = 1.0
    a_cov = max(float(shac_cfg.ema_cover), float(env_cfg.ema_alpha))
    off_reb_brake_fracs = []
    reb_dw_l1s = []

    for h in range(H):
        t_obs = torch.clamp(t_starts + h, max=env.T - 1)
        t_ret = torch.clamp(t_obs + 1, max=env.T - 1)
        eq_dd = torch.clamp(1.0 - rw_state.equity / rw_state.peak.clamp(min=1e-4), min=0.0)
        cov_t = env.cov_shrunk[t_obs]
        p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
        port_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR_1H))
        s_odd, s_even = env.build_obs_fast(t_obs, w_prev, dw_last_reb, eq_dd, port_vol, h)
        alive_t = env.alive[t_obs].float()

        if (h % reb) == 0:
            mu, _ = actor(s_odd, s_even)
            w_exec = project_weights_1h_torch(
                mu, w_prev, alive_t, env.v_eff[t_obs], cov_t, env.p_corr[t_obs], env.mkt_beta[t_obs],
                eq_dd, env.mom6[t_obs], env.mom24[t_obs], env.oi_d24[t_obs], env.v_ratio[t_obs], env_cfg,
                brake_strength=shac_cfg.brake_strength, ema_cover=shac_cfg.ema_cover,
                rel_share_cap=shac_cfg.rel_share_cap, beta_neut=shac_cfg.beta_neut,
                m_mkt_t=env.m_mkt[t_obs], ema_alpha_override=1.0 if h == 0 else None, apply_deadband=(h > 0),
            )
            if h > 0:
                reb_dw_l1s.append(float((w_exec - w_prev).abs().sum(dim=-1).mean().item()))
            dw_last_reb = (w_exec - w_prev).detach() if h == 0 else (w_exec - w_prev)
        else:
            trig = _compute_1h_squeeze_trigger_torch(
                w_prev, env.mom6[t_obs], env.mom24[t_obs], env.oi_d24[t_obs], env.v_ratio[t_obs]
            )
            off_reb_brake_fracs.append(float((trig > 0.18).any(dim=-1).float().mean().item()))
            w_cov = w_prev * (1.0 - float(shac_cfg.brake_strength) * trig)
            w_cand = torch.where(trig > 0.18, a_cov * w_cov + (1.0 - a_cov) * w_prev, w_prev) * alive_t
            w_exec = _project_c0_v15_zc_torch(
                w_cand, alive_t, max_coin=env_cfg.max_coin, max_net=env_cfg.max_net,
                max_gross=env_cfg.max_gross, rel_share_cap=0.0, zero_center=env_cfg.zero_center,
            )

        w_prev_rew = w_exec.detach() if h == 0 else w_prev
        terms, rw_state = _decomposed_reward_1h_step(
            rw_state, w_exec, w_prev_rew, env.ret1[t_ret], env.funding[t_ret], env.vol_ref[t_obs],
            env.v6[t_obs], env.mkt_beta[t_obs], cov_t, alive_t, rew_cfg,
            m_mkt_t=env.m_mkt[t_obs], detach_eq_state=detach_eq_state,
        )
        for k, v in terms.items():
            acc[k] = acc[k] + disc * v if k in acc else disc * v
        disc *= float(shac_cfg.gamma)
        w_prev = w_exec

    params = [p for p in actor.parameters() if p.requires_grad]
    gnorms = {}
    for k, v in acc.items():
        gn, _ = _grad_norm_of(v.mean(), params)
        gnorms[k] = gn
    ref_gn = max(gnorms['r_bud'], 1e-12)
    return {
        'mode': f'1h_mode_b_detach={detach_eq_state}',
        'B': B, 'H': H, 'reb': reb,
        'mean_off_reb_brake_bar_frac': round(float(np.mean(off_reb_brake_fracs)), 4),
        'mean_reb_dw_l1': round(float(np.mean(reb_dw_l1s)), 5),
        'implied_ann_to_from_init': round(float(np.mean(reb_dw_l1s)) * (BARS_PER_YEAR_1H / reb), 1),
        'terms': {
            k: {
                'grad_norm_theta': round(gnorms[k], 6),
                'ratio_vs_r_bud': round(gnorms[k] / ref_gn, 5),
                'traj_mean': round(float(acc[k].detach().mean().item()), 5),
            }
            for k in gnorms
        },
    }


if __name__ == '__main__':
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    sp0 = compute_crypto_fold_splits(b16.timestamps, REFITS)[0]
    ecfg4 = CryptoEnvConfig(
        rebalance_bars=6, ema_alpha=0.28, deadband=0.008, vol_floor_rel=0.82, vol_power=0.80,
        corr_lam=0.35, squeeze_v6_mult=0.85, dd_throttle_start=0.018, dd_throttle_slope=8.0,
    )
    rcfg4 = RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00)
    env4 = FastV15CryptoEnv(b16, env_cfg=ecfg4, reward_cfg=rcfg4, device='cpu', use_prem42_mkt_vol=True)
    ec4 = (env4, sp0, ecfg4, rcfg4)
    b1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH)
    sp1h = compute_hourly_fold_splits(b1h.timestamps, REFITS)[0]
    ecfg1h = EnvConfig1H(rebalance_bars=6, ema_alpha=0.22, deadband=0.010, vol_floor_rel=0.82, vol_power=0.80)
    rcfg1h = RewardConfig1H(funding_reward_mult=0.85, w_cost_extra=1.20)
    env1h = Fast1HCryptoEnv(b1h, env_cfg=ecfg1h, reward_cfg=rcfg1h, device='cpu', use_prem168_mkt_vol=True)
    ec1h = (b1h, env1h, sp1h, ecfg1h, rcfg1h)
    out = {
        'audit_4h_detached': audit_4h_v15_v16(env_cache=ec4, detach_eq_state=True, inject_crash=False),
        'audit_4h_attached': audit_4h_v15_v16(env_cache=ec4, detach_eq_state=False, inject_crash=False),
        'audit_4h_crash30_detached': audit_4h_v15_v16(env_cache=ec4, detach_eq_state=True, inject_crash=True),
        'audit_4h_crash30_attached': audit_4h_v15_v16(env_cache=ec4, detach_eq_state=False, inject_crash=True),
        'audit_1h_detached': audit_1h_mode_b(env_cache=ec1h, detach_eq_state=True),
        'audit_1h_attached': audit_1h_mode_b(env_cache=ec1h, detach_eq_state=False),
    }
    out_path = Path(__file__).resolve().parent / 'gradient_audit_v15_v16_1h.json'
    out_path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    for sec, res in out.items():
        print(f'\n=== {sec} ===')
        for tk, tv in res['terms'].items():
            print(f'  {tk:16s}: grad_norm={tv["grad_norm_theta"]:.5f}  ratio_vs_rbud={tv["ratio_vs_r_bud"]:.5f}')
        if 'mean_off_reb_brake_bar_frac' in res:
            print(f'  1h off_reb_brake_frac={res["mean_off_reb_brake_bar_frac"]}  reb_dw_l1={res["mean_reb_dw_l1"]}  implied_ann_TO={res["implied_ann_to_from_init"]}x')
