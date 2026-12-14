"""Round 3A Head-to-Head TO-Guard Geometry A/B Test (4h & 1h, BOTH Linear 3F AND Nonlinear FullProj 6F/3F).

Tests 3 mathematically distinct geometries to prevent `conv_gate` exposure collapse WITHOUT losing V17.4's
strict linear dominance:
  - G1 (`l2_cs_tan`)    : C-inf smooth L2-Cauchy-Schwarz normalized `w / clamp(sqrt(N * sum(w^2)), min=g_floor)`
                          (exact 0-homog in conv_gate, smooth tangent Jacobian I - u u^T, zero sign(w) kinks!)
  - G2 (`raw_volfloor`) : Raw exact `|w_ex - w_pr|` (zero cross-coin Jacobian) + stronger `w_vol_under=0.22, vol_under_floor=0.72`
  - G3 (`det_g_norm`)   : `|w_ex - w_pr| / max(g_ex, g_pr).detach().clamp(min=g_floor)` + `w_vol_under=0.14, vol_under_floor=0.70`
                          (0-homog objective value across iterations + pure diagonal per-coin gradient!)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from roles.rsi_20261115 import REFITS
from roles.rsi_20261115.rl_crypto_next import BUNDLE_CACHE_DIR
from roles.rsi_20261115.rl_crypto_next.core_env import (
    BARS_PER_YEAR,
    CryptoEnvConfig,
    compute_crypto_fold_splits,
    load_crypto_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.data_1h import (
    DEFAULT_1H_BUNDLE_PATH,
    compute_hourly_fold_splits,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    EnvConfig1H,
    Fast1HCryptoEnv,
    RewardConfig1H,
    project_weights_1h_torch,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    FastV15CryptoEnv,
    RewardConfigV15,
    _project_c0_v15_zc_torch,
    project_weights_v15_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar import v17_reward_loss as v17mod
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.sweep_r3_scalefree_pareto import (
    _eval_1h_nonlin_cfg,
    _eval_4h_nonlin_cfg,
    run_1h_3fold_lin,
    run_4h_3fold_lin,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import (
    V17RewardConfig,
    _exact_coin_sum,
    compute_attached_dd_trajectory,
    get_cost_curriculum_weights,
    smooth_batch_dro_objective,
    smooth_bounded_quad,
    smooth_left_kurt4,
    smooth_r_bud,
)


def make_geom_loss_fn(mode: str):
    """Return a compute_v17_trajectory_loss variant differing ONLY in Section 3e TO-guard geometry."""
    orig = v17mod.compute_v17_trajectory_loss

    def _loss(
        w_exec_seq, w_prev_seq, ret_seq, funding_seq, vol_ref_seq, v6_seq, mkt_beta_seq,
        cov_seq, alive_seq, dd_init, cfg, *, gamma=0.985, term_cvar=None, term_cvar_fn=None,
        m_mkt_seq=None, progress=1.0, gate_reg=None, action_reg_coef=0.0004, return_components=False,
    ):
        B, H, N = w_exec_seq.shape
        dtype, device = w_exec_seq.dtype, w_exec_seq.device
        alive_f = (alive_seq > 0.5).to(dtype)
        n_alive = alive_f.sum(dim=-1).clamp(min=1.0)
        w_ex = w_exec_seq * alive_f
        w_pr = w_prev_seq * alive_f
        dw = (w_ex - w_pr) * alive_f
        dw_abs = torch.abs(dw)

        v_ratio = v6_seq / vol_ref_seq.clamp(min=1e-4)
        sq_disc = 1.0 / (1.0 + float(cfg.sq_fund_k) * torch.pow(torch.relu(v_ratio - 1.25), 2.0))
        raw_fund_coin = (-w_ex * funding_seq) * alive_f
        fund_coin_eff = float(cfg.funding_reward_mult) * torch.relu(raw_fund_coin) * sq_disc - torch.relu(-raw_fund_coin)
        price_coin = (w_ex * ret_seq) * alive_f
        price_pnl = _exact_coin_sum(price_coin)
        fund_pnl = _exact_coin_sum(fund_coin_eff)
        tot_cost_1x = (
            float(cfg.fee_rate) * _exact_coin_sum(dw_abs)
            + float(cfg.impact_coef) * _exact_coin_sum(vol_ref_seq * torch.pow(dw_abs + 1e-12, 1.5) * alive_f)
        )
        bar_vol_target = float(cfg.target_vol_ann) / math.sqrt(float(cfg.bars_per_year))
        gam_pows = torch.tensor([float(gamma) ** h for h in range(H)], dtype=dtype, device=device)
        disc_sum = float(gam_pows.sum().item())

        w_abs = torch.abs(w_ex)
        w_pr_abs = torch.abs(w_pr)
        v_exc_sq = torch.relu(v_ratio - float(cfg.exante_sq_z))
        exante_sq_z = (w_abs * v6_seq * v_exc_sq / bar_vol_target) * alive_f
        exante_sqvol_pen = float(cfg.w_exante_sqvol) * _exact_coin_sum(smooth_bounded_quad(exante_sq_z, knee=8.0) * alive_f)

        p_coin_z = price_coin / bar_vol_target
        dn_weight = 1.0 + float(cfg.idio_dn_asym) * torch.sigmoid(-p_coin_z / 0.5)
        idio_disp_pen = float(cfg.w_idio_disp) * _exact_coin_sum(smooth_bounded_quad(torch.abs(p_coin_z), knee=cfg.idio_coin_m) * alive_f * dn_weight)
        idio_tail4_u = torch.relu(-p_coin_z - float(cfg.idio_tail4_tau))
        idio_tail4_pen = float(cfg.w_idio_tail4) * _exact_coin_sum(smooth_left_kurt4(idio_tail4_u, knee=cfg.idio_tail4_m) * alive_f)

        w_len = max(int(cfg.sq_window_bars), 1)
        coin_pnl_all = (price_coin + fund_coin_eff) * alive_f
        coin_sc2_all = torch.pow(w_abs * vol_ref_seq, 2.0) * alive_f
        cs_pnl = torch.cat([torch.zeros((B, 1, N), dtype=dtype, device=device), torch.cumsum(coin_pnl_all, dim=1)], dim=1)
        cs_sc2 = torch.cat([torch.zeros((B, 1, N), dtype=dtype, device=device), torch.cumsum(coin_sc2_all, dim=1)], dim=1)
        idx_hi = torch.arange(1, H + 1, device=device)
        idx_lo = torch.clamp(idx_hi - w_len, min=0)
        win_pnl = cs_pnl[:, idx_hi, :] - cs_pnl[:, idx_lo, :]
        win_sc2 = torch.clamp(cs_sc2[:, idx_hi, :] - cs_sc2[:, idx_lo, :], min=0.0)
        sq_roll_excess = torch.relu(-win_pnl - float(cfg.sq_roll_z) * torch.sqrt(win_sc2 + 1e-12)) / (math.sqrt(float(w_len)) * bar_vol_target)
        sq_roll_pen = float(cfg.w_sq_roll) * _exact_coin_sum(smooth_bounded_quad(sq_roll_excess, knee=cfg.idio_coin_m) * alive_f)
        sq1_excess = torch.relu(-price_coin - float(cfg.sq1_z) * vol_ref_seq * w_abs) / bar_vol_target
        sq1_pen = float(cfg.w_sq1) * _exact_coin_sum(smooth_bounded_quad(sq1_excess, knee=cfg.idio_coin_m) * alive_f)

        risk_contrib = w_abs * torch.maximum(vol_ref_seq, v6_seq) * alive_f
        risk_shares = risk_contrib / _exact_coin_sum(risk_contrib).unsqueeze(-1).clamp(min=1e-8)
        hhi = _exact_coin_sum(risk_shares * risk_shares)
        hhi_free = 1.0 / (float(cfg.hhi_free_frac) * n_alive).clamp(min=1.0)
        conc_pen = float(cfg.w_conc_hhi) * torch.relu(hhi - hhi_free)

        port_var = torch.einsum('bhi,bhij,bhj->bh', w_ex.to(torch.float64), cov_seq.to(torch.float64), w_ex.to(torch.float64)).to(dtype)
        mkt_s = m_mkt_seq if m_mkt_seq is not None else torch.ones((B, H), dtype=dtype, device=device)
        vol_util = (torch.sqrt(port_var.clamp(min=1e-12)) * math.sqrt(float(cfg.bars_per_year))) / (float(cfg.target_vol_ann) * mkt_s.clamp(min=0.1))
        vol_band_pen = (
            float(cfg.w_vol_over) * torch.pow(torch.relu(vol_util - 1.05), 2.0)
            + float(cfg.w_vol_under) * torch.pow(torch.relu(float(cfg.vol_under_floor) - vol_util), 2.0)
        )
        beta_exp = _exact_coin_sum(w_ex * mkt_beta_seq * alive_f)
        beta_pen = float(cfg.w_beta) * torch.pow(torch.relu(torch.abs(beta_exp) - float(cfg.beta_free)), 2.0)

        # ---- Section 3e: Tested Geometry ----
        g_floor = max(float(cfg.to_gross_floor), 1e-4)
        if mode == 'l2_cs_tan':
            s_ex = torch.sqrt((n_alive * _exact_coin_sum(w_ex * w_ex)).clamp(min=g_floor * g_floor)).unsqueeze(-1)
            s_pr = torch.sqrt((n_alive * _exact_coin_sum(w_pr * w_pr)).clamp(min=g_floor * g_floor)).unsqueeze(-1)
            wh_ex, wh_pr = w_ex / s_ex, w_pr / s_pr
            dw_eff = torch.abs(wh_ex - wh_pr) * alive_f
            derisk_d = torch.abs(wh_pr) - torch.abs(wh_ex)
            temp_d = 0.008
        elif mode == 'det_g_norm':
            g_ex = _exact_coin_sum(w_abs).unsqueeze(-1)
            g_pr = _exact_coin_sum(w_pr_abs).unsqueeze(-1)
            g_sc = torch.maximum(g_ex, g_pr).detach().clamp(min=g_floor)
            dw_eff = (dw_abs / g_sc) * alive_f
            derisk_d = (w_pr_abs - w_abs) / g_sc
            temp_d = 0.008
        else:  # raw_volfloor
            dw_eff = dw_abs
            derisk_d = w_pr_abs - w_abs
            temp_d = 0.005

        is_derisk_s = torch.sigmoid(derisk_d / temp_d)
        sq_urg = torch.clamp((v_ratio - float(cfg.to_sq_vr_lo)) / 0.45, 0.0, 1.0)
        to_reg_mult = (1.0 - float(cfg.to_sq_exempt) * is_derisk_s * sq_urg) * alive_f
        dw_reg = dw_eff * to_reg_mult
        to_quad_pen = float(cfg.w_to_quad) * _exact_coin_sum(smooth_bounded_quad(dw_reg / max(float(cfg.to_quad_scale), 1e-4), knee=8.0) * alive_f)
        step_to_reg = _exact_coin_sum(dw_reg)
        h_eff_to = float(max(H - 1, 1)) if H > 1 else 1.0
        ann_to_reg = (step_to_reg[:, 1:].sum(dim=1) if H > 1 else step_to_reg.sum(dim=1)) * (float(cfg.bars_per_year) / h_eff_to)
        to_excess = torch.relu(ann_to_reg - float(cfg.to_budget_ann)) / max(float(cfg.to_budget_ann), 1.0)
        to_budget_traj_pen = float(cfg.w_to_budget) * disc_sum * smooth_bounded_quad(to_excess, knee=6.0)

        common_step_pen = exante_sqvol_pen + idio_disp_pen + idio_tail4_pen + sq_roll_pen + sq1_pen + conc_pen + vol_band_pen + beta_pen + to_quad_pen
        c_mults = tuple(float(m) for m in cfg.cost_stress_mults)
        c_weights = get_cost_curriculum_weights(cfg, progress=progress)
        ep_traj_mix = torch.zeros((B,), dtype=dtype, device=device)
        for cm, cw in zip(c_mults, c_weights):
            tot_cost_k = tot_cost_1x * cm
            net_ret_k = price_pnl + fund_pnl - tot_cost_k
            r_raw_k = net_ret_k / bar_vol_target
            r_bud_k = smooth_r_bud(r_raw_k, up_cap=cfg.r_up_cap, up_span=cfg.r_up_span, dn_knee=cfg.r_dn_knee, dn_span=cfg.r_dn_span)
            var_pen_k = float(cfg.w_var_quad) * smooth_bounded_quad(torch.abs(r_raw_k), knee=cfg.dn_quad_m)
            dn_semi_pen_k = float(cfg.w_dn_semivar) * smooth_bounded_quad(torch.relu(-r_raw_k - float(cfg.dn_tau)), knee=cfg.dn_quad_m)
            kurt4_pen_k = float(cfg.w_left_kurt4) * smooth_left_kurt4(torch.relu(-r_raw_k - float(cfg.kurt4_tau)), knee=cfg.kurt4_m)
            dd_info_k = compute_attached_dd_trajectory(net_ret_k, dd_init, dd_scale=cfg.dd_scale, maxdd_beta=cfg.maxdd_beta, ulcer_dur_alpha=cfg.ulcer_dur_alpha, ulcer_uw_scale=cfg.ulcer_uw_scale)
            dd_vel_pen_k = float(cfg.w_dd_step_vel) * (dd_info_k['dd_inc'] / bar_vol_target) * (dd_info_k['log_dd'] / max(float(cfg.dd_scale), 1e-4))
            cost_extra_pen_k = float(cfg.w_cost_extra) * (tot_cost_k / bar_vol_target)
            step_rew_k = r_bud_k - var_pen_k - dn_semi_pen_k - kurt4_pen_k - dd_vel_pen_k - cost_extra_pen_k - common_step_pen
            disc_step_sum_k = (step_rew_k * gam_pows.unsqueeze(0)).sum(dim=1)
            maxdd_pen_k = float(cfg.w_maxdd_softmax) * disc_sum * dd_info_k['softmax_dd_sq']
            ulcer_dur_pen_k = float(cfg.w_ulcer_dur) * disc_sum * dd_info_k['ulcer_dur']
            ep_traj_mix = ep_traj_mix + cw * (disc_step_sum_k - maxdd_pen_k - ulcer_dur_pen_k - to_budget_traj_pen)

        dro_obj = smooth_batch_dro_objective(ep_traj_mix, eta_dro=cfg.eta_dro, dro_alpha=cfg.dro_alpha, entropic_tau=cfg.dro_entropic_tau, smooth_mix=cfg.dro_smooth_mix)
        act_reg = float(action_reg_coef) * _exact_coin_sum(w_ex[:, -1] * w_ex[:, -1]).mean()
        return {'actor_loss': -dro_obj + act_reg}

    return _loss


def main() -> None:
    enforce_exact_fp32_cuda_v14()
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    splits4 = compute_crypto_fold_splits(b16.timestamps, REFITS)
    ecfg4 = CryptoEnvConfig(
        rebalance_bars=6, ema_alpha=0.28, deadband=0.008, vol_floor_rel=0.82, vol_power=0.80,
        corr_lam=0.35, squeeze_v6_mult=0.85, dd_throttle_start=0.018, dd_throttle_slope=8.0,
    )
    env4 = FastV15CryptoEnv(b16, env_cfg=ecfg4, reward_cfg=RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00), device='cpu', use_prem42_mkt_vol=True)

    b1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH)
    splits1 = compute_hourly_fold_splits(b1h.timestamps, REFITS)
    ecfg1 = EnvConfig1H(rebalance_bars=6, ema_alpha=0.22, deadband=0.010, vol_floor_rel=0.82, vol_power=0.80)
    env1 = Fast1HCryptoEnv(b1h, env_cfg=ecfg1, reward_cfg=RewardConfig1H(funding_reward_mult=0.85, w_cost_extra=1.20), device='cpu', use_prem168_mkt_vol=True)

    prev = json.loads((Path(__file__).resolve().parent / 'benchmark_r3_nonlinear_6fold.json').read_text())
    base_vols_4h = [f['ann_vol_pct'] / 100.0 for f in prev['full_proj_4h_6fold']['V15_FullProj_OddMLP']['folds']]
    base_vols_1h = [f['ann_vol_pct'] / 100.0 for f in prev['full_proj_1h_3fold']['ModeB_1h_FullProj_BrakeV1']['folds']]

    import roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.sweep_r3_scalefree_pareto as spmod

    # Baselines first
    lin4_base = run_4h_3fold_lin(b16, env4, splits4, {'V15_Base': None})['V15_Base']['mean_3fold']
    lin1_base = run_1h_3fold_lin(b1h, env1, splits1, {'ModeB_Base': None})['ModeB_Base']['mean_3fold']
    nl4_base = prev['full_proj_4h_6fold']['V15_FullProj_OddMLP']['mean_6fold']
    nl1_base = prev['full_proj_1h_3fold']['ModeB_1h_FullProj_BrakeV1']['mean_3fold']

    configs_4h = [
        ('G1_L2Tan_4h', 'l2_cs_tan', V17RewardConfig.for_4h(w_to_quad=0.022, to_quad_scale=0.032, w_to_budget=0.016, to_budget_ann=32.0, w_conc_hhi=0.55, hhi_free_frac=0.82, to_gross_floor=0.30)),
        ('G2_RawVolF_4h', 'raw_volfloor', V17RewardConfig.for_4h(w_to_quad=0.018, to_quad_scale=0.020, w_to_budget=0.024, to_budget_ann=22.0, w_conc_hhi=0.95, hhi_free_frac=0.84, w_vol_under=0.22, vol_under_floor=0.72)),
        ('G3_DetGNorm_4h', 'det_g_norm', V17RewardConfig.for_4h(w_to_quad=0.020, to_quad_scale=0.032, w_to_budget=0.018, to_budget_ann=32.0, w_conc_hhi=0.70, hhi_free_frac=0.83, to_gross_floor=0.35, w_vol_under=0.14, vol_under_floor=0.70)),
    ]
    configs_1h = [
        ('G1_L2Tan_1h', 'l2_cs_tan', V17RewardConfig.for_1h(w_to_quad=0.032, to_quad_scale=0.036, w_to_budget=0.0040, to_budget_ann=72.0, w_conc_hhi=0.10, hhi_free_frac=0.76, to_gross_floor=0.32)),
        ('G2_RawVolF_1h', 'raw_volfloor', V17RewardConfig.for_1h(w_to_quad=0.038, to_quad_scale=0.018, w_to_budget=0.010, to_budget_ann=28.0, w_conc_hhi=0.08, hhi_free_frac=0.74, w_vol_under=0.20, vol_under_floor=0.72)),
        ('G3_DetGNorm_1h', 'det_g_norm', V17RewardConfig.for_1h(w_to_quad=0.034, to_quad_scale=0.036, w_to_budget=0.0050, to_budget_ann=60.0, w_conc_hhi=0.10, hhi_free_frac=0.76, to_gross_floor=0.35, w_vol_under=0.14, vol_under_floor=0.70)),
    ]

    print('=== 4h TO-Guard Geometry A/B (LIN3 + NL6 FullProj) ===')
    print(f"  {'V15_Base':15s} | LIN3: 1x={lin4_base['sr_1x']:+.2f} 2x={lin4_base['sr_2x']:+.2f} BE={lin4_base['be_cost_mult']:4.1f}x vmMDD={lin4_base['vm_mdd_pct']:+.2f}% TO={lin4_base['ann_to_x']:4.1f}x ExK={lin4_base['excess_kurt_1x']:4.1f} | NL6(6/6,5/6): 1x={nl4_base['sr_1x']:+.2f} 2x={nl4_base['sr_2x']:+.2f} 3x={nl4_base['sr_3x']:+.2f} BE={nl4_base['be_cost_mult']:4.1f}x vmMDD={nl4_base['vm_mdd_pct']:+.2f}% TO={nl4_base['ann_to_x']:4.1f}x L4={nl4_base['left_tail_m4']:3.1f}")
    orig_fn = spmod.compute_v17_trajectory_loss
    res = {'4h': {'V15_Base': {'lin3': lin4_base, 'nl6': nl4_base}}, '1h': {'ModeB_Base': {'lin3': lin1_base, 'nl3': nl1_base}}}
    for name, mode, cfg in configs_4h:
        spmod.compute_v17_trajectory_loss = make_geom_loss_fn(mode)
        lm = run_4h_3fold_lin(b16, env4, splits4, {'V15_Base': None, name: cfg})[name]['mean_3fold']
        nr = _eval_4h_nonlin_cfg(b16, env4, ecfg4, splits4, cfg, base_vols_4h)
        nm = nr['mean']
        res['4h'][name] = {'lin3': lm, 'nl6': nm, 'pos1x': nr['pos1x'], 'pos2x': nr['pos2x']}
        print(f"  {name:15s} | LIN3: 1x={lm['sr_1x']:+.2f} 2x={lm['sr_2x']:+.2f} BE={lm['be_cost_mult']:4.1f}x vmMDD={lm['vm_mdd_pct']:+.2f}% TO={lm['ann_to_x']:4.1f}x ExK={lm['excess_kurt_1x']:4.1f} | NL6({nr['pos1x']}/6,{nr['pos2x']}/6): 1x={nm['sr_1x']:+.2f} 2x={nm['sr_2x']:+.2f} 3x={nm['sr_3x']:+.2f} BE={nm['be_cost_mult']:4.1f}x vmMDD={nm['vm_mdd_pct']:+.2f}% TO={nm['ann_to_x']:4.1f}x L4={nm['left_tail_m4']:3.1f}")

    print('\n=== 1h TO-Guard Geometry A/B (LIN3 + NL3 FullProj BrakeV2) ===')
    print(f"  {'ModeB_Base':15s} | LIN3: 1x={lin1_base['sr_1x']:+.2f} 2x={lin1_base['sr_2x']:+.2f} 3x={lin1_base['sr_3x']:+.2f} BE={lin1_base['be_cost_mult']:3.1f}x vmMDD={lin1_base['vm_mdd_pct']:+.2f}% TO={lin1_base['ann_to_x']:5.1f}x L4={lin1_base['left_tail_m4']:4.1f} | NL3(3/3,1/3): 1x={nl1_base['sr_1x']:+.2f} 2x={nl1_base['sr_2x']:+.2f} 3x={nl1_base['sr_3x']:+.2f} BE={nl1_base['be_cost_mult']:3.1f}x vmMDD={nl1_base['vm_mdd_pct']:+.2f}% TO={nl1_base['ann_to_x']:5.1f}x L4={nl1_base['left_tail_m4']:4.1f}")
    for name, mode, cfg in configs_1h:
        spmod.compute_v17_trajectory_loss = make_geom_loss_fn(mode)
        lm = run_1h_3fold_lin(b1h, env1, splits1, {'ModeB_Base': None, name: cfg})[name]['mean_3fold']
        nr = _eval_1h_nonlin_cfg(b1h, env1, ecfg1, splits1, cfg, base_vols_1h)
        nm = nr['mean']
        res['1h'][name] = {'lin3': lm, 'nl3': nm, 'pos1x': nr['pos1x'], 'pos2x': nr['pos2x']}
        print(f"  {name:15s} | LIN3: 1x={lm['sr_1x']:+.2f} 2x={lm['sr_2x']:+.2f} 3x={lm['sr_3x']:+.2f} BE={lm['be_cost_mult']:3.1f}x vmMDD={lm['vm_mdd_pct']:+.2f}% TO={lm['ann_to_x']:5.1f}x L4={lm['left_tail_m4']:4.1f} | NL3({nr['pos1x']}/3,{nr['pos2x']}/3): 1x={nm['sr_1x']:+.2f} 2x={nm['sr_2x']:+.2f} 3x={nm['sr_3x']:+.2f} BE={nm['be_cost_mult']:3.1f}x vmMDD={nm['vm_mdd_pct']:+.2f}% TO={nm['ann_to_x']:5.1f}x L4={nm['left_tail_m4']:4.1f}")

    spmod.compute_v17_trajectory_loss = orig_fn
    out_path = Path(__file__).resolve().parent / 'test_r3_to_geometry_ab.json'
    out_path.write_text(json.dumps(res, indent=2), encoding='utf-8')
    print(f'\nSaved -> {out_path}')


if __name__ == '__main__':
    main()
