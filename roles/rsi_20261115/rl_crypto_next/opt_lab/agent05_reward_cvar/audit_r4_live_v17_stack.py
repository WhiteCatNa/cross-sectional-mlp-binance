"""Round 4A: Full-Stack Live-V17 & 1h Mode B v2 Production Actor+Critic Gradient, Horizon, Universe-N & Timing Audit.

Audits the EXACT live production modules WITHOUT modifying frozen V17 defaults:
  1. Live V17 4h (`EquivariantV17GrandActor` + `EvenQuantileCritic10V17` + `FastV17CryptoEnv` + `project_weights_v17_torch`
     + `v17_cvar_shac_actor_critic_update`) across:
       - Variable universe sizes: `N=12`, `N=16` (u16), `N=36` (u60 SubUniverseCoinDropout) -> measures `to_quad` `1/n_alive` scaling!
       - Variable horizons: `H=24 reb=6` (Fam0/1/2) vs `H=36 reb=9 g_max=0.45` (Fam3)!
       - Normal vs `-30%` single-coin crash spike!
       - Post-training `probe_v17_grand_invariants == 0.00e+00`, 3-group grad norms (`odd/even/sub`),
         critic 10-quantile non-crossing rate & Bellman calibration, and exact wall-clock overhead vs V15!
  2. Live 1h Mode B v2 (`StreamNorm1HActor` + `CVaR1HCritic` + `Fast1HCryptoEnv` + `project_weights_1h_torch`
     + `compute_1h_squeeze_trigger_v2_torch` + `v17_cvar_shac_actor_critic_update`)!
  3. Antithetic-pair exact invariance check of `smooth_batch_dro_objective` (matching `pipe.aug.pair_antithetic_tensor`).
"""
from __future__ import annotations

import copy
import json
import math
import time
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
    build_1h_actor,
    build_1h_critic,
    probe_1h_equivariance,
    project_weights_1h_torch,
    reward_step_1h_torch,
)
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import RewardStateV13
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    FastV15CryptoEnv,
    RewardConfigV15,
    reward_step_v15_torch,
)
from roles.rsi_20261115.rl_crypto_next.models_v17_gpu import (
    CVaRSHACConfigV17,
    FastV17CryptoEnv,
    build_v17_actor,
    build_v17_critic,
    enforce_exact_fp32_v17,
    probe_v17_grand_invariants,
    project_weights_v17_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import (
    V17RewardConfig,
    compute_v17_trajectory_loss,
    smooth_batch_dro_objective,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_shac_adapter import (
    compute_1h_squeeze_trigger_v2_torch,
    v17_cvar_shac_actor_critic_update,
)
from roles.rsi_20261115.rl_crypto_next.train_v17_gpu import V17_FAMILIES


def _audit_variable_n_and_horizon() -> dict:
    """Measure exact per-term gradient ratios across N in {12, 16, 36} and H in {24, 36} under V17RewardConfig.for_4h()."""
    cfg = V17RewardConfig.for_4h()
    results = {}
    for label, N_alive, H, inject_crash in [
        ('N12_H24_normal', 12, 24, False),
        ('N16_H24_normal', 16, 24, False),
        ('N36_H24_normal', 36, 24, False),
        ('N16_H36_normal', 16, 36, False),
        ('N36_H36_normal', 36, 36, False),
        ('N16_H24_crash30', 16, 24, True),
        ('N36_H24_crash30', 36, 24, True),
    ]:
        B = 16
        N = max(N_alive, 16)
        g = torch.Generator().manual_seed(404)
        alive = torch.zeros((B, H, N))
        alive[:, :, :N_alive] = 1.0
        # Target constant 14% ann vol across any N_alive => per-coin weight ~ 1 / sqrt(N_alive)
        raw_w = torch.randn((B, H, N), generator=g) * alive
        raw_w = (raw_w - raw_w.sum(dim=-1, keepdim=True) / float(N_alive)) * alive
        vol_ref = torch.full((B, H, N), 0.022)
        v6 = vol_ref * (0.85 + 0.55 * torch.rand((B, H, N), generator=g))
        cov = torch.eye(N).view(1, 1, N, N).expand(B, H, N, N) * (0.022 ** 2)
        # Scale raw_w to exact ~0.85 * target_vol_ann regardless of N_alive!
        p_vol = torch.sqrt((raw_w * raw_w * (0.022 ** 2)).sum(dim=-1, keepdim=True).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
        w_exec = (raw_w * (0.12 / p_vol)).detach().requires_grad_(True)
        # Realistic rebalance rotation every 6 bars
        w_prev = torch.cat([w_exec[:, :1].detach(), w_exec[:, :-1].detach()], dim=1)
        ret = torch.randn((B, H, N), generator=g) * 0.022 * alive
        if inject_crash:
            ret = ret.clone()
            ret[:, H // 2, 0] = -0.30 * torch.sign(w_exec[:, H // 2, 0].detach() + 1e-6)
        fund = torch.randn((B, H, N), generator=g) * 0.0002 * alive
        mkt_beta = torch.ones((B, H, N))
        dd_init = torch.full((B,), 0.018)
        m_mkt = torch.ones((B, H))

        out = compute_v17_trajectory_loss(
            w_exec, w_prev, ret, fund, vol_ref, v6, mkt_beta, cov, alive, dd_init, cfg,
            gamma=0.985, m_mkt_seq=m_mkt, return_components=True,
        )
        comps = out['components']
        g_rbud = float(torch.autograd.grad(comps['r_bud'].mean(), w_exec, retain_graph=True)[0].norm().item())
        ratios = {'r_bud_grad_norm': round(g_rbud, 5)}
        for k in ('to_quad_pen', 'to_budget_pen', 'maxdd_softmax_pen', 'ulcer_dur_pen', 'left_kurt4_pen', 'idio_tail4_pen', 'sq_roll_pen', 'conc_hhi_pen'):
            gn = float(torch.autograd.grad(comps[k].mean(), w_exec, retain_graph=True)[0].norm().item())
            ratios[k] = round(gn / max(g_rbud, 1e-12), 4)
        gn_tot = float(torch.autograd.grad(out['actor_loss'], w_exec, retain_graph=False)[0].norm().item())
        ratios['actor_loss_vs_rbud'] = round(gn_tot / max(g_rbud, 1e-12), 4)
        results[label] = ratios
    return results


def _audit_live_v17_4h_training(b16, split) -> dict:
    """Run 8 real training iterations of EquivariantV17GrandActor + EvenQuantileCritic10V17 on u16 (Fam0 & Fam3)."""
    ecfg = CryptoEnvConfig(
        rebalance_bars=6, ema_alpha=0.28, deadband=0.008, vol_floor_rel=0.82, vol_power=0.80,
        corr_lam=0.35, squeeze_v6_mult=0.85, dd_throttle_start=0.018, dd_throttle_slope=8.0,
    )
    v17_rcfg = V17RewardConfig.for_4h()
    env_v17 = FastV17CryptoEnv(b16, env_cfg=ecfg, reward_cfg=v17_rcfg, device='cpu')
    env_v15 = FastV15CryptoEnv(b16, env_cfg=ecfg, reward_cfg=RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00), device='cpu', use_prem42_mkt_vol=True)

    # Compare Fam0 (H=24 reb=6) and Fam3 (H=36 reb=9 g_max=0.45)
    fam_reports = {}
    for fam_idx in (0, 3):
        spec = V17_FAMILIES[fam_idx]
        sc = spec.build_shac_cfg(CVaRSHACConfigV17())
        # Compact fast CPU batch/iters (exact same model architecture & parameter count!)
        B, H, reb, n_it = 8, int(spec.horizon), int(spec.rebalance_bars), 6
        ecfg_f = CryptoEnvConfig(
            rebalance_bars=reb, ema_alpha=0.28, deadband=0.008, vol_floor_rel=0.82, vol_power=0.80,
            corr_lam=0.35, squeeze_v6_mult=0.85, dd_throttle_start=0.018, dd_throttle_slope=8.0,
        )
        torch.manual_seed(410 + fam_idx)
        actor = build_v17_actor(sc, device='cpu').train()
        critic = build_v17_critic(sc, device='cpu').train()
        target_critic = copy.deepcopy(critic).eval()
        for p in target_critic.parameters():
            p.requires_grad_(False)
        odd_p, even_p, sub_p = actor.param_groups_v15()
        opt_a = torch.optim.AdamW([
            {'params': odd_p, 'lr': 4.5e-4, 'weight_decay': 2e-4},
            {'params': even_p, 'lr': 4.5e-4 * 2.5, 'weight_decay': 2e-4},
            {'params': sub_p, 'lr': 4.5e-4 * 4.0, 'weight_decay': 2e-4},
        ])
        opt_c = torch.optim.AdamW(critic.parameters(), lr=8e-4, weight_decay=2e-4)

        g_cpu = torch.Generator().manual_seed(420 + fam_idx)
        t_lo, t_hi = split.train_start + 1, split.train_end - H - 2
        c_losses, a_losses, to_ests, dds = [], [], [], []
        g_norms_odd, g_norms_even, g_norms_sub = [], [], []
        t0 = time.perf_counter()
        for it in range(n_it):
            t_starts = torch.randint(t_lo, t_hi, (B,), generator=g_cpu)
            w_prev = torch.zeros((B, env_v17.N))
            dw_last = torch.zeros_like(w_prev)
            dd_init = torch.full((B,), 0.018)
            eq_tr, pk_tr = 1.0 - dd_init, torch.ones(B)
            opt_a.zero_grad(set_to_none=True)
            w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l, bo, be = ([] for _ in range(12))
            for h_s in range(H):
                t_o = t_starts + h_s
                t_r = torch.clamp(t_o + 1, max=env_v17.T - 1)
                al = env_v17.alive[t_o].float()
                cov_t = env_v17.cov_shrunk[t_o]
                eq_dd = torch.clamp(1.0 - eq_tr / pk_tr.clamp(min=1e-4), min=0.0)
                p_var = torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev)
                p_vol = torch.sqrt(p_var.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
                so, se = env_v17.build_obs_fast(t_o, w_prev, dw_last, eq_dd, p_vol, h_s)
                if (h_s % reb) == 0:
                    mu, _ = actor(so, se)
                    w_exec = project_weights_v17_torch(
                        mu, w_prev, al, env_v17.v_eff[t_o], cov_t, env_v17.p_corr[t_o],
                        env_v17.mkt_beta[t_o], eq_dd, env_v17.X_odd[t_o, :, 3], env_v17.X_odd[t_o, :, 4],
                        env_v17.X_even[t_o, :, 8], env_v17.v_ratio[t_o], ecfg_f, actor=actor,
                        brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75,
                        m_mkt_t=env_v17.m_mkt[t_o], ema_alpha_override=1.0 if h_s == 0 else None, apply_deadband=(h_s > 0),
                    )
                    dw_last = (w_exec - w_prev).detach() if h_s == 0 else (w_exec - w_prev)
                else:
                    w_exec = w_prev * al
                w_pr = w_exec.detach() if h_s == 0 else w_prev
                w_ex_l.append(w_exec); w_pr_l.append(w_pr); ret_l.append(env_v17.ret1[t_r]); fnd_l.append(env_v17.funding[t_r])
                vr_l.append(env_v17.vol_ref[t_o]); v6_l.append(env_v17.v6[t_o]); mb_l.append(env_v17.mkt_beta[t_o])
                cov_l.append(cov_t); al_l.append(al); mm_l.append(env_v17.m_mkt[t_o])
                bo.append(so.detach()); be.append(se.detach())
                with torch.no_grad():
                    nr = (w_exec * env_v17.ret1[t_r] - w_exec * env_v17.funding[t_r]).sum(dim=-1)
                    eq_tr = torch.clamp(eq_tr * (1.0 + nr), min=0.05)
                    pk_tr = torch.maximum(pk_tr, eq_tr)
                w_prev = w_exec

            t_term = torch.clamp(t_starts + H, max=env_v17.T - 1)
            p_vol_t = torch.sqrt(torch.einsum('bi,bij,bj->b', w_prev, env_v17.cov_shrunk[t_term], w_prev).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
            upd = v17_cvar_shac_actor_critic_update(
                actor=actor, critic=critic, target_critic=target_critic, opt_a=opt_a, opt_c=opt_c,
                param_groups_clip=(odd_p, even_p, sub_p),
                w_exec_seq=torch.stack(w_ex_l, dim=1), w_prev_seq=torch.stack(w_pr_l, dim=1),
                ret_seq=torch.stack(ret_l, dim=1), funding_seq=torch.stack(fnd_l, dim=1),
                vol_ref_seq=torch.stack(vr_l, dim=1), v6_seq=torch.stack(v6_l, dim=1),
                mkt_beta_seq=torch.stack(mb_l, dim=1), cov_seq=torch.stack(cov_l, dim=1),
                alive_seq=torch.stack(al_l, dim=1), dd_init=dd_init, buf_odd=bo, buf_even=be,
                build_term_obs_fn=lambda dd_att: env_v17.build_obs_fast(t_term, w_prev, dw_last, dd_att, p_vol_t, H),
                v17_cfg=v17_rcfg, gamma=0.985, critic_epochs=2, m_mkt_seq=torch.stack(mm_l, dim=1),
                progress=float(it) / max(n_it - 1, 1),
            )
            a_losses.append(upd['actor_loss']); c_losses.append(upd['critic_loss'])
            to_ests.append(upd['ann_to_est_mean']); dds.append(upd['final_eq_dd_mean'])
            def _gn(ps):
                vs = [p.grad.detach().norm().item() ** 2 for p in ps if p.grad is not None]
                return math.sqrt(sum(vs)) if vs else 0.0
            g_norms_odd.append(_gn(odd_p)); g_norms_even.append(_gn(even_p)); g_norms_sub.append(_gn(sub_p))
        ms_per_iter = (time.perf_counter() - t0) * 1000.0 / n_it

        # Post-training exact FP32 equivariance + critic quantile crossing audit!
        probe = probe_v17_grand_invariants(actor, critic, device='cpu', n_coins_list=(12, 16), seq_len=8, lambda_cvar=0.32)
        with torch.no_grad():
            q_pred = critic(bo[0], be[0])  # [B, 10]
            q_cross_rate = float((q_pred[:, 1:] < q_pred[:, :-1]).float().mean().item())
            q_mean, q_std = float(q_pred.mean().item()), float(q_pred.std().item())

        fam_reports[spec.name] = {
            'H': H, 'reb': reb, 'ms_per_iter_cpu': round(ms_per_iter, 1),
            'actor_loss_start_end': [round(a_losses[0], 3), round(a_losses[-1], 3)],
            'critic_loss_start_end': [round(c_losses[0], 3), round(c_losses[-1], 3)],
            'ann_to_est_start_end': [round(to_ests[0], 1), round(to_ests[-1], 1)],
            'mean_grad_norm_odd_even_sub': [round(float(np.mean(g_norms_odd)), 3), round(float(np.mean(g_norms_even)), 3), round(float(np.mean(g_norms_sub)), 3)],
            'post_train_exact_fp32_zero': bool(probe['exact_fp32_zero']),
            'post_train_mu_odd_err': float(probe['mu_sign_odd_snap_max_err']),
            'post_train_q10_even_err': float(probe['q10_sign_even_max_err']),
            'post_train_dead_leak': float(probe['dead_coin_leak_actor_max_err']),
            'critic_q_crossing_rate': round(q_cross_rate, 4),
            'critic_q_mean_std': [round(q_mean, 3), round(q_std, 3)],
        }

    # Measure pure V15 reward vs V17.5 loss compute wall-clock overhead on identical tensors (B=16, H=24, N=16)
    B_t, H_t, N_t = 16, 24, 16
    g = torch.Generator().manual_seed(999)
    w_s = (torch.randn((B_t, H_t, N_t), generator=g) * 0.04).requires_grad_(True)
    wp_s = torch.cat([w_s[:, :1].detach(), w_s[:, :-1].detach()], dim=1)
    r_s = torch.randn((B_t, H_t, N_t), generator=g) * 0.02
    f_s = torch.randn((B_t, H_t, N_t), generator=g) * 0.0002
    vr_s = torch.full((B_t, H_t, N_t), 0.02)
    v6_s = torch.full((B_t, H_t, N_t), 0.022)
    mb_s = torch.ones((B_t, H_t, N_t))
    cv_s = torch.eye(N_t).view(1, 1, N_t, N_t).expand(B_t, H_t, N_t, N_t) * (0.02 ** 2)
    al_s = torch.ones((B_t, H_t, N_t))
    dd_s = torch.full((B_t,), 0.015)
    v15_rcfg = RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00)

    # Warmup + time V15 step loop
    for _ in range(2):
        st = RewardStateV13(equity=1.0 - dd_s, peak=torch.ones(B_t), ema_dd=dd_s, c_pnl_hist=torch.zeros((B_t, 6, N_t)), c_scale2_hist=torch.zeros((B_t, 6, N_t)), hist_ptr=0)
        tot = torch.zeros(B_t)
        for h in range(H_t):
            rw, st = reward_step_v15_torch(st, w_s[:, h], wp_s[:, h], r_s[:, h], f_s[:, h], vr_s[:, h], v6_s[:, h], mb_s[:, h], cv_s[:, h], al_s[:, h], v15_rcfg)
            tot = tot + rw
        tot.mean().backward(); w_s.grad = None
    t0 = time.perf_counter()
    for _ in range(15):
        st = RewardStateV13(equity=1.0 - dd_s, peak=torch.ones(B_t), ema_dd=dd_s, c_pnl_hist=torch.zeros((B_t, 6, N_t)), c_scale2_hist=torch.zeros((B_t, 6, N_t)), hist_ptr=0)
        tot = torch.zeros(B_t)
        for h in range(H_t):
            rw, st = reward_step_v15_torch(st, w_s[:, h], wp_s[:, h], r_s[:, h], f_s[:, h], vr_s[:, h], v6_s[:, h], mb_s[:, h], cv_s[:, h], al_s[:, h], v15_rcfg)
            tot = tot + rw
        tot.mean().backward(); w_s.grad = None
    ms_v15 = (time.perf_counter() - t0) * 1000.0 / 15.0

    # Warmup + time vectorized V17.5 loss
    for _ in range(2):
        compute_v17_trajectory_loss(w_s, wp_s, r_s, f_s, vr_s, v6_s, mb_s, cv_s, al_s, dd_s, v17_rcfg)['actor_loss'].backward()
        w_s.grad = None
    t0 = time.perf_counter()
    for _ in range(15):
        compute_v17_trajectory_loss(w_s, wp_s, r_s, f_s, vr_s, v6_s, mb_s, cv_s, al_s, dd_s, v17_rcfg)['actor_loss'].backward()
        w_s.grad = None
    ms_v17 = (time.perf_counter() - t0) * 1000.0 / 15.0

    return {
        'families': fam_reports,
        'loss_timing_b16_h24_cpu_ms': {
            'v15_step_loop_ms': round(ms_v15, 2),
            'v17p5_vectorized_3cost_ms': round(ms_v17, 2),
            'speedup_v15_over_v17': round(ms_v15 / max(ms_v17, 1e-6), 2),
        },
    }


def _audit_live_1h_training(b1h, split) -> dict:
    """Run 6 real training iterations of StreamNorm1HActor + CVaR1HCritic + BrakeV2 + V17.5 1h adapter."""
    ecfg1 = EnvConfig1H(rebalance_bars=6, ema_alpha=0.22, deadband=0.010, vol_floor_rel=0.82, vol_power=0.80)
    env1 = Fast1HCryptoEnv(b1h, env_cfg=ecfg1, reward_cfg=RewardConfig1H(funding_reward_mult=0.85, w_cost_extra=1.20), device='cpu', use_prem168_mkt_vol=True)
    scfg = CVaRSHACConfig1H(d_model=32, d_critic=32)
    v17_1h = V17RewardConfig.for_1h()
    torch.manual_seed(510)
    actor = build_1h_actor(scfg, b1h.odd_names, b1h.even_names, device='cpu').train()
    critic = build_1h_critic(scfg, b1h.odd_names, b1h.even_names, device='cpu').train()
    target_critic = copy.deepcopy(critic).eval()
    for p in target_critic.parameters():
        p.requires_grad_(False)
    odd_p, even_p, sub_p = actor.param_groups_1h()
    opt_a = torch.optim.AdamW([
        {'params': odd_p, 'lr': 4.5e-4, 'weight_decay': 2e-4},
        {'params': even_p, 'lr': 4.5e-4 * 2.5, 'weight_decay': 2e-4},
        {'params': sub_p, 'lr': 4.5e-4 * 4.0, 'weight_decay': 2e-4},
    ])
    opt_c = torch.optim.AdamW(critic.parameters(), lr=8e-4, weight_decay=2e-4)

    B, H, reb, n_it = 8, 24, 6, 6
    g_cpu = torch.Generator().manual_seed(520)
    t_lo, t_hi = split.train_start + 1, split.train_end - H - 2
    a_losses, c_losses, to_ests = [], [], []
    t0 = time.perf_counter()
    for it in range(n_it):
        t_starts = torch.randint(t_lo, t_hi, (B,), generator=g_cpu)
        w_prev = torch.zeros((B, env1.N))
        dw_last = torch.zeros_like(w_prev)
        dd_init = torch.full((B,), 0.015)
        eq_tr, pk_tr = 1.0 - dd_init, torch.ones(B)
        opt_a.zero_grad(set_to_none=True)
        w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l, bo, be = ([] for _ in range(12))
        for h_s in range(H):
            t_o = t_starts + h_s
            t_r = torch.clamp(t_o + 1, max=env1.T - 1)
            al = env1.alive[t_o].float()
            cov_t = env1.cov_shrunk[t_o]
            eq_dd = torch.clamp(1.0 - eq_tr / pk_tr.clamp(min=1e-4), min=0.0)
            p_vol = torch.sqrt(torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR_1H))
            so, se = env1.build_obs_fast(t_o, w_prev, dw_last, eq_dd, p_vol, h_s)
            if (h_s % reb) == 0:
                mu, _ = actor(so, se)
                w_exec = project_weights_1h_torch(
                    mu, w_prev, al, env1.v_eff[t_o], cov_t, env1.p_corr[t_o], env1.mkt_beta[t_o],
                    eq_dd, env1.mom6[t_o], env1.mom24[t_o], env1.oi_d24[t_o], env1.v_ratio[t_o], ecfg1,
                    brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75,
                    m_mkt_t=env1.m_mkt[t_o], ema_alpha_override=1.0 if h_s == 0 else None, apply_deadband=(h_s > 0),
                )
                dw_last = (w_exec - w_prev).detach() if h_s == 0 else (w_exec - w_prev)
            else:
                trig = compute_1h_squeeze_trigger_v2_torch(w_prev, env1.mom6[t_o], env1.mom24[t_o], env1.oi_d24[t_o], env1.v_ratio[t_o])
                w_exec = torch.where(trig > 0.18, 0.68 * (w_prev * (1.0 - 0.35 * trig)) + 0.32 * w_prev, w_prev) * al
            w_pr = w_exec.detach() if h_s == 0 else w_prev
            w_ex_l.append(w_exec); w_pr_l.append(w_pr); ret_l.append(env1.ret1[t_r]); fnd_l.append(env1.funding[t_r])
            vr_l.append(env1.vol_ref[t_o]); v6_l.append(env1.v6[t_o]); mb_l.append(env1.mkt_beta[t_o])
            cov_l.append(cov_t); al_l.append(al); mm_l.append(env1.m_mkt[t_o])
            bo.append(so.detach()); be.append(se.detach())
            with torch.no_grad():
                nr = (w_exec * env1.ret1[t_r] - w_exec * env1.funding[t_r]).sum(dim=-1)
                eq_tr = torch.clamp(eq_tr * (1.0 + nr), min=0.05)
                pk_tr = torch.maximum(pk_tr, eq_tr)
            w_prev = w_exec

        t_term = torch.clamp(t_starts + H, max=env1.T - 1)
        p_vol_t = torch.sqrt(torch.einsum('bi,bij,bj->b', w_prev, env1.cov_shrunk[t_term], w_prev).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR_1H))
        upd = v17_cvar_shac_actor_critic_update(
            actor=actor, critic=critic, target_critic=target_critic, opt_a=opt_a, opt_c=opt_c,
            param_groups_clip=(odd_p, even_p, sub_p),
            w_exec_seq=torch.stack(w_ex_l, dim=1), w_prev_seq=torch.stack(w_pr_l, dim=1),
            ret_seq=torch.stack(ret_l, dim=1), funding_seq=torch.stack(fnd_l, dim=1),
            vol_ref_seq=torch.stack(vr_l, dim=1), v6_seq=torch.stack(v6_l, dim=1),
            mkt_beta_seq=torch.stack(mb_l, dim=1), cov_seq=torch.stack(cov_l, dim=1),
            alive_seq=torch.stack(al_l, dim=1), dd_init=dd_init, buf_odd=bo, buf_even=be,
            build_term_obs_fn=lambda dd_att: env1.build_obs_fast(t_term, w_prev, dw_last, dd_att, p_vol_t, H),
            v17_cfg=v17_1h, gamma=0.992, critic_epochs=2, m_mkt_seq=torch.stack(mm_l, dim=1),
            progress=float(it) / max(n_it - 1, 1),
        )
        a_losses.append(upd['actor_loss']); c_losses.append(upd['critic_loss']); to_ests.append(upd['ann_to_est_mean'])
    ms_per_iter = (time.perf_counter() - t0) * 1000.0 / n_it
    probe1 = probe_1h_equivariance(actor, critic, device='cpu', n_coins_list=(16,), lambda_cvar=0.30)
    return {
        'ms_per_iter_cpu': round(ms_per_iter, 1),
        'actor_loss_start_end': [round(a_losses[0], 3), round(a_losses[-1], 3)],
        'critic_loss_start_end': [round(c_losses[0], 3), round(c_losses[-1], 3)],
        'ann_to_est_start_end': [round(to_ests[0], 1), round(to_ests[-1], 1)],
        'post_train_exact_fp32_zero': bool(probe1['exact_fp32_zero']),
        'post_train_mu_odd_err': float(probe1['mu_sign_odd_max_err']),
        'post_train_q10_even_err': float(probe1['q10_sign_even_max_err']),
    }


def _audit_antithetic_dro_invariance() -> dict:
    """Verify smooth_batch_dro_objective is identically invariant to Rao-Blackwellized antithetic pair duplication!"""
    g = torch.Generator().manual_seed(777)
    v_half = torch.randn(8, generator=g) * 4.0 - 1.5
    v_pair = torch.cat([v_half, v_half], dim=0)
    o_half = float(smooth_batch_dro_objective(v_half, eta_dro=0.15, dro_alpha=0.25, entropic_tau=0.60, smooth_mix=0.50).item())
    o_pair = float(smooth_batch_dro_objective(v_pair, eta_dro=0.15, dro_alpha=0.25, entropic_tau=0.60, smooth_mix=0.50).item())
    return {
        'obj_single_B8': round(o_half, 6),
        'obj_antithetic_B16': round(o_pair, 6),
        'abs_diff': abs(o_half - o_pair),
    }


def main() -> None:
    enforce_exact_fp32_v17()
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    splits4 = compute_crypto_fold_splits(b16.timestamps, REFITS)
    b1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH)
    splits1 = compute_hourly_fold_splits(b1h.timestamps, REFITS)

    res = {
        'variable_n_and_horizon_grad_audit': _audit_variable_n_and_horizon(),
        'antithetic_dro_invariance': _audit_antithetic_dro_invariance(),
        'live_v17_4h_prod_stack': _audit_live_v17_4h_training(b16, splits4[0]),
        'live_1h_modeb_v2_prod_stack': _audit_live_1h_training(b1h, splits1[0]),
    }
    out_path = Path(__file__).resolve().parent / 'audit_r4_live_v17_stack.json'
    out_path.write_text(json.dumps(res, indent=2), encoding='utf-8')

    print('=== Round 4A: Variable-N (u16 vs u60) & Variable-H (24 vs 36) Gradient Audit ===')
    for k, d in res['variable_n_and_horizon_grad_audit'].items():
        print(f"  {k:16s}: tot={d['actor_loss_vs_rbud']:.2f} toQ={d['to_quad_pen']:.3f} toB={d['to_budget_pen']:.3f} maxdd={d['maxdd_softmax_pen']:.3f} ulc={d['ulcer_dur_pen']:.3f} k4={d['left_kurt4_pen']:.3f} idio4={d['idio_tail4_pen']:.3f} hhi={d['conc_hhi_pen']:.3f}")
    print('\n=== Antithetic DRO Pair Invariance ===', res['antithetic_dro_invariance'])
    print('\n=== Live V17 4h Production Actor+Critic Training Audit ===')
    for fk, fd in res['live_v17_4h_prod_stack']['families'].items():
        print(f"  {fk}: H={fd['H']} reb={fd['reb']} ms/it={fd['ms_per_iter_cpu']} exact0={fd['post_train_exact_fp32_zero']} aLoss={fd['actor_loss_start_end']} cLoss={fd['critic_loss_start_end']} TO={fd['ann_to_est_start_end']} qCross={fd['critic_q_crossing_rate']} gNorms={fd['mean_grad_norm_odd_even_sub']}")
    print('  Timing (B=16, H=24):', res['live_v17_4h_prod_stack']['loss_timing_b16_h24_cpu_ms'])
    print('\n=== Live 1h Mode B v2 Production Actor+Critic Training Audit ===')
    print(' ', res['live_1h_modeb_v2_prod_stack'])
    print(f'\nSaved -> {out_path}')


if __name__ == '__main__':
    main()
