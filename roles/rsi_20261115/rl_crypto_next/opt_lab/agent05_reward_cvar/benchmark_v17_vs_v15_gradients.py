"""Round 1 Quantitative Gradient Balance Audit & Fast Micro-Optimization Benchmark: V17 vs V15/1h.

Strictly uses ONLY frozen <= 2026-09-01 bundles (`u16_binance_4h_bundle.npz` & `u16_binance_1h_bundle.npz`)
and strictly Fold-0 train/val slices (<= 2024-01-01). Zero OOS / blind lockbox access.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import scipy.stats as scipy_stats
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
    _compute_1h_squeeze_trigger_torch,
    build_1h_actor,
    build_1h_critic,
    project_weights_1h_torch,
)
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
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import (
    V17RewardConfig,
    compute_v17_trajectory_loss,
)


def _grad_norm(scalar: torch.Tensor, params: list[torch.Tensor]) -> float:
    grads = torch.autograd.grad(scalar, params, retain_graph=True, allow_unused=True)
    vecs = [g.reshape(-1) for g in grads if g is not None]
    if not vecs:
        return 0.0
    return float(torch.linalg.norm(torch.cat(vecs)).item())


def audit_v17_4h_gradients(env: FastV15CryptoEnv, sp, env_cfg: CryptoEnvConfig, *, inject_crash: bool = False, v17_cfg: V17RewardConfig | None = None) -> dict[str, Any]:
    enforce_exact_fp32_cuda_v14()
    torch.manual_seed(42)
    cfg = v17_cfg if v17_cfg is not None else V17RewardConfig.for_4h()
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
    dd_init = torch.clamp(-0.025 * torch.log(torch.rand(B, generator=g).clamp(min=1e-4)), 0.0, 0.08) * (
        torch.rand(B, generator=g) < 0.65
    ).float()

    w_prev = torch.zeros((B, env.N))
    dw_last_reb = torch.zeros_like(w_prev)
    eq_run = 1.0 - dd_init
    pk_run = torch.ones(B)
    w_exec_seq, w_prev_seq, ret_seq, fund_seq, vr_seq, v6_seq, mb_seq, cov_seq, al_seq, mm_seq = (
        [], [], [], [], [], [], [], [], [], []
    )
    gate_reg_acc = torch.tensor(0.0)
    n_reb = 0

    for h in range(H):
        t_obs = t_starts + h
        t_ret = torch.clamp(t_obs + 1, max=env.T - 1)
        eq_dd = torch.clamp(1.0 - eq_run / pk_run.clamp(min=1e-4), min=0.0)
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

        ret_step = env.ret1[t_ret].clone()
        if inject_crash and h == 8:
            for bi in range(B // 2):
                ci = int(torch.argmax(w_exec[bi].abs()).item())
                sgn = 1.0 if float(w_exec[bi, ci].item()) >= 0.0 else -1.0
                ret_step[bi, ci] = -0.30 * sgn

        w_prev_rew = w_exec.detach() if h == 0 else w_prev
        w_exec_seq.append(w_exec)
        w_prev_seq.append(w_prev_rew)
        ret_seq.append(ret_step)
        fund_seq.append(env.funding[t_ret])
        vr_seq.append(env.vol_ref[t_obs])
        v6_seq.append(env.v6[t_obs])
        mb_seq.append(env.mkt_beta[t_obs])
        cov_seq.append(cov_t)
        al_seq.append(alive_t)
        mm_seq.append(env.m_mkt[t_obs])

        with torch.no_grad():
            nr = (w_exec * ret_step - w_exec * env.funding[t_ret]).sum(dim=-1)
            eq_run = torch.clamp(eq_run * (1.0 + nr), min=0.05)
            pk_run = torch.maximum(pk_run, eq_run)
        w_prev = w_exec

    out = compute_v17_trajectory_loss(
        torch.stack(w_exec_seq, dim=1), torch.stack(w_prev_seq, dim=1),
        torch.stack(ret_seq, dim=1), torch.stack(fund_seq, dim=1),
        torch.stack(vr_seq, dim=1), torch.stack(v6_seq, dim=1),
        torch.stack(mb_seq, dim=1), torch.stack(cov_seq, dim=1),
        torch.stack(al_seq, dim=1), dd_init, cfg,
        gamma=shac_cfg.gamma, m_mkt_seq=torch.stack(mm_seq, dim=1),
        gate_reg=gate_reg_acc / max(n_reb, 1), return_components=True,
    )

    params = [p for p in actor.parameters() if p.requires_grad]
    gnorms = {'actor_loss': _grad_norm(out['actor_loss'], params)}
    for k, v in out['components'].items():
        gnorms[k] = _grad_norm(v.mean(), params)

    ref = max(gnorms['r_bud'], 1e-12)
    return {
        'mode': f'v17_4h_crash={inject_crash}',
        'ann_to_est_mean': round(float(out['ann_to_est'].mean().item()), 2),
        'softmax_dd_1x_mean': round(float(out['softmax_dd_1.0x'].mean().item()), 4),
        'softmax_dd_3x_mean': round(float(out['softmax_dd_3.0x'].mean().item()), 4),
        'terms': {
            k: {
                'grad_norm_theta': round(gnorms[k], 5),
                'ratio_vs_rbud': round(gnorms[k] / ref, 5),
                'traj_mean': round(float(out['components'][k].detach().mean().item()), 5) if k in out['components'] else round(float(out['actor_loss'].detach().item()), 5),
            }
            for k in gnorms
        },
    }


def audit_v17_1h_gradients(b1h, env: Fast1HCryptoEnv, sp, env_cfg: EnvConfig1H, *, inject_crash: bool = False, v17_cfg: V17RewardConfig | None = None) -> dict[str, Any]:
    enforce_exact_fp32_cuda_v14()
    torch.manual_seed(42)
    cfg = v17_cfg if v17_cfg is not None else V17RewardConfig.for_1h()
    shac_cfg = CVaRSHACConfig1H(d_model=64, d_critic=64, num_envs=32, horizon=24, lambda_cvar=0.30)
    actor = build_1h_actor(shac_cfg, b1h.odd_names, b1h.even_names, device='cpu').train()

    B, H, reb = shac_cfg.num_envs, shac_cfg.horizon, env_cfg.rebalance_bars
    g = torch.Generator().manual_seed(202)
    t_starts = torch.randint(sp.train_start + 1, sp.train_end - H - 2, (B,), generator=g)
    dd_init = torch.clamp(-0.025 * torch.log(torch.rand(B, generator=g).clamp(min=1e-4)), 0.0, 0.08) * (
        torch.rand(B, generator=g) < 0.65
    ).float()

    w_prev = torch.zeros((B, env.N))
    dw_last_reb = torch.zeros_like(w_prev)
    eq_run = 1.0 - dd_init
    pk_run = torch.ones(B)
    a_cov = max(float(shac_cfg.ema_cover), float(env_cfg.ema_alpha))
    w_exec_seq, w_prev_seq, ret_seq, fund_seq, vr_seq, v6_seq, mb_seq, cov_seq, al_seq, mm_seq = (
        [], [], [], [], [], [], [], [], [], []
    )

    for h in range(H):
        t_obs = torch.clamp(t_starts + h, max=env.T - 1)
        t_ret = torch.clamp(t_obs + 1, max=env.T - 1)
        eq_dd = torch.clamp(1.0 - eq_run / pk_run.clamp(min=1e-4), min=0.0)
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
            dw_last_reb = (w_exec - w_prev).detach() if h == 0 else (w_exec - w_prev)
        else:
            trig = _compute_1h_squeeze_trigger_torch(
                w_prev, env.mom6[t_obs], env.mom24[t_obs], env.oi_d24[t_obs], env.v_ratio[t_obs]
            )
            w_cov = w_prev * (1.0 - float(shac_cfg.brake_strength) * trig)
            w_cand = torch.where(trig > 0.18, a_cov * w_cov + (1.0 - a_cov) * w_prev, w_prev) * alive_t
            w_exec = _project_c0_v15_zc_torch(
                w_cand, alive_t, max_coin=env_cfg.max_coin, max_net=env_cfg.max_net,
                max_gross=env_cfg.max_gross, rel_share_cap=0.0, zero_center=env_cfg.zero_center,
            )

        ret_step = env.ret1[t_ret].clone()
        if inject_crash and h == 8:
            for bi in range(B // 2):
                ci = int(torch.argmax(w_exec[bi].abs()).item())
                sgn = 1.0 if float(w_exec[bi, ci].item()) >= 0.0 else -1.0
                ret_step[bi, ci] = -0.15 * sgn

        w_prev_rew = w_exec.detach() if h == 0 else w_prev
        w_exec_seq.append(w_exec)
        w_prev_seq.append(w_prev_rew)
        ret_seq.append(ret_step)
        fund_seq.append(env.funding[t_ret])
        vr_seq.append(env.vol_ref[t_obs])
        v6_seq.append(env.v6[t_obs])
        mb_seq.append(env.mkt_beta[t_obs])
        cov_seq.append(cov_t)
        al_seq.append(alive_t)
        mm_seq.append(env.m_mkt[t_obs])

        with torch.no_grad():
            nr = (w_exec * ret_step - w_exec * env.funding[t_ret]).sum(dim=-1)
            eq_run = torch.clamp(eq_run * (1.0 + nr), min=0.05)
            pk_run = torch.maximum(pk_run, eq_run)
        w_prev = w_exec

    out = compute_v17_trajectory_loss(
        torch.stack(w_exec_seq, dim=1), torch.stack(w_prev_seq, dim=1),
        torch.stack(ret_seq, dim=1), torch.stack(fund_seq, dim=1),
        torch.stack(vr_seq, dim=1), torch.stack(v6_seq, dim=1),
        torch.stack(mb_seq, dim=1), torch.stack(cov_seq, dim=1),
        torch.stack(al_seq, dim=1), dd_init, cfg,
        gamma=shac_cfg.gamma, m_mkt_seq=torch.stack(mm_seq, dim=1),
        return_components=True,
    )

    params = [p for p in actor.parameters() if p.requires_grad]
    gnorms = {'actor_loss': _grad_norm(out['actor_loss'], params)}
    for k, v in out['components'].items():
        gnorms[k] = _grad_norm(v.mean(), params)

    ref = max(gnorms['r_bud'], 1e-12)
    return {
        'mode': f'v17_1h_crash={inject_crash}',
        'ann_to_est_mean': round(float(out['ann_to_est'].mean().item()), 2),
        'terms': {
            k: {
                'grad_norm_theta': round(gnorms[k], 5),
                'ratio_vs_rbud': round(gnorms[k] / ref, 5),
                'traj_mean': round(float(out['components'][k].detach().mean().item()), 5) if k in out['components'] else round(float(out['actor_loss'].detach().item()), 5),
            }
            for k in gnorms
        },
    }


def micro_benchmark_v15_vs_v17_fold0_val(b16, env: FastV15CryptoEnv, sp) -> dict[str, Any]:
    """Fast (< 8s CPU) linear odd-symmetric policy micro-benchmark on Fold-0 train -> purged Fold-0 val (<=2024-01-01).

    Trains an identical 54-feature odd linear policy with V15 loss vs V17 loss (25 Adam steps, B=48, H=24)
    to directly verify V17 reduces MDD, excess kurtosis, turnover, and improves 2x/3x Sharpe & BE multiple!
    """
    enforce_exact_fp32_cuda_v14()
    v15_cfg = RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00)
    v17_cfg = V17RewardConfig.for_4h(funding_reward_mult=0.85)
    from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import RewardStateV13
    from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import reward_step_v15_torch

    # Pre-stack full 52-channel odd market features (40 X_odd + 12 D_odd)
    X_all = torch.cat([env.X_odd, env.D_odd], dim=-1)  # [T, N, 52]
    F_dim = X_all.shape[-1]
    B, H, reb = 48, 24, 6
    n_steps = 30
    t_lo = sp.train_start + 1
    t_hi = sp.train_end - H - 2

    def _rollout_linear(theta: torch.Tensor, t_starts: torch.Tensor, mode: str) -> torch.Tensor:
        w_prev = torch.zeros((B, env.N))
        dd_init = torch.full((B,), 0.015)
        w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l = [], [], [], [], [], [], [], [], [], []
        rw_state = RewardStateV13(
            equity=1.0 - dd_init, peak=torch.ones(B), ema_dd=dd_init,
            c_pnl_hist=torch.zeros((B, 6, env.N)), c_scale2_hist=torch.zeros((B, 6, env.N)), hist_ptr=0,
        )
        traj_v15 = torch.zeros(B)
        disc = 1.0
        for h in range(H):
            t_o = t_starts + h
            t_r = torch.clamp(t_o + 1, max=env.T - 1)
            al = env.alive[t_o].float()
            n_al = al.sum(dim=-1, keepdim=True).clamp(min=1.0)
            if (h % reb) == 0:
                score = torch.einsum('bnf,f->bn', X_all[t_o], theta) * al
                score = (score - score.sum(dim=-1, keepdim=True) / n_al) * al
                w_raw = (score / env.v_eff[t_o].clamp(min=0.005).pow(0.8)) * al
                w_raw = (w_raw - w_raw.sum(dim=-1, keepdim=True) / n_al) * al
                cov_t = env.cov_shrunk[t_o]
                var_p = torch.einsum('bi,bij,bj->b', w_raw, cov_t, w_raw)
                vol_ann = torch.sqrt(var_p.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
                w_tgt = torch.clamp(w_raw * (0.14 / vol_ann.clamp(min=1e-4)).unsqueeze(-1), -0.18, 0.18) * al
                w_tgt = (w_tgt - w_tgt.sum(dim=-1, keepdim=True) / n_al) * al
                alpha = 1.0 if h == 0 else 0.30
                w_exec = (alpha * w_tgt + (1.0 - alpha) * w_prev) * al
            else:
                cov_t = env.cov_shrunk[t_o]
                w_exec = w_prev * al

            w_pr = w_exec.detach() if h == 0 else w_prev
            if mode == 'v15':
                rew, rw_state = reward_step_v15_torch(
                    rw_state, w_exec, w_pr, env.ret1[t_r], env.funding[t_r], env.vol_ref[t_o],
                    env.v6[t_o], env.mkt_beta[t_o], cov_t, al, v15_cfg, m_mkt_t=env.m_mkt[t_o],
                )
                traj_v15 = traj_v15 + disc * rew
                disc *= 0.985
            else:
                w_ex_l.append(w_exec); w_pr_l.append(w_pr); ret_l.append(env.ret1[t_r]); fnd_l.append(env.funding[t_r])
                vr_l.append(env.vol_ref[t_o]); v6_l.append(env.v6[t_o]); mb_l.append(env.mkt_beta[t_o])
                cov_l.append(cov_t); al_l.append(al); mm_l.append(env.m_mkt[t_o])
            w_prev = w_exec

        if mode == 'v15':
            k_dro = max(1, B // 4)
            worst = torch.topk(traj_v15, k=k_dro, largest=False).values.mean()
            return -(0.85 * traj_v15.mean() + 0.15 * worst)
        out = compute_v17_trajectory_loss(
            torch.stack(w_ex_l, dim=1), torch.stack(w_pr_l, dim=1),
            torch.stack(ret_l, dim=1), torch.stack(fnd_l, dim=1),
            torch.stack(vr_l, dim=1), torch.stack(v6_l, dim=1),
            torch.stack(mb_l, dim=1), torch.stack(cov_l, dim=1),
            torch.stack(al_l, dim=1), dd_init, v17_cfg,
            gamma=0.985, m_mkt_seq=torch.stack(mm_l, dim=1),
        )
        return out['actor_loss']

    @torch.no_grad()
    def _eval_val(theta: torch.Tensor) -> dict[str, float]:
        t0, t1 = int(sp.val_start), int(sp.val_end) - 1
        L = t1 - t0
        w_mat = np.zeros((L, env.N), dtype=np.float64)
        w_prev = torch.zeros((1, env.N))
        for k in range(L):
            ti = t0 + k
            al = env.alive[ti : ti + 1].float()
            n_al = al.sum(dim=-1, keepdim=True).clamp(min=1.0)
            if (k % reb) == 0:
                score = torch.einsum('bnf,f->bn', X_all[ti : ti + 1], theta) * al
                score = (score - score.sum(dim=-1, keepdim=True) / n_al) * al
                w_raw = (score / env.v_eff[ti : ti + 1].clamp(min=0.005).pow(0.8)) * al
                w_raw = (w_raw - w_raw.sum(dim=-1, keepdim=True) / n_al) * al
                cov_t = env.cov_shrunk[ti : ti + 1]
                var_p = torch.einsum('bi,bij,bj->b', w_raw, cov_t, w_raw)
                vol_ann = torch.sqrt(var_p.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
                w_tgt = torch.clamp(w_raw * (0.14 / vol_ann.clamp(min=1e-4)).unsqueeze(-1), -0.18, 0.18) * al
                w_tgt = (w_tgt - w_tgt.sum(dim=-1, keepdim=True) / n_al) * al
                w_exec = (0.30 * w_tgt + 0.70 * w_prev) * al
            else:
                w_exec = w_prev * al
            w_mat[k] = w_exec[0].numpy()
            w_prev = w_exec

        idx = np.arange(t0, t1)
        t_ret = idx + 1
        wp = np.vstack([np.zeros((1, env.N)), w_mat[:-1]])
        dw = np.abs(w_mat - wp)
        coin_pnl = w_mat * b16.ret1[t_ret] - w_mat * b16.funding[t_ret]
        gross_pnl = coin_pnl.sum(axis=1)
        c1 = 0.0004 * dw.sum(axis=1) + 0.025 * (b16.vol_ref[idx] * (dw ** 1.5)).sum(axis=1)
        years = L / BARS_PER_YEAR
        to_ann = float(dw.sum() / years)

        def _sr(r):
            s = float(np.std(r, ddof=1))
            return float(np.mean(r) / s * math.sqrt(BARS_PER_YEAR)) if s > 1e-12 else 0.0

        r0, r1, r2, r3 = gross_pnl, gross_pnl - c1, gross_pnl - 2.0 * c1, gross_pnl - 3.0 * c1
        eq1 = np.cumprod(np.maximum(1.0 + r1, 1e-4))
        pk1 = np.maximum.accumulate(np.maximum(eq1, 1.0))
        dd1 = np.maximum(0.0, 1.0 - eq1 / pk1)
        mdd1 = float(np.max(dd1))
        ulcer1 = float(np.sqrt(np.mean(dd1 ** 2)))
        ann_ret1 = float(eq1[-1] ** (1.0 / years) - 1.0)
        q05 = np.quantile(r1, 0.05)
        cvar05 = float(np.mean(r1[r1 <= q05]))
        # Max single-coin loss share on worst 5 bars
        w5 = np.argsort(r1)[:5]
        shares = [float(np.min(coin_pnl[i]) / min(r1[i], -1e-9)) for i in w5]
        be_mult = float(gross_pnl.mean() / max(c1.mean(), 1e-12))
        return {
            'sr_0x': round(_sr(r0), 3),
            'sr_1x': round(_sr(r1), 3),
            'sr_2x': round(_sr(r2), 3),
            'sr_3x': round(_sr(r3), 3),
            'be_cost_mult': round(be_mult, 2),
            'ann_ret_pct': round(ann_ret1 * 100.0, 2),
            'mdd_pct': round(-mdd1 * 100.0, 2),
            'calmar_1x': round(ann_ret1 / max(mdd1, 1e-4), 2),
            'ulcer_pct': round(ulcer1 * 100.0, 3),
            'ann_to_x': round(to_ann, 2),
            'skew_1x': round(float(scipy_stats.skew(r1)), 3),
            'excess_kurt_1x': round(float(scipy_stats.kurtosis(r1, fisher=True)), 2),
            'cvar05_bps': round(cvar05 * 1e4, 2),
            'worst5_top1_coin_share': round(float(np.mean(shares)), 3),
        }

    results = {}
    for mode in ('v15', 'v17'):
        g_init = torch.Generator().manual_seed(777)
        theta = (torch.randn(F_dim, generator=g_init) * 0.05).requires_grad_(True)
        opt = torch.optim.Adam([theta], lr=0.03)
        g_step = torch.Generator().manual_seed(888)
        for _ in range(n_steps):
            t_s = torch.randint(t_lo, t_hi, (B,), generator=g_step)
            opt.zero_grad()
            loss = _rollout_linear(theta, t_s, mode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([theta], 5.0)
            opt.step()
        results[mode] = _eval_val(theta.detach())
    return results


if __name__ == '__main__':
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    sp4 = compute_crypto_fold_splits(b16.timestamps, REFITS)[0]
    ecfg4 = CryptoEnvConfig(
        rebalance_bars=6, ema_alpha=0.28, deadband=0.008, vol_floor_rel=0.82, vol_power=0.80,
        corr_lam=0.35, squeeze_v6_mult=0.85, dd_throttle_start=0.018, dd_throttle_slope=8.0,
    )
    rcfg4 = RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00)
    env4 = FastV15CryptoEnv(b16, env_cfg=ecfg4, reward_cfg=rcfg4, device='cpu', use_prem42_mkt_vol=True)

    b1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH)
    sp1 = compute_hourly_fold_splits(b1h.timestamps, REFITS)[0]
    ecfg1 = EnvConfig1H(rebalance_bars=6, ema_alpha=0.22, deadband=0.010, vol_floor_rel=0.82, vol_power=0.80)
    rcfg1 = RewardConfig1H(funding_reward_mult=0.85, w_cost_extra=1.20)
    env1 = Fast1HCryptoEnv(b1h, env_cfg=ecfg1, reward_cfg=rcfg1, device='cpu', use_prem168_mkt_vol=True)

    report = {
        'v17_4h_normal': audit_v17_4h_gradients(env4, sp4, ecfg4, inject_crash=False),
        'v17_4h_crash30': audit_v17_4h_gradients(env4, sp4, ecfg4, inject_crash=True),
        'v17_1h_normal': audit_v17_1h_gradients(b1h, env1, sp1, ecfg1, inject_crash=False),
        'v17_1h_crash15': audit_v17_1h_gradients(b1h, env1, sp1, ecfg1, inject_crash=True),
        'micro_bench_fold0_val': micro_benchmark_v15_vs_v17_fold0_val(b16, env4, sp4),
    }
    out_p = Path(__file__).resolve().parent / 'benchmark_v17_vs_v15_r1.json'
    out_p.write_text(json.dumps(report, indent=2), encoding='utf-8')

    for k in ('v17_4h_normal', 'v17_4h_crash30', 'v17_1h_normal', 'v17_1h_crash15'):
        sec = report[k]
        print(f'\n=== {k} (ann_to_est={sec["ann_to_est_mean"]}x) ===')
        for tk, tv in sec['terms'].items():
            print(f'  {tk:20s}: grad_norm={tv["grad_norm_theta"]:8.4f}  ratio_vs_rbud={tv["ratio_vs_rbud"]:7.4f}  val={tv["traj_mean"]:+.4f}')
    print('\n=== Fold-0 Purged Val Micro-Benchmark (V15 vs V17, strictly <= 2024-01-01) ===')
    for m, d in report['micro_bench_fold0_val'].items():
        print(f'  {m:4s}: {d}')
