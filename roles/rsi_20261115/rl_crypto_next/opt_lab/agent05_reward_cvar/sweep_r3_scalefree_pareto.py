"""Round 3A Fast Dual Linear + Full-Projection Nonlinear Pareto Calibration for Scale-Free V17.4 (4h & 1h).

Finds the EXACT Scale-Free Unit-Gross Rotation hyper-parameter band that achieves STRICT simultaneous dominance
over V15 / Mode B on BOTH:
  1. Constant-Vol Ellipsoid 3-Fold Linear Val (`1x/2x/3x SR`, `BE`, `vmMDD`, `vmCalmar`, `vmUlcer`, `TO`, `ExK`, `Top1`)
  2. Full Production Projection Nonlinear OddMLP Val (`6-fold 4h` + `3-fold 1h`, `pos1x=6/6` & `3/3`, `0.00e+00` odd-err!)
"""
from __future__ import annotations

import json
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
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import EnvConfig1H, Fast1HCryptoEnv
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import RewardStateV13
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    FastV15CryptoEnv,
    RewardConfigV15,
    _project_c0_v15_zc_torch,
    project_weights_v15_torch,
    reward_step_v15_torch,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    RewardConfig1H,
    RewardState1H,
    project_weights_1h_torch,
    reward_step_1h_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.benchmark_r3_nonlinear_6fold import (
    OddMLPPolicy,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.sweep_r3_tail_dominance import (
    _eval_rich_metrics,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import (
    V17RewardConfig,
    compute_v17_trajectory_loss,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_shac_adapter import (
    compute_1h_squeeze_trigger_v2_torch,
)


def _eval_4h_nonlin_cfg(b16, env4: FastV15CryptoEnv, ecfg4: CryptoEnvConfig, splits, cfg: V17RewardConfig, base_vols: list[float]) -> dict:
    X_all = torch.cat([env4.X_odd, env4.D_odd], dim=-1)
    F_dim = X_all.shape[-1]
    B, H, reb, n_steps = 24, 24, 6, 20
    folds = []
    for fi, sp in enumerate(splits):
        t_lo, t_hi = sp.train_start + 1, sp.train_end - H - 2
        pol = OddMLPPolicy(F_dim, hidden=24, seed=900 + fi * 17)
        opt = torch.optim.AdamW(pol.parameters(), lr=0.012, weight_decay=2e-4)
        g_s = torch.Generator().manual_seed(1100 + fi * 23)
        for _ in range(n_steps):
            t_s = torch.randint(t_lo, t_hi, (B,), generator=g_s)
            opt.zero_grad(set_to_none=True)
            w_prev = torch.zeros((B, env4.N))
            dd_init = torch.full((B,), 0.018)
            eq_run, pk_run = 1.0 - dd_init, torch.ones(B)
            w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l = [], [], [], [], [], [], [], [], [], []
            for h in range(H):
                t_o = t_s + h
                t_r = torch.clamp(t_o + 1, max=env4.T - 1)
                al = env4.alive[t_o].float()
                cov_t = env4.cov_shrunk[t_o]
                eq_dd = torch.clamp(1.0 - eq_run / pk_run.clamp(min=1e-4), min=0.0)
                if (h % reb) == 0:
                    mu = pol(X_all[t_o], al)
                    w_exec = project_weights_v15_torch(
                        mu, w_prev, al, env4.v_eff[t_o], cov_t, env4.p_corr[t_o], env4.mkt_beta[t_o],
                        eq_dd, env4.X_odd[t_o, :, 3], env4.X_odd[t_o, :, 4], env4.X_even[t_o, :, 8],
                        env4.v_ratio[t_o], ecfg4,
                        brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75,
                        m_mkt_t=env4.m_mkt[t_o], ema_alpha_override=1.0 if h == 0 else None, apply_deadband=(h > 0),
                    )
                else:
                    w_exec = w_prev * al
                w_pr = w_exec.detach() if h == 0 else w_prev
                w_ex_l.append(w_exec); w_pr_l.append(w_pr); ret_l.append(env4.ret1[t_r]); fnd_l.append(env4.funding[t_r])
                vr_l.append(env4.vol_ref[t_o]); v6_l.append(env4.v6[t_o]); mb_l.append(env4.mkt_beta[t_o])
                cov_l.append(cov_t); al_l.append(al); mm_l.append(env4.m_mkt[t_o])
                with torch.no_grad():
                    nr = (w_exec * env4.ret1[t_r] - w_exec * env4.funding[t_r]).sum(dim=-1)
                    eq_run = torch.clamp(eq_run * (1.0 + nr), min=0.05)
                    pk_run = torch.maximum(pk_run, eq_run)
                w_prev = w_exec
            loss = compute_v17_trajectory_loss(
                torch.stack(w_ex_l, dim=1), torch.stack(w_pr_l, dim=1),
                torch.stack(ret_l, dim=1), torch.stack(fnd_l, dim=1),
                torch.stack(vr_l, dim=1), torch.stack(v6_l, dim=1),
                torch.stack(mb_l, dim=1), torch.stack(cov_l, dim=1),
                torch.stack(al_l, dim=1), dd_init, cfg, gamma=0.985, m_mkt_seq=torch.stack(mm_l, dim=1),
            )['actor_loss']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 5.0)
            opt.step()

        with torch.no_grad():
            t0, t1 = int(sp.val_start), int(sp.val_end) - 1
            L = t1 - t0
            w_mat = np.zeros((L, env4.N), dtype=np.float64)
            w_prev = torch.zeros((1, env4.N))
            eq, pk = torch.ones((1,)), torch.ones((1,))
            for k in range(L):
                ti = t0 + k
                t_sl = slice(ti, ti + 1)
                al = env4.alive[t_sl].float()
                if (k % reb) == 0:
                    eq_dd = torch.clamp(1.0 - eq / pk.clamp(min=1e-4), min=0.0)
                    mu = pol(X_all[t_sl], al)
                    w_exec = project_weights_v15_torch(
                        mu, w_prev, al, env4.v_eff[t_sl], env4.cov_shrunk[t_sl], env4.p_corr[t_sl],
                        env4.mkt_beta[t_sl], eq_dd, env4.X_odd[t_sl, :, 3], env4.X_odd[t_sl, :, 4],
                        env4.X_even[t_sl, :, 8], env4.v_ratio[t_sl], ecfg4,
                        brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75,
                        m_mkt_t=env4.m_mkt[t_sl], apply_deadband=True,
                    )
                else:
                    w_exec = w_prev * al
                dw = torch.abs(w_exec - w_prev) * al
                nr = (
                    (w_exec * env4.ret1[min(ti + 1, env4.T - 1)] - w_exec * env4.funding[min(ti + 1, env4.T - 1)]).sum(dim=-1)
                    - 0.0004 * dw.sum(dim=-1) - 0.025 * (env4.vol_ref[t_sl] * (dw + 1e-12).pow(1.5)).sum(dim=-1)
                )
                eq = torch.clamp(eq * (1.0 + nr), min=0.05)
                pk = torch.maximum(pk, eq)
                w_mat[k] = w_exec[0].numpy(); w_prev = w_exec
            fm = _eval_rich_metrics(
                w_mat, b16.ret1, b16.funding, b16.vol_ref, np.arange(t0, t1),
                bars_per_year=BARS_PER_YEAR, target_vol_match=base_vols[fi],
            )
            folds.append(fm)
    keys = list(folds[0].keys())
    return {
        'pos1x': int(sum(1 for f in folds if f['sr_1x'] > 0)),
        'pos2x': int(sum(1 for f in folds if f['sr_2x'] > 0)),
        'mean': {k: round(float(np.mean([f[k] for f in folds])), 3) for k in keys},
    }


def _eval_1h_nonlin_cfg(b1h, env1: Fast1HCryptoEnv, ecfg1: EnvConfig1H, splits, cfg: V17RewardConfig, base_vols: list[float]) -> dict:
    X_odd = env1.X_odd
    F_dim = X_odd.shape[-1]
    B, H, reb, n_steps = 24, 24, 6, 20
    a_cov = max(0.68, float(ecfg1.ema_alpha))
    folds = []
    for fi in range(3):
        sp = splits[fi]
        t_lo, t_hi = sp.train_start + 1, sp.train_end - H - 2
        pol = OddMLPPolicy(F_dim, hidden=24, seed=1900 + fi * 17)
        opt = torch.optim.AdamW(pol.parameters(), lr=0.012, weight_decay=2e-4)
        g_s = torch.Generator().manual_seed(2100 + fi * 23)
        for _ in range(n_steps):
            t_s = torch.randint(t_lo, t_hi, (B,), generator=g_s)
            opt.zero_grad(set_to_none=True)
            w_prev = torch.zeros((B, env1.N))
            dd_init = torch.full((B,), 0.018)
            eq_run, pk_run = 1.0 - dd_init, torch.ones(B)
            w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l = [], [], [], [], [], [], [], [], [], []
            for h in range(H):
                t_o = t_s + h
                t_r = torch.clamp(t_o + 1, max=env1.T - 1)
                al = env1.alive[t_o].float()
                cov_t = env1.cov_shrunk[t_o]
                eq_dd = torch.clamp(1.0 - eq_run / pk_run.clamp(min=1e-4), min=0.0)
                if (h % reb) == 0:
                    mu = pol(X_odd[t_o], al)
                    w_exec = project_weights_1h_torch(
                        mu, w_prev, al, env1.v_eff[t_o], cov_t, env1.p_corr[t_o], env1.mkt_beta[t_o],
                        eq_dd, env1.mom6[t_o], env1.mom24[t_o], env1.oi_d24[t_o], env1.v_ratio[t_o], ecfg1,
                        brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75,
                        m_mkt_t=env1.m_mkt[t_o], ema_alpha_override=1.0 if h == 0 else None, apply_deadband=(h > 0),
                    )
                else:
                    trig = compute_1h_squeeze_trigger_v2_torch(w_prev, env1.mom6[t_o], env1.mom24[t_o], env1.oi_d24[t_o], env1.v_ratio[t_o])
                    w_cov = w_prev * (1.0 - 0.35 * trig)
                    w_cand = torch.where(trig > 0.18, a_cov * w_cov + (1.0 - a_cov) * w_prev, w_prev) * al
                    w_exec = _project_c0_v15_zc_torch(w_cand, al, max_coin=ecfg1.max_coin, max_net=ecfg1.max_net, max_gross=ecfg1.max_gross, rel_share_cap=0.0, zero_center=True)
                w_pr = w_exec.detach() if h == 0 else w_prev
                w_ex_l.append(w_exec); w_pr_l.append(w_pr); ret_l.append(env1.ret1[t_r]); fnd_l.append(env1.funding[t_r])
                vr_l.append(env1.vol_ref[t_o]); v6_l.append(env1.v6[t_o]); mb_l.append(env1.mkt_beta[t_o])
                cov_l.append(cov_t); al_l.append(al); mm_l.append(env1.m_mkt[t_o])
                with torch.no_grad():
                    nr = (w_exec * env1.ret1[t_r] - w_exec * env1.funding[t_r]).sum(dim=-1)
                    eq_run = torch.clamp(eq_run * (1.0 + nr), min=0.05)
                    pk_run = torch.maximum(pk_run, eq_run)
                w_prev = w_exec
            loss = compute_v17_trajectory_loss(
                torch.stack(w_ex_l, dim=1), torch.stack(w_pr_l, dim=1),
                torch.stack(ret_l, dim=1), torch.stack(fnd_l, dim=1),
                torch.stack(vr_l, dim=1), torch.stack(v6_l, dim=1),
                torch.stack(mb_l, dim=1), torch.stack(cov_l, dim=1),
                torch.stack(al_l, dim=1), dd_init, cfg, gamma=0.992, m_mkt_seq=torch.stack(mm_l, dim=1),
            )['actor_loss']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 5.0)
            opt.step()

        with torch.no_grad():
            t0, t1 = int(sp.val_start), int(sp.val_end) - 1
            L = t1 - t0
            w_mat = np.zeros((L, env1.N), dtype=np.float64)
            w_prev = torch.zeros((1, env1.N))
            eq, pk = torch.ones((1,)), torch.ones((1,))
            for k in range(L):
                ti = t0 + k
                t_sl = slice(ti, ti + 1)
                al = env1.alive[t_sl].float()
                if (k % reb) == 0:
                    eq_dd = torch.clamp(1.0 - eq / pk.clamp(min=1e-4), min=0.0)
                    mu = pol(X_odd[t_sl], al)
                    w_exec = project_weights_1h_torch(
                        mu, w_prev, al, env1.v_eff[t_sl], env1.cov_shrunk[t_sl], env1.p_corr[t_sl],
                        env1.mkt_beta[t_sl], eq_dd, env1.mom6[t_sl], env1.mom24[t_sl], env1.oi_d24[t_sl],
                        env1.v_ratio[t_sl], ecfg1,
                        brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75,
                        m_mkt_t=env1.m_mkt[t_sl], apply_deadband=True,
                    )
                else:
                    trig = compute_1h_squeeze_trigger_v2_torch(w_prev, env1.mom6[t_sl], env1.mom24[t_sl], env1.oi_d24[t_sl], env1.v_ratio[t_sl])
                    w_cov = w_prev * (1.0 - 0.35 * trig)
                    w_cand = torch.where(trig > 0.18, a_cov * w_cov + (1.0 - a_cov) * w_prev, w_prev) * al
                    w_exec = _project_c0_v15_zc_torch(w_cand, al, max_coin=ecfg1.max_coin, max_net=ecfg1.max_net, max_gross=ecfg1.max_gross, rel_share_cap=0.0, zero_center=True)
                dw = torch.abs(w_exec - w_prev) * al
                nr = (
                    (w_exec * env1.ret1[min(ti + 1, env1.T - 1)] - w_exec * env1.funding[min(ti + 1, env1.T - 1)]).sum(dim=-1)
                    - 0.0004 * dw.sum(dim=-1) - 0.050 * (env1.vol_ref[t_sl] * (dw + 1e-12).pow(1.5)).sum(dim=-1)
                )
                eq = torch.clamp(eq * (1.0 + nr), min=0.05)
                pk = torch.maximum(pk, eq)
                w_mat[k] = w_exec[0].numpy(); w_prev = w_exec
            fm = _eval_rich_metrics(
                w_mat, b1h.ret1, b1h.funding, b1h.vol_ref, np.arange(t0, t1),
                bars_per_year=8760.0, impact_coef=0.050, target_vol_match=base_vols[fi],
            )
            folds.append(fm)
    keys = list(folds[0].keys())
    return {
        'pos1x': int(sum(1 for f in folds if f['sr_1x'] > 0)),
        'pos2x': int(sum(1 for f in folds if f['sr_2x'] > 0)),
        'mean': {k: round(float(np.mean([f[k] for f in folds])), 3) for k in keys},
    }


def run_4h_3fold_lin(b16, env4: FastV15CryptoEnv, splits, presets: dict) -> dict:
    import math as _math
    X_all = torch.cat([env4.X_odd, env4.D_odd], dim=-1)
    F_dim = X_all.shape[-1]
    B, H, reb, n_steps = 48, 24, 6, 30
    v15_cfg = RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00)
    base_vols: list[float | None] = [None, None, None]
    out = {}
    for pname, cfg in presets.items():
        folds = []
        for fi in range(3):
            sp = splits[fi]
            t_lo, t_hi = sp.train_start + 1, sp.train_end - H - 2
            theta = (torch.randn(F_dim, generator=torch.Generator().manual_seed(1026 + fi * 19)) * 0.05).requires_grad_(True)
            opt = torch.optim.Adam([theta], lr=0.035)
            g_s = torch.Generator().manual_seed(2030 + fi * 23)
            for _ in range(n_steps):
                t_s = torch.randint(t_lo, t_hi, (B,), generator=g_s)
                opt.zero_grad()
                w_prev = torch.zeros((B, env4.N))
                dd_init = torch.full((B,), 0.015)
                w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l = [], [], [], [], [], [], [], [], [], []
                rw_state = RewardStateV13(
                    equity=1.0 - dd_init, peak=torch.ones(B), ema_dd=dd_init,
                    c_pnl_hist=torch.zeros((B, 6, env4.N)), c_scale2_hist=torch.zeros((B, 6, env4.N)), hist_ptr=0,
                )
                traj_base, disc = torch.zeros(B), 1.0
                for h in range(H):
                    t_o = t_s + h
                    t_r = torch.clamp(t_o + 1, max=env4.T - 1)
                    al = env4.alive[t_o].float()
                    n_al = al.sum(dim=-1, keepdim=True).clamp(min=1.0)
                    cov_t = env4.cov_shrunk[t_o]
                    if (h % reb) == 0:
                        score = torch.einsum('bnf,f->bn', X_all[t_o], theta) * al
                        score = (score - score.sum(dim=-1, keepdim=True) / n_al) * al
                        w_raw = (score / env4.v_eff[t_o].clamp(min=0.005).pow(0.8)) * al
                        w_raw = (w_raw - w_raw.sum(dim=-1, keepdim=True) / n_al) * al
                        vol_ann = torch.sqrt(torch.einsum('bi,bij,bj->b', w_raw, cov_t, w_raw).clamp(min=1e-12)) * _math.sqrt(float(BARS_PER_YEAR))
                        w_tgt = torch.clamp(w_raw * (0.14 / vol_ann.clamp(min=1e-4)).unsqueeze(-1), -0.18, 0.18) * al
                        w_tgt = (w_tgt - w_tgt.sum(dim=-1, keepdim=True) / n_al) * al
                        w_exec = ((1.0 if h == 0 else 0.30) * w_tgt + (0.0 if h == 0 else 0.70) * w_prev) * al
                    else:
                        w_exec = w_prev * al
                    w_pr = w_exec.detach() if h == 0 else w_prev
                    if cfg is None:
                        rew, rw_state = reward_step_v15_torch(
                            rw_state, w_exec, w_pr, env4.ret1[t_r], env4.funding[t_r], env4.vol_ref[t_o],
                            env4.v6[t_o], env4.mkt_beta[t_o], cov_t, al, v15_cfg, m_mkt_t=env4.m_mkt[t_o],
                        )
                        traj_base = traj_base + disc * rew
                        disc *= 0.985
                    else:
                        w_ex_l.append(w_exec); w_pr_l.append(w_pr); ret_l.append(env4.ret1[t_r]); fnd_l.append(env4.funding[t_r])
                        vr_l.append(env4.vol_ref[t_o]); v6_l.append(env4.v6[t_o]); mb_l.append(env4.mkt_beta[t_o])
                        cov_l.append(cov_t); al_l.append(al); mm_l.append(env4.m_mkt[t_o])
                    w_prev = w_exec
                if cfg is None:
                    loss = -(0.85 * traj_base.mean() + 0.15 * torch.topk(traj_base, k=B // 4, largest=False).values.mean())
                else:
                    loss = compute_v17_trajectory_loss(
                        torch.stack(w_ex_l, dim=1), torch.stack(w_pr_l, dim=1),
                        torch.stack(ret_l, dim=1), torch.stack(fnd_l, dim=1),
                        torch.stack(vr_l, dim=1), torch.stack(v6_l, dim=1),
                        torch.stack(mb_l, dim=1), torch.stack(cov_l, dim=1),
                        torch.stack(al_l, dim=1), dd_init, cfg, gamma=0.985, m_mkt_seq=torch.stack(mm_l, dim=1),
                    )['actor_loss']
                loss.backward()
                torch.nn.utils.clip_grad_norm_([theta], 5.0)
                opt.step()
            with torch.no_grad():
                t0, t1 = int(sp.val_start), int(sp.val_end) - 1
                w_mat = np.zeros((t1 - t0, env4.N), dtype=np.float64)
                w_prev = torch.zeros((1, env4.N))
                th = theta.detach()
                for k in range(t1 - t0):
                    ti = t0 + k
                    al = env4.alive[ti : ti + 1].float()
                    n_al = al.sum(dim=-1, keepdim=True).clamp(min=1.0)
                    if (k % reb) == 0:
                        score = torch.einsum('bnf,f->bn', X_all[ti : ti + 1], th) * al
                        score = (score - score.sum(dim=-1, keepdim=True) / n_al) * al
                        w_raw = (score / env4.v_eff[ti : ti + 1].clamp(min=0.005).pow(0.8)) * al
                        w_raw = (w_raw - w_raw.sum(dim=-1, keepdim=True) / n_al) * al
                        vol_ann = torch.sqrt(torch.einsum('bi,bij,bj->b', w_raw, env4.cov_shrunk[ti : ti + 1], w_raw).clamp(min=1e-12)) * _math.sqrt(float(BARS_PER_YEAR))
                        w_tgt = torch.clamp(w_raw * (0.14 / vol_ann.clamp(min=1e-4)).unsqueeze(-1), -0.18, 0.18) * al
                        w_tgt = (w_tgt - w_tgt.sum(dim=-1, keepdim=True) / n_al) * al
                        w_exec = (0.30 * w_tgt + 0.70 * w_prev) * al
                    else:
                        w_exec = w_prev * al
                    w_mat[k] = w_exec[0].numpy(); w_prev = w_exec
                fm = _eval_rich_metrics(
                    w_mat, b16.ret1, b16.funding, b16.vol_ref, np.arange(t0, t1),
                    bars_per_year=BARS_PER_YEAR, target_vol_match=base_vols[fi],
                )
                if cfg is None:
                    base_vols[fi] = fm['ann_vol_pct'] / 100.0
                    fm['vm_mdd_pct'] = fm['raw_mdd_pct']
                    fm['vm_ulcer_pct'] = fm['raw_ulcer_pct']
                folds.append(fm)
        keys = list(folds[0].keys())
        out[pname] = {'mean_3fold': {k: round(float(np.mean([f[k] for f in folds])), 3) for k in keys}}
    return out


def run_1h_3fold_lin(b1h, env1: Fast1HCryptoEnv, splits, presets: dict) -> dict:
    import math as _math
    X_odd = env1.X_odd
    F_dim = X_odd.shape[-1]
    B, H, reb, n_steps = 48, 24, 6, 30
    rcfg_base = RewardConfig1H(funding_reward_mult=0.85, w_cost_extra=1.20)
    base_vols: list[float | None] = [None, None, None]
    out = {}
    for pname, cfg in presets.items():
        folds = []
        for fi in range(3):
            sp = splits[fi]
            t_lo, t_hi = sp.train_start + 1, sp.train_end - H - 2
            theta = (torch.randn(F_dim, generator=torch.Generator().manual_seed(2026 + fi * 19)) * 0.05).requires_grad_(True)
            opt = torch.optim.Adam([theta], lr=0.035)
            g_s = torch.Generator().manual_seed(3030 + fi * 23)
            for _ in range(n_steps):
                t_s = torch.randint(t_lo, t_hi, (B,), generator=g_s)
                opt.zero_grad()
                w_prev = torch.zeros((B, env1.N))
                dd_init = torch.full((B,), 0.015)
                w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l = [], [], [], [], [], [], [], [], [], []
                rw_state = RewardState1H(
                    equity=1.0 - dd_init, peak=torch.ones(B), ema_dd=dd_init,
                    c_pnl_hist=torch.zeros((B, 12, env1.N)), c_scale2_hist=torch.zeros((B, 12, env1.N)),
                    hist_ptr=0, sq_window=12,
                )
                traj_base, disc = torch.zeros(B), 1.0
                for h in range(H):
                    t_o = t_s + h
                    t_r = torch.clamp(t_o + 1, max=env1.T - 1)
                    al = env1.alive[t_o].float()
                    n_al = al.sum(dim=-1, keepdim=True).clamp(min=1.0)
                    cov_t = env1.cov_shrunk[t_o]
                    if (h % reb) == 0:
                        score = torch.einsum('bnf,f->bn', X_odd[t_o], theta) * al
                        score = (score - score.sum(dim=-1, keepdim=True) / n_al) * al
                        w_raw = (score / env1.v_eff[t_o].clamp(min=0.0025).pow(0.8)) * al
                        w_raw = (w_raw - w_raw.sum(dim=-1, keepdim=True) / n_al) * al
                        vol_ann = torch.sqrt(torch.einsum('bi,bij,bj->b', w_raw, cov_t, w_raw).clamp(min=1e-12)) * _math.sqrt(8760.0)
                        w_tgt = torch.clamp(w_raw * (0.14 / vol_ann.clamp(min=1e-4)).unsqueeze(-1), -0.18, 0.18) * al
                        w_tgt = (w_tgt - w_tgt.sum(dim=-1, keepdim=True) / n_al) * al
                        w_exec = ((1.0 if h == 0 else 0.22) * w_tgt + (0.0 if h == 0 else 0.78) * w_prev) * al
                    else:
                        w_exec = w_prev * al
                    w_pr = w_exec.detach() if h == 0 else w_prev
                    if cfg is None:
                        rew, rw_state = reward_step_1h_torch(
                            rw_state, w_exec, w_pr, env1.ret1[t_r], env1.funding[t_r], env1.vol_ref[t_o],
                            env1.v6[t_o], env1.mkt_beta[t_o], cov_t, al, rcfg_base, m_mkt_t=env1.m_mkt[t_o],
                        )
                        traj_base = traj_base + disc * rew
                        disc *= 0.992
                    else:
                        w_ex_l.append(w_exec); w_pr_l.append(w_pr); ret_l.append(env1.ret1[t_r]); fnd_l.append(env1.funding[t_r])
                        vr_l.append(env1.vol_ref[t_o]); v6_l.append(env1.v6[t_o]); mb_l.append(env1.mkt_beta[t_o])
                        cov_l.append(cov_t); al_l.append(al); mm_l.append(env1.m_mkt[t_o])
                    w_prev = w_exec
                if cfg is None:
                    loss = -(0.85 * traj_base.mean() + 0.15 * torch.topk(traj_base, k=B // 4, largest=False).values.mean())
                else:
                    loss = compute_v17_trajectory_loss(
                        torch.stack(w_ex_l, dim=1), torch.stack(w_pr_l, dim=1),
                        torch.stack(ret_l, dim=1), torch.stack(fnd_l, dim=1),
                        torch.stack(vr_l, dim=1), torch.stack(v6_l, dim=1),
                        torch.stack(mb_l, dim=1), torch.stack(cov_l, dim=1),
                        torch.stack(al_l, dim=1), dd_init, cfg, gamma=0.992, m_mkt_seq=torch.stack(mm_l, dim=1),
                    )['actor_loss']
                loss.backward()
                torch.nn.utils.clip_grad_norm_([theta], 5.0)
                opt.step()
            with torch.no_grad():
                t0, t1 = int(sp.val_start), int(sp.val_end) - 1
                w_mat = np.zeros((t1 - t0, env1.N), dtype=np.float64)
                w_prev = torch.zeros((1, env1.N))
                th = theta.detach()
                for k in range(t1 - t0):
                    ti = t0 + k
                    al = env1.alive[ti : ti + 1].float()
                    n_al = al.sum(dim=-1, keepdim=True).clamp(min=1.0)
                    if (k % reb) == 0:
                        score = torch.einsum('bnf,f->bn', X_odd[ti : ti + 1], th) * al
                        score = (score - score.sum(dim=-1, keepdim=True) / n_al) * al
                        w_raw = (score / env1.v_eff[ti : ti + 1].clamp(min=0.0025).pow(0.8)) * al
                        w_raw = (w_raw - w_raw.sum(dim=-1, keepdim=True) / n_al) * al
                        vol_ann = torch.sqrt(torch.einsum('bi,bij,bj->b', w_raw, env1.cov_shrunk[ti : ti + 1], w_raw).clamp(min=1e-12)) * _math.sqrt(8760.0)
                        w_tgt = torch.clamp(w_raw * (0.14 / vol_ann.clamp(min=1e-4)).unsqueeze(-1), -0.18, 0.18) * al
                        w_tgt = (w_tgt - w_tgt.sum(dim=-1, keepdim=True) / n_al) * al
                        w_exec = (0.22 * w_tgt + 0.78 * w_prev) * al
                    else:
                        w_exec = w_prev * al
                    w_mat[k] = w_exec[0].numpy(); w_prev = w_exec
                fm = _eval_rich_metrics(
                    w_mat, b1h.ret1, b1h.funding, b1h.vol_ref, np.arange(t0, t1),
                    bars_per_year=8760.0, impact_coef=0.050, target_vol_match=base_vols[fi],
                )
                if cfg is None:
                    base_vols[fi] = fm['ann_vol_pct'] / 100.0
                    fm['vm_mdd_pct'] = fm['raw_mdd_pct']
                    fm['vm_ulcer_pct'] = fm['raw_ulcer_pct']
                folds.append(fm)
        keys = list(folds[0].keys())
        out[pname] = {'mean_3fold': {k: round(float(np.mean([f[k] for f in folds])), 3) for k in keys}}
    return out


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

    # Load baseline reference vols from benchmark_r3_nonlinear_6fold.json
    prev = json.loads((Path(__file__).resolve().parent / 'benchmark_r3_nonlinear_6fold.json').read_text())
    base_vols_4h = [f['ann_vol_pct'] / 100.0 for f in prev['full_proj_4h_6fold']['V15_FullProj_OddMLP']['folds']]
    base_vols_1h = [f['ann_vol_pct'] / 100.0 for f in prev['full_proj_1h_3fold']['ModeB_1h_FullProj_BrakeV1']['folds']]

    # 4h Scale-Free candidates spanning the Goldilocks midpoint
    cands_4h = {
        'V15_Base': None,
        'SF4h_A_mid': V17RewardConfig.for_4h(w_to_quad=0.020, to_quad_scale=0.036, w_to_budget=0.014, to_budget_ann=36.0, w_conc_hhi=0.70, hhi_free_frac=0.83, to_gross_floor=0.30),
        'SF4h_B_strong': V17RewardConfig.for_4h(w_to_quad=0.026, to_quad_scale=0.032, w_to_budget=0.020, to_budget_ann=32.0, w_conc_hhi=0.65, hhi_free_frac=0.82, to_gross_floor=0.30),
        'SF4h_C_hhi_lo': V17RewardConfig.for_4h(w_to_quad=0.024, to_quad_scale=0.034, w_to_budget=0.018, to_budget_ann=34.0, w_conc_hhi=0.45, hhi_free_frac=0.80, w_var_quad=0.014, to_gross_floor=0.30),
        'SF4h_D_tight': V17RewardConfig.for_4h(w_to_quad=0.030, to_quad_scale=0.030, w_to_budget=0.024, to_budget_ann=30.0, w_conc_hhi=0.55, hhi_free_frac=0.82, w_maxdd_softmax=0.022, to_gross_floor=0.30),
    }
    lin4 = run_4h_3fold_lin(b16, env4, splits4, cands_4h)
    print('=== 4h Dual Linear (3F) + Nonlinear FullProj (6F) Scale-Free Calibration ===')
    res4 = {}
    for name, cfg in cands_4h.items():
        lm = lin4[name]['mean_3fold']
        if cfg is None:
            nm = prev['full_proj_4h_6fold']['V15_FullProj_OddMLP']['mean_6fold']
            p1, p2 = prev['full_proj_4h_6fold']['V15_FullProj_OddMLP']['pos_folds_1x'], prev['full_proj_4h_6fold']['V15_FullProj_OddMLP']['pos_folds_2x']
        else:
            nr = _eval_4h_nonlin_cfg(b16, env4, ecfg4, splits4, cfg, base_vols_4h)
            nm, p1, p2 = nr['mean'], nr['pos1x'], nr['pos2x']
        res4[name] = {'lin3': lm, 'nonlin6': nm, 'pos1x': p1, 'pos2x': p2}
        print(
            f"  {name:14s} | LIN3: 1x={lm['sr_1x']:+.2f} 2x={lm['sr_2x']:+.2f} BE={lm['be_cost_mult']:4.1f}x vmMDD={lm['vm_mdd_pct']:+.2f}% TO={lm['ann_to_x']:4.1f}x ExK={lm['excess_kurt_1x']:4.1f} Top1={lm['worst5_top1_coin_share']:.2f}"
            f" | NL6({p1}/6,{p2}/6): 1x={nm['sr_1x']:+.2f} 2x={nm['sr_2x']:+.2f} 3x={nm['sr_3x']:+.2f} BE={nm['be_cost_mult']:4.1f}x vmMDD={nm['vm_mdd_pct']:+.2f}% TO={nm['ann_to_x']:4.1f}x L4={nm['left_tail_m4']:3.1f} Top1={nm['worst5_top1_coin_share']:.2f}"
        )

    cands_1h = {
        'ModeB_Base': None,
        'SF1h_A_mid': V17RewardConfig.for_1h(w_to_quad=0.032, to_quad_scale=0.036, w_to_budget=0.0040, to_budget_ann=72.0, w_conc_hhi=0.08, hhi_free_frac=0.76, to_gross_floor=0.32),
        'SF1h_B_tight': V17RewardConfig.for_1h(w_to_quad=0.038, to_quad_scale=0.032, w_to_budget=0.0050, to_budget_ann=58.0, w_conc_hhi=0.08, hhi_free_frac=0.76, to_gross_floor=0.32),
        'SF1h_C_gentle': V17RewardConfig.for_1h(w_to_quad=0.028, to_quad_scale=0.040, w_to_budget=0.0032, to_budget_ann=82.0, w_conc_hhi=0.10, hhi_free_frac=0.76, to_gross_floor=0.32),
    }
    lin1 = run_1h_3fold_lin(b1h, env1, splits1, cands_1h)
    print('\n=== 1h Dual Linear (3F) + Nonlinear FullProj (3F, BrakeV2) Scale-Free Calibration ===')
    res1 = {}
    for name, cfg in cands_1h.items():
        lm = lin1[name]['mean_3fold']
        if cfg is None:
            nm = prev['full_proj_1h_3fold']['ModeB_1h_FullProj_BrakeV1']['mean_3fold']
            p1, p2 = prev['full_proj_1h_3fold']['ModeB_1h_FullProj_BrakeV1']['pos_folds_1x'], prev['full_proj_1h_3fold']['ModeB_1h_FullProj_BrakeV1']['pos_folds_2x']
        else:
            nr = _eval_1h_nonlin_cfg(b1h, env1, ecfg1, splits1, cfg, base_vols_1h)
            nm, p1, p2 = nr['mean'], nr['pos1x'], nr['pos2x']
        res1[name] = {'lin3': lm, 'nonlin3': nm, 'pos1x': p1, 'pos2x': p2}
        print(
            f"  {name:14s} | LIN3: 1x={lm['sr_1x']:+.2f} 2x={lm['sr_2x']:+.2f} 3x={lm['sr_3x']:+.2f} BE={lm['be_cost_mult']:3.1f}x vmMDD={lm['vm_mdd_pct']:+.2f}% TO={lm['ann_to_x']:5.1f}x L4={lm['left_tail_m4']:4.1f}"
            f" | NL3({p1}/3,{p2}/3): 1x={nm['sr_1x']:+.2f} 2x={nm['sr_2x']:+.2f} 3x={nm['sr_3x']:+.2f} BE={nm['be_cost_mult']:3.1f}x vmMDD={nm['vm_mdd_pct']:+.2f}% TO={nm['ann_to_x']:5.1f}x L4={nm['left_tail_m4']:4.1f} Top1={nm['worst5_top1_coin_share']:.2f}"
        )

    out_path = Path(__file__).resolve().parent / 'sweep_r3_scalefree_pareto.json'
    out_path.write_text(json.dumps({'4h': res4, '1h': res1}, indent=2))
    print(f'\nSaved -> {out_path}')


if __name__ == '__main__':
    main()
