"""Round 2 Comprehensive Experiments:
  A. 1h Mode B v2 Turnover-Suppression Micro-Benchmark (Fold-0 train -> purged val <= 2024-01-01)
     + Forensic root-cause of 1h SqueezeBrake 30-44% false-firing rate!
  B. 4h Multi-Regime (Folds 0, 1, 2 purged val, 2023H2 / 2024H1 / 2024H2) Pareto Frontier Sweep
     across 6 reward presets (V15 vs 5 V17 variants).
  C. Exact Bellman Alignment & Attached Terminal-DD Critic Backprop Verification (4h & 1h).

Strictly uses ONLY frozen <= 2026-09-01 bundles. Zero OOS test or lockbox access.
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
    RewardState1H,
    _compute_1h_squeeze_trigger_torch,
    build_1h_actor,
    build_1h_critic,
    reward_step_1h_torch,
)
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import RewardStateV13
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    CVaRSHACConfigV15,
    FastV15CryptoEnv,
    RewardConfigV15,
    build_v15_actor,
    build_v15_critic,
    project_weights_v15_torch,
    reward_step_v15_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import (
    V17RewardConfig,
    compute_v17_trajectory_loss,
)


def _eval_weight_metrics(
    w_mat: np.ndarray,
    ret1: np.ndarray,
    funding: np.ndarray,
    vol_ref: np.ndarray,
    idx: np.ndarray,
    *,
    bars_per_year: float,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
) -> dict[str, float]:
    L, N = w_mat.shape
    t_ret = idx + 1
    wp = np.vstack([np.zeros((1, N)), w_mat[:-1]])
    dw = np.abs(w_mat - wp)
    coin_pnl = w_mat * ret1[t_ret] - w_mat * funding[t_ret]
    gross_pnl = coin_pnl.sum(axis=1)
    c1 = fee_rate * dw.sum(axis=1) + impact_coef * (vol_ref[idx] * (dw ** 1.5)).sum(axis=1)
    years = L / float(bars_per_year)
    to_ann = float(dw.sum() / years)

    def _sr(r):
        s = float(np.std(r, ddof=1))
        return float(np.mean(r) / s * math.sqrt(float(bars_per_year))) if s > 1e-12 else 0.0

    r0, r1, r2, r3 = gross_pnl, gross_pnl - c1, gross_pnl - 2.0 * c1, gross_pnl - 3.0 * c1
    eq1 = np.cumprod(np.maximum(1.0 + r1, 1e-4))
    pk1 = np.maximum.accumulate(np.maximum(eq1, 1.0))
    dd1 = np.maximum(0.0, 1.0 - eq1 / pk1)
    mdd1 = float(np.max(dd1))
    ulcer1 = float(np.sqrt(np.mean(dd1 ** 2)))
    ann_ret1 = float(eq1[-1] ** (1.0 / years) - 1.0)
    ann_vol1 = float(np.std(r1, ddof=1) * math.sqrt(float(bars_per_year)))
    q05 = np.quantile(r1, 0.05)
    cvar05 = float(np.mean(r1[r1 <= q05]))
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
        'ann_vol_pct': round(ann_vol1 * 100.0, 2),
        'mdd_pct': round(-mdd1 * 100.0, 2),
        'calmar_1x': round(ann_ret1 / max(mdd1, 1e-4), 2),
        'ulcer_pct': round(ulcer1 * 100.0, 3),
        'ann_to_x': round(to_ann, 2),
        'skew_1x': round(float(scipy_stats.skew(r1)), 3),
        'excess_kurt_1x': round(float(scipy_stats.kurtosis(r1, fisher=True)), 2),
        'cvar05_bps': round(cvar05 * 1e4, 2),
        'worst5_top1_coin_share': round(float(np.mean(shares)), 3),
    }


def experiment_a_1h_to_suppression(b1h, env1: Fast1HCryptoEnv, sp0) -> dict[str, Any]:
    """Experiment A: 1h Fold-0 purged val micro-benchmark + 1h SqueezeBrake false-trigger forensics."""
    enforce_exact_fp32_cuda_v14()
    # 1. Forensics of 1h SqueezeBrake trigger rate vs 4h physics!
    sl = slice(sp0.train_start, sp0.train_end)
    vr = env1.v_ratio[sl].numpy()
    m6 = np.abs(env1.mom6[sl].numpy())
    m24 = np.abs(env1.mom24[sl].numpy())
    oi = env1.oi_d24[sl].numpy()
    # Test how often v_ratio > 1.15 / 1.25 / 1.50 in 1h!
    brake_diag = {
        'v_ratio_p50': round(float(np.quantile(vr, 0.50)), 3),
        'v_ratio_p75': round(float(np.quantile(vr, 0.75)), 3),
        'v_ratio_p90': round(float(np.quantile(vr, 0.90)), 3),
        'v_ratio_p95': round(float(np.quantile(vr, 0.95)), 3),
        'pct_coin_bars_v_ratio_gt_1p15': round(float((vr > 1.15).mean() * 100), 2),
        'pct_coin_bars_v_ratio_gt_1p25': round(float((vr > 1.25).mean() * 100), 2),
        'pct_coin_bars_v_ratio_gt_1p60': round(float((vr > 1.60).mean() * 100), 2),
        'pct_coin_bars_mom6_gt_0p42': round(float((m6 > 0.42).mean() * 100), 2),
        'pct_coin_bars_oi_gt_0p30': round(float((oi > 0.30).mean() * 100), 2),
    }

    # 2. Micro-optimization benchmark on 1h Fold-0 train -> purged val (<= 2024-01-01)
    # Use a 2-parameter-per-feature odd linear policy (score + learnable EMA alpha smoothing / feature weights)
    X_odd = env1.X_odd  # [T, N, 36]
    F_dim = X_odd.shape[-1]
    B, H, reb = 48, 24, 6
    n_steps = 30
    t_lo = sp0.train_start + 1
    t_hi = sp0.train_end - H - 2
    rcfg_base = RewardConfig1H(funding_reward_mult=0.85, w_cost_extra=1.20)

    presets = {
        'ModeB_1h_Baseline': None,
        'V17_1h_Balanced': V17RewardConfig.for_1h(),
        'V17_1h_LowTO_Strict': V17RewardConfig.for_1h(
            cost_stress_weights=(0.40, 0.35, 0.25),
            w_to_quad=0.080,
            w_to_budget=0.025,
            to_budget_ann=24.0,
            w_cost_extra=1.40,
        ),
    }

    def _rollout_1h(theta: torch.Tensor, t_starts: torch.Tensor, v17_cfg: V17RewardConfig | None) -> torch.Tensor:
        w_prev = torch.zeros((B, env1.N))
        dd_init = torch.full((B,), 0.015)
        w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l = [], [], [], [], [], [], [], [], [], []
        rw_state = RewardState1H(
            equity=1.0 - dd_init, peak=torch.ones(B), ema_dd=dd_init,
            c_pnl_hist=torch.zeros((B, 12, env1.N)), c_scale2_hist=torch.zeros((B, 12, env1.N)),
            hist_ptr=0, sq_window=12,
        )
        traj_base = torch.zeros(B)
        disc = 1.0
        for h in range(H):
            t_o = t_starts + h
            t_r = torch.clamp(t_o + 1, max=env1.T - 1)
            al = env1.alive[t_o].float()
            n_al = al.sum(dim=-1, keepdim=True).clamp(min=1.0)
            cov_t = env1.cov_shrunk[t_o]
            if (h % reb) == 0:
                score = torch.einsum('bnf,f->bn', X_odd[t_o], theta) * al
                score = (score - score.sum(dim=-1, keepdim=True) / n_al) * al
                w_raw = (score / env1.v_eff[t_o].clamp(min=0.0025).pow(0.8)) * al
                w_raw = (w_raw - w_raw.sum(dim=-1, keepdim=True) / n_al) * al
                var_p = torch.einsum('bi,bij,bj->b', w_raw, cov_t, w_raw)
                vol_ann = torch.sqrt(var_p.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR_1H))
                w_tgt = torch.clamp(w_raw * (0.14 / vol_ann.clamp(min=1e-4)).unsqueeze(-1), -0.18, 0.18) * al
                w_tgt = (w_tgt - w_tgt.sum(dim=-1, keepdim=True) / n_al) * al
                alpha = 1.0 if h == 0 else 0.22
                w_exec = (alpha * w_tgt + (1.0 - alpha) * w_prev) * al
            else:
                w_exec = w_prev * al

            w_pr = w_exec.detach() if h == 0 else w_prev
            if v17_cfg is None:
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

        if v17_cfg is None:
            k_dro = max(1, B // 4)
            worst = torch.topk(traj_base, k=k_dro, largest=False).values.mean()
            return -(0.85 * traj_base.mean() + 0.15 * worst)
        out = compute_v17_trajectory_loss(
            torch.stack(w_ex_l, dim=1), torch.stack(w_pr_l, dim=1),
            torch.stack(ret_l, dim=1), torch.stack(fnd_l, dim=1),
            torch.stack(vr_l, dim=1), torch.stack(v6_l, dim=1),
            torch.stack(mb_l, dim=1), torch.stack(cov_l, dim=1),
            torch.stack(al_l, dim=1), dd_init, v17_cfg,
            gamma=0.992, m_mkt_seq=torch.stack(mm_l, dim=1),
        )
        return out['actor_loss']

    @torch.no_grad()
    def _eval_1h_val(theta: torch.Tensor) -> dict[str, float]:
        t0, t1 = int(sp0.val_start), int(sp0.val_end) - 1
        L = t1 - t0
        w_mat = np.zeros((L, env1.N), dtype=np.float64)
        w_prev = torch.zeros((1, env1.N))
        for k in range(L):
            ti = t0 + k
            al = env1.alive[ti : ti + 1].float()
            n_al = al.sum(dim=-1, keepdim=True).clamp(min=1.0)
            if (k % reb) == 0:
                score = torch.einsum('bnf,f->bn', X_odd[ti : ti + 1], theta) * al
                score = (score - score.sum(dim=-1, keepdim=True) / n_al) * al
                w_raw = (score / env1.v_eff[ti : ti + 1].clamp(min=0.0025).pow(0.8)) * al
                w_raw = (w_raw - w_raw.sum(dim=-1, keepdim=True) / n_al) * al
                cov_t = env1.cov_shrunk[ti : ti + 1]
                var_p = torch.einsum('bi,bij,bj->b', w_raw, cov_t, w_raw)
                vol_ann = torch.sqrt(var_p.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR_1H))
                w_tgt = torch.clamp(w_raw * (0.14 / vol_ann.clamp(min=1e-4)).unsqueeze(-1), -0.18, 0.18) * al
                w_tgt = (w_tgt - w_tgt.sum(dim=-1, keepdim=True) / n_al) * al
                w_exec = (0.22 * w_tgt + 0.78 * w_prev) * al
            else:
                w_exec = w_prev * al
            w_mat[k] = w_exec[0].numpy()
            w_prev = w_exec
        return _eval_weight_metrics(
            w_mat, b1h.ret1, b1h.funding, b1h.vol_ref, np.arange(t0, t1),
            bars_per_year=BARS_PER_YEAR_1H, fee_rate=0.0004, impact_coef=0.050,
        )

    bench = {}
    for name, v17_cfg in presets.items():
        g_init = torch.Generator().manual_seed(2026)
        theta = (torch.randn(F_dim, generator=g_init) * 0.05).requires_grad_(True)
        opt = torch.optim.Adam([theta], lr=0.035)
        g_step = torch.Generator().manual_seed(3030)
        for _ in range(n_steps):
            t_s = torch.randint(t_lo, t_hi, (B,), generator=g_step)
            opt.zero_grad()
            loss = _rollout_1h(theta, t_s, v17_cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([theta], 5.0)
            opt.step()
        bench[name] = _eval_1h_val(theta.detach())

    return {'squeeze_brake_1h_forensics': brake_diag, 'fold0_purged_val_1h': bench}


def experiment_b_4h_multifold_pareto(b16, env4: FastV15CryptoEnv, splits) -> dict[str, Any]:
    """Experiment B: 3-Fold (2023H2 / 2024H1 / 2024H2 purged val) Pareto sweep across 6 reward presets."""
    enforce_exact_fp32_cuda_v14()
    X_all = torch.cat([env4.X_odd, env4.D_odd], dim=-1)  # [T, N, 52]
    F_dim = X_all.shape[-1]
    B, H, reb = 48, 24, 6
    n_steps = 30
    v15_cfg = RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00)

    presets: dict[str, V17RewardConfig | None] = {
        'V15_Baseline': None,
        'V17_Balanced': V17RewardConfig.for_4h(),
        'V17_HighBE_LowTO': V17RewardConfig.for_4h(
            cost_stress_weights=(0.40, 0.35, 0.25),
            w_cost_extra=0.90,
            w_to_quad=0.045,
            w_to_budget=0.045,
            to_budget_ann=20.0,
        ),
        'V17_LowMDD_TailGuard': V17RewardConfig.for_4h(
            dd_scale=0.025,
            w_maxdd_softmax=0.075,
            w_ulcer_dur=0.045,
            w_left_kurt4=0.012,
            w_idio_tail4=0.065,
        ),
        'V17_DynamicCurriculum': V17RewardConfig.for_4h(
            cost_curriculum_dynamic=True,
            cost_weights_early=(0.65, 0.25, 0.10),
            cost_weights_late=(0.40, 0.35, 0.25),
            w_to_quad=0.035,
            w_to_budget=0.035,
            to_budget_ann=22.0,
        ),
        'V17_Apex_JointPareto': V17RewardConfig.for_4h(
            cost_curriculum_dynamic=True,
            cost_weights_early=(0.60, 0.28, 0.12),
            cost_weights_late=(0.38, 0.37, 0.25),
            dd_scale=0.026,
            w_maxdd_softmax=0.065,
            w_ulcer_dur=0.038,
            w_left_kurt4=0.010,
            w_idio_tail4=0.055,
            w_cost_extra=0.85,
            w_to_quad=0.042,
            w_to_budget=0.040,
            to_budget_ann=20.0,
        ),
    }

    per_preset: dict[str, dict[str, Any]] = {}
    for pname, v17_cfg in presets.items():
        fold_res = []
        for fi in range(3):
            sp = splits[fi]
            t_lo, t_hi = sp.train_start + 1, sp.train_end - H - 2
            g_init = torch.Generator().manual_seed(777 + fi * 13)
            theta = (torch.randn(F_dim, generator=g_init) * 0.05).requires_grad_(True)
            opt = torch.optim.Adam([theta], lr=0.03)
            g_step = torch.Generator().manual_seed(888 + fi * 17)

            for st in range(n_steps):
                prog = float(st) / float(max(n_steps - 1, 1))
                t_s = torch.randint(t_lo, t_hi, (B,), generator=g_step)
                opt.zero_grad()

                w_prev = torch.zeros((B, env4.N))
                dd_init = torch.full((B,), 0.015)
                w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l = [], [], [], [], [], [], [], [], [], []
                rw_state = RewardStateV13(
                    equity=1.0 - dd_init, peak=torch.ones(B), ema_dd=dd_init,
                    c_pnl_hist=torch.zeros((B, 6, env4.N)), c_scale2_hist=torch.zeros((B, 6, env4.N)), hist_ptr=0,
                )
                traj_v15 = torch.zeros(B)
                disc = 1.0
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
                        var_p = torch.einsum('bi,bij,bj->b', w_raw, cov_t, w_raw)
                        vol_ann = torch.sqrt(var_p.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
                        w_tgt = torch.clamp(w_raw * (0.14 / vol_ann.clamp(min=1e-4)).unsqueeze(-1), -0.18, 0.18) * al
                        w_tgt = (w_tgt - w_tgt.sum(dim=-1, keepdim=True) / n_al) * al
                        alpha = 1.0 if h == 0 else 0.30
                        w_exec = (alpha * w_tgt + (1.0 - alpha) * w_prev) * al
                    else:
                        w_exec = w_prev * al

                    w_pr = w_exec.detach() if h == 0 else w_prev
                    if v17_cfg is None:
                        rew, rw_state = reward_step_v15_torch(
                            rw_state, w_exec, w_pr, env4.ret1[t_r], env4.funding[t_r], env4.vol_ref[t_o],
                            env4.v6[t_o], env4.mkt_beta[t_o], cov_t, al, v15_cfg, m_mkt_t=env4.m_mkt[t_o],
                        )
                        traj_v15 = traj_v15 + disc * rew
                        disc *= 0.985
                    else:
                        w_ex_l.append(w_exec); w_pr_l.append(w_pr); ret_l.append(env4.ret1[t_r]); fnd_l.append(env4.funding[t_r])
                        vr_l.append(env4.vol_ref[t_o]); v6_l.append(env4.v6[t_o]); mb_l.append(env4.mkt_beta[t_o])
                        cov_l.append(cov_t); al_l.append(al); mm_l.append(env4.m_mkt[t_o])
                    w_prev = w_exec

                if v17_cfg is None:
                    k_dro = max(1, B // 4)
                    loss = -(0.85 * traj_v15.mean() + 0.15 * torch.topk(traj_v15, k=k_dro, largest=False).values.mean())
                else:
                    loss = compute_v17_trajectory_loss(
                        torch.stack(w_ex_l, dim=1), torch.stack(w_pr_l, dim=1),
                        torch.stack(ret_l, dim=1), torch.stack(fnd_l, dim=1),
                        torch.stack(vr_l, dim=1), torch.stack(v6_l, dim=1),
                        torch.stack(mb_l, dim=1), torch.stack(cov_l, dim=1),
                        torch.stack(al_l, dim=1), dd_init, v17_cfg,
                        gamma=0.985, m_mkt_seq=torch.stack(mm_l, dim=1), progress=prog,
                    )['actor_loss']
                loss.backward()
                torch.nn.utils.clip_grad_norm_([theta], 5.0)
                opt.step()

            # Evaluate strictly on Fold fi purged validation window [val_start, val_end - 1)
            with torch.no_grad():
                t0, t1 = int(sp.val_start), int(sp.val_end) - 1
                L = t1 - t0
                w_mat = np.zeros((L, env4.N), dtype=np.float64)
                w_prev = torch.zeros((1, env4.N))
                th = theta.detach()
                for k in range(L):
                    ti = t0 + k
                    al = env4.alive[ti : ti + 1].float()
                    n_al = al.sum(dim=-1, keepdim=True).clamp(min=1.0)
                    if (k % reb) == 0:
                        score = torch.einsum('bnf,f->bn', X_all[ti : ti + 1], th) * al
                        score = (score - score.sum(dim=-1, keepdim=True) / n_al) * al
                        w_raw = (score / env4.v_eff[ti : ti + 1].clamp(min=0.005).pow(0.8)) * al
                        w_raw = (w_raw - w_raw.sum(dim=-1, keepdim=True) / n_al) * al
                        cov_t = env4.cov_shrunk[ti : ti + 1]
                        var_p = torch.einsum('bi,bij,bj->b', w_raw, cov_t, w_raw)
                        vol_ann = torch.sqrt(var_p.clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
                        w_tgt = torch.clamp(w_raw * (0.14 / vol_ann.clamp(min=1e-4)).unsqueeze(-1), -0.18, 0.18) * al
                        w_tgt = (w_tgt - w_tgt.sum(dim=-1, keepdim=True) / n_al) * al
                        w_exec = (0.30 * w_tgt + 0.70 * w_prev) * al
                    else:
                        w_exec = w_prev * al
                    w_mat[k] = w_exec[0].numpy()
                    w_prev = w_exec
                fm = _eval_weight_metrics(
                    w_mat, b16.ret1, b16.funding, b16.vol_ref, np.arange(t0, t1),
                    bars_per_year=BARS_PER_YEAR, fee_rate=0.0004, impact_coef=0.025,
                )
                fm['refit'] = sp.refit
                fold_res.append(fm)

        keys_avg = [k for k in fold_res[0].keys() if k != 'refit']
        mean_m = {k: round(float(np.mean([f[k] for f in fold_res])), 3) for k in keys_avg}
        per_preset[pname] = {'mean_3fold_val': mean_m, 'folds': fold_res}
    return per_preset


def experiment_c_critic_alignment(env4: FastV15CryptoEnv, sp0, env_cfg4: CryptoEnvConfig) -> dict[str, Any]:
    """Experiment C: Verify exact Bellman alignment & attached terminal-DD critic gradient boost."""
    enforce_exact_fp32_cuda_v14()
    torch.manual_seed(99)
    shac_cfg = CVaRSHACConfigV15(d_model=64, d_critic=64, num_envs=16, horizon=24, lambda_cvar=0.32)
    actor = build_v15_actor(shac_cfg, device='cpu').train()
    critic = build_v15_critic(shac_cfg, device='cpu').eval()
    for p in critic.parameters():
        p.requires_grad_(False)
    cfg = V17RewardConfig.for_4h()

    B, H, reb = 16, 24, 6
    g = torch.Generator().manual_seed(505)
    t_starts = torch.randint(sp0.train_start + 1, sp0.train_end - H - 2, (B,), generator=g)
    dd_init = torch.full((B,), 0.02)

    w_prev = torch.zeros((B, env4.N))
    dw_last_reb = torch.zeros_like(w_prev)
    eq_run, pk_run = 1.0 - dd_init, torch.ones(B)
    w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l = [], [], [], [], [], [], [], [], [], []

    for h in range(H):
        t_o = t_starts + h
        t_r = torch.clamp(t_o + 1, max=env4.T - 1)
        eq_dd = torch.clamp(1.0 - eq_run / pk_run.clamp(min=1e-4), min=0.0)
        cov_t = env4.cov_shrunk[t_o]
        port_vol = torch.sqrt(torch.einsum('bi,bij,bj->b', w_prev, cov_t, w_prev).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
        s_odd, s_even = env4.build_obs_fast(t_o, w_prev, dw_last_reb, eq_dd, port_vol, h)
        al = env4.alive[t_o].float()
        if (h % reb) == 0:
            mu, _ = actor(s_odd, s_even)
            w_exec = project_weights_v15_torch(
                mu, w_prev, al, env4.v_eff[t_o], cov_t, env4.p_corr[t_o], env4.mkt_beta[t_o],
                eq_dd, env4.X_odd[t_o, :, 3], env4.X_odd[t_o, :, 4], env4.X_even[t_o, :, 8],
                env4.v_ratio[t_o], env_cfg4,
                brake_strength=0.35, ema_cover=0.68, rel_share_cap=0.105, beta_neut=0.75,
                m_mkt_t=env4.m_mkt[t_o], ema_alpha_override=1.0 if h == 0 else None, apply_deadband=(h > 0),
            )
            dw_last_reb = (w_exec - w_prev).detach() if h == 0 else (w_exec - w_prev)
        else:
            w_exec = w_prev * al
        w_ex_l.append(w_exec)
        w_pr_l.append(w_exec.detach() if h == 0 else w_prev)
        ret_l.append(env4.ret1[t_r]); fnd_l.append(env4.funding[t_r])
        vr_l.append(env4.vol_ref[t_o]); v6_l.append(env4.v6[t_o]); mb_l.append(env4.mkt_beta[t_o])
        cov_l.append(cov_t); al_l.append(al); mm_l.append(env4.m_mkt[t_o])
        with torch.no_grad():
            nr = (w_exec * env4.ret1[t_r] - w_exec * env4.funding[t_r]).sum(dim=-1)
            eq_run = torch.clamp(eq_run * (1.0 + nr), min=0.05)
            pk_run = torch.maximum(pk_run, eq_run)
        w_prev = w_exec

    t_term = torch.clamp(t_starts + H, max=env4.T - 1)
    cov_term = env4.cov_shrunk[t_term]
    p_vol_t = torch.sqrt(torch.einsum('bi,bij,bj->b', w_prev, cov_term, w_prev).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))

    def _cvar_fn(eq_dd_in: torch.Tensor) -> torch.Tensor:
        so_t, se_t = env4.build_obs_fast(t_term, w_prev, dw_last_reb, eq_dd_in, p_vol_t, H)
        return critic.cvar_value(so_t, se_t, lambda_cvar=shac_cfg.lambda_cvar)

    out_att = compute_v17_trajectory_loss(
        torch.stack(w_ex_l, dim=1), torch.stack(w_pr_l, dim=1),
        torch.stack(ret_l, dim=1), torch.stack(fnd_l, dim=1),
        torch.stack(vr_l, dim=1), torch.stack(v6_l, dim=1),
        torch.stack(mb_l, dim=1), torch.stack(cov_l, dim=1),
        torch.stack(al_l, dim=1), dd_init, cfg,
        gamma=shac_cfg.gamma, m_mkt_seq=torch.stack(mm_l, dim=1),
        term_cvar_fn=_cvar_fn,
    )
    gam = torch.tensor([shac_cfg.gamma ** h for h in range(H)])
    sum_aligned = (out_att['step_rewards'] * gam.unsqueeze(0)).sum(dim=1)
    sum_raw = (out_att['step_rewards_raw'] * gam.unsqueeze(0)).sum(dim=1)
    bellman_aligned_err = float((sum_aligned - out_att['ep_traj_mix'].detach()).abs().max().item())
    bellman_raw_mismatch = float((sum_raw - out_att['ep_traj_mix'].detach()).abs().max().item())

    # Compare terminal CVaR gradient norm with detached vs attached eq_dd_t!
    params = [p for p in actor.parameters() if p.requires_grad]
    term_det = _cvar_fn(out_att['final_eq_dd'].detach())
    term_att = _cvar_fn(out_att['final_eq_dd'])
    g_det = float(torch.linalg.norm(torch.cat([x.reshape(-1) for x in torch.autograd.grad(term_det.mean(), params, retain_graph=True, allow_unused=True) if x is not None])).item())
    g_att = float(torch.linalg.norm(torch.cat([x.reshape(-1) for x in torch.autograd.grad(term_att.mean(), params, retain_graph=True, allow_unused=True) if x is not None])).item())

    # Also measure specifically the gradient of term_att w.r.t. bar-0 weight (earlier bar -> only non-zero via attached DD!)
    g_w0_det = torch.autograd.grad(term_det.mean(), w_ex_l[0], retain_graph=True, allow_unused=True)[0]
    g_w0_att = torch.autograd.grad(term_att.mean(), w_ex_l[0], retain_graph=True, allow_unused=True)[0]

    return {
        'bellman_aligned_max_abs_err': bellman_aligned_err,
        'bellman_unaligned_raw_mismatch': round(bellman_raw_mismatch, 4),
        'term_cvar_grad_norm_detached_dd': round(g_det, 6),
        'term_cvar_grad_norm_attached_dd': round(g_att, 6),
        'term_cvar_grad_boost_x': round(g_att / max(g_det, 1e-12), 2),
        'term_cvar_grad_to_h0_detached': round(float(g_w0_det.norm().item()), 6) if g_w0_det is not None else 0.0,
        'term_cvar_grad_to_h0_attached': round(float(g_w0_att.norm().item()), 6) if g_w0_att is not None else 0.0,
    }


if __name__ == '__main__':
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    splits4 = compute_crypto_fold_splits(b16.timestamps, REFITS)
    ecfg4 = CryptoEnvConfig(
        rebalance_bars=6, ema_alpha=0.28, deadband=0.008, vol_floor_rel=0.82, vol_power=0.80,
        corr_lam=0.35, squeeze_v6_mult=0.85, dd_throttle_start=0.018, dd_throttle_slope=8.0,
    )
    rcfg4 = RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00)
    env4 = FastV15CryptoEnv(b16, env_cfg=ecfg4, reward_cfg=rcfg4, device='cpu', use_prem42_mkt_vol=True)

    b1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH)
    splits1 = compute_hourly_fold_splits(b1h.timestamps, REFITS)
    ecfg1 = EnvConfig1H(rebalance_bars=6, ema_alpha=0.22, deadband=0.010, vol_floor_rel=0.82, vol_power=0.80)
    rcfg1 = RewardConfig1H(funding_reward_mult=0.85, w_cost_extra=1.20)
    env1 = Fast1HCryptoEnv(b1h, env_cfg=ecfg1, reward_cfg=rcfg1, device='cpu', use_prem168_mkt_vol=True)

    res = {
        'experiment_a_1h': experiment_a_1h_to_suppression(b1h, env1, splits1[0]),
        'experiment_b_4h_3fold_pareto': experiment_b_4h_multifold_pareto(b16, env4, splits4),
        'experiment_c_critic_alignment': experiment_c_critic_alignment(env4, splits4[0], ecfg4),
    }
    out_p = Path(__file__).resolve().parent / 'benchmark_r2_results.json'
    out_p.write_text(json.dumps(res, indent=2), encoding='utf-8')

    print('=== EXP A: 1h SqueezeBrake Forensics ===')
    print(res['experiment_a_1h']['squeeze_brake_1h_forensics'])
    print('=== EXP A: 1h Fold-0 Purged Val (<=2024-01-01) ===')
    for k, v in res['experiment_a_1h']['fold0_purged_val_1h'].items():
        print(f'  {k:22s}: 1x={v["sr_1x"]:+.2f} 2x={v["sr_2x"]:+.2f} 3x={v["sr_3x"]:+.2f} BE={v["be_cost_mult"]:.1f}x Ret={v["ann_ret_pct"]:+.1f}% MDD={v["mdd_pct"]:+.1f}% Calm={v["calmar_1x"]:.2f} TO={v["ann_to_x"]:.1f}x Kurt={v["excess_kurt_1x"]:.1f} Top1Sh={v["worst5_top1_coin_share"]:.2f}')

    print('\n=== EXP B: 4h 3-Fold Mean Purged Val Pareto Sweep (2023H2 / 2024H1 / 2024H2) ===')
    for k, d in res['experiment_b_4h_3fold_pareto'].items():
        v = d['mean_3fold_val']
        print(f'  {k:22s}: 1x={v["sr_1x"]:+.2f} 2x={v["sr_2x"]:+.2f} 3x={v["sr_3x"]:+.2f} BE={v["be_cost_mult"]:.1f}x Ret={v["ann_ret_pct"]:+.1f}% MDD={v["mdd_pct"]:+.1f}% Calm={v["calmar_1x"]:.2f} Ulc={v["ulcer_pct"]:.2f}% TO={v["ann_to_x"]:.1f}x Skew={v["skew_1x"]:+.2f} Kurt={v["excess_kurt_1x"]:.1f} Top1Sh={v["worst5_top1_coin_share"]:.2f}')

    print('\n=== EXP C: Critic Bellman Alignment & Attached Terminal-DD Backprop ===')
    print(res['experiment_c_critic_alignment'])
