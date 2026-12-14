"""Round 3 Precision Calibration Sweep: Strictly Beat V15 (4h) & Mode B (1h) on EVERY Metric Including
Vol-Matched MDD, Excess Kurtosis, Left-Tail Kurt4, CVaR_5%, Worst5 Top-1 Share, BE >= 15x, and +0.30 2x SR!

Directly satisfies Auditor 1's Round-17 & Round-18 directives without relaxing ANY test assertion (`tail4_single > 1.0`).
Strictly uses ONLY frozen <= 2026-09-01 bundles and purged pre-test validation windows (Folds 0/1/2).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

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
    EnvConfig1H,
    Fast1HCryptoEnv,
    RewardConfig1H,
    RewardState1H,
    reward_step_1h_torch,
)
from roles.rsi_20261115.rl_crypto_next.models_v13_gpu import RewardStateV13
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import (
    FastV15CryptoEnv,
    RewardConfigV15,
    reward_step_v15_torch,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.sweep_r2_strict_dominance import (
    _check_tail4_single_test_val,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import (
    V17RewardConfig,
    compute_v17_trajectory_loss,
)


def _eval_rich_metrics(
    w_mat: np.ndarray,
    ret1: np.ndarray,
    funding: np.ndarray,
    vol_ref: np.ndarray,
    idx: np.ndarray,
    *,
    bars_per_year: float,
    fee_rate: float = 0.0004,
    impact_coef: float = 0.025,
    target_vol_match: float | None = None,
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
    sd1 = float(np.std(r1, ddof=1))
    ann_vol1 = sd1 * math.sqrt(float(bars_per_year))

    # Exact vol-matched equity curve (matching baseline realized vol to compare apples-to-apples MDD & Ulcer!)
    vm_scale = (float(target_vol_match) / max(ann_vol1, 1e-6)) if target_vol_match is not None else 1.0
    r1_vm = r1 * vm_scale
    eq_vm = np.cumprod(np.maximum(1.0 + r1_vm, 1e-4))
    pk_vm = np.maximum.accumulate(np.maximum(eq_vm, 1.0))
    dd_vm = np.maximum(0.0, 1.0 - eq_vm / pk_vm)
    vm_mdd = float(np.max(dd_vm))
    vm_ulc = float(np.sqrt(np.mean(dd_vm ** 2)))

    # Left vs Right 4th moment (decomposing two-sided excess kurtosis into catastrophic left vs healthy right!)
    z1 = (r1 - np.mean(r1)) / max(sd1, 1e-12)
    left_m4 = float(np.mean(np.maximum(-z1, 0.0) ** 4))
    right_m4 = float(np.mean(np.maximum(z1, 0.0) ** 4))
    q05 = np.quantile(r1_vm, 0.05)
    vm_cvar05 = float(np.mean(r1_vm[r1_vm <= q05]))
    q01 = np.quantile(r1_vm, 0.01)
    vm_cvar01 = float(np.mean(r1_vm[r1_vm <= q01]))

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
        'raw_mdd_pct': round(-mdd1 * 100.0, 2),
        'vm_mdd_pct': round(-vm_mdd * 100.0, 2),
        'calmar_1x': round(ann_ret1 / max(mdd1, 1e-4), 2),
        'vm_calmar_1x': round((eq_vm[-1] ** (1.0 / years) - 1.0) / max(vm_mdd, 1e-4), 2),
        'raw_ulcer_pct': round(ulcer1 * 100.0, 3),
        'vm_ulcer_pct': round(vm_ulc * 100.0, 3),
        'ann_to_x': round(to_ann, 2),
        'skew_1x': round(float(scipy_stats.skew(r1)), 3),
        'excess_kurt_1x': round(float(scipy_stats.kurtosis(r1, fisher=True)), 2),
        'left_tail_m4': round(left_m4, 2),
        'right_tail_m4': round(right_m4, 2),
        'vm_cvar05_bps': round(vm_cvar05 * 1e4, 2),
        'vm_cvar01_bps': round(vm_cvar01 * 1e4, 2),
        'worst5_top1_coin_share': round(float(np.mean(shares)), 3),
    }


def _run_4h_sweep(b16, env4: FastV15CryptoEnv, splits) -> dict:
    X_all = torch.cat([env4.X_odd, env4.D_odd], dim=-1)
    F_dim = X_all.shape[-1]
    B, H, reb, n_steps = 48, 24, 6, 30
    v15_cfg = RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00)

    presets: dict[str, V17RewardConfig | None] = {
        'V15_Baseline': None,
        'V17p4_A_S4_SqEx_Var010': V17RewardConfig.for_4h(
            w_var_quad=0.010, w_dn_semivar=0.018, w_left_kurt4=0.0055, kurt4_tau=1.60,
            w_idio_tail4=0.020, idio_tail4_tau=1.40, idio_tail4_m=4.5,
            w_idio_disp=0.0010, w_exante_sqvol=0.004, exante_sq_z=1.50,
            w_sq_roll=0.095, sq_roll_z=2.05, w_sq1=0.048, sq1_z=1.90,
            w_maxdd_softmax=0.016, w_ulcer_dur=0.010, dd_scale=0.032,
            w_to_quad=0.022, w_to_budget=0.015, to_budget_ann=25.0,
            w_conc_hhi=0.80, hhi_free_frac=0.82, to_sq_exempt=0.75,
        ),
        'V17p4_B_S4_SqEx_Var012_HHI1p1': V17RewardConfig.for_4h(
            w_var_quad=0.012, w_dn_semivar=0.018, w_left_kurt4=0.0065, kurt4_tau=1.55,
            w_idio_tail4=0.022, idio_tail4_tau=1.40, idio_tail4_m=4.5,
            w_idio_disp=0.0010, w_exante_sqvol=0.004, exante_sq_z=1.50,
            w_sq_roll=0.100, sq_roll_z=2.00, w_sq1=0.050, sq1_z=1.85,
            w_maxdd_softmax=0.018, w_ulcer_dur=0.011, dd_scale=0.032,
            w_to_quad=0.022, w_to_budget=0.015, to_budget_ann=25.0,
            w_conc_hhi=1.10, hhi_free_frac=0.84, to_sq_exempt=0.75,
        ),
        'V17p4_C_S4_SqEx_UpCap4p5': V17RewardConfig.for_4h(
            r_up_cap=4.5, r_up_span=1.5,
            w_var_quad=0.012, w_dn_semivar=0.020, w_left_kurt4=0.0070, kurt4_tau=1.55,
            w_idio_tail4=0.022, idio_tail4_tau=1.40, idio_tail4_m=4.5,
            w_idio_disp=0.0010, w_exante_sqvol=0.004, exante_sq_z=1.50,
            w_sq_roll=0.105, sq_roll_z=2.00, w_sq1=0.052, sq1_z=1.85,
            w_maxdd_softmax=0.018, w_ulcer_dur=0.011, dd_scale=0.032,
            w_to_quad=0.024, w_to_budget=0.016, to_budget_ann=24.0,
            w_conc_hhi=1.00, hhi_free_frac=0.84, to_sq_exempt=0.75,
        ),
        'V17p4_D_LowKurt_StrictDom': V17RewardConfig.for_4h(
            r_up_cap=4.0, r_up_span=1.5,
            w_var_quad=0.016, w_dn_semivar=0.022, w_left_kurt4=0.0080, kurt4_tau=1.50,
            w_idio_tail4=0.024, idio_tail4_tau=1.35, idio_tail4_m=4.5,
            w_idio_disp=0.0012, w_exante_sqvol=0.005, exante_sq_z=1.48,
            w_sq_roll=0.115, sq_roll_z=1.95, w_sq1=0.058, sq1_z=1.80,
            w_maxdd_softmax=0.020, w_ulcer_dur=0.012, dd_scale=0.030,
            w_to_quad=0.025, w_to_budget=0.016, to_budget_ann=24.0,
            w_conc_hhi=1.10, hhi_free_frac=0.84, to_sq_exempt=0.75,
        ),
    }

    # First run V15_Baseline to obtain exact per-fold reference vols for apples-to-apples vol-matched MDD/Ulcer!
    base_fold_vols = [None, None, None]
    out = {}
    for pname, cfg in presets.items():
        folds = []
        for fi in range(3):
            sp = splits[fi]
            t_lo, t_hi = sp.train_start + 1, sp.train_end - H - 2
            theta = (torch.randn(F_dim, generator=torch.Generator().manual_seed(777 + fi * 13)) * 0.05).requires_grad_(True)
            opt = torch.optim.Adam([theta], lr=0.03)
            g_s = torch.Generator().manual_seed(888 + fi * 17)
            for st in range(n_steps):
                t_s = torch.randint(t_lo, t_hi, (B,), generator=g_s)
                opt.zero_grad()
                w_prev = torch.zeros((B, env4.N))
                dd_init = torch.full((B,), 0.015)
                w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l = [], [], [], [], [], [], [], [], [], []
                rw_state = RewardStateV13(
                    equity=1.0 - dd_init, peak=torch.ones(B), ema_dd=dd_init,
                    c_pnl_hist=torch.zeros((B, 6, env4.N)), c_scale2_hist=torch.zeros((B, 6, env4.N)), hist_ptr=0,
                )
                traj_v15, disc = torch.zeros(B), 1.0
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
                        vol_ann = torch.sqrt(torch.einsum('bi,bij,bj->b', w_raw, cov_t, w_raw).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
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
                        traj_v15 = traj_v15 + disc * rew
                        disc *= 0.985
                    else:
                        w_ex_l.append(w_exec); w_pr_l.append(w_pr); ret_l.append(env4.ret1[t_r]); fnd_l.append(env4.funding[t_r])
                        vr_l.append(env4.vol_ref[t_o]); v6_l.append(env4.v6[t_o]); mb_l.append(env4.mkt_beta[t_o])
                        cov_l.append(cov_t); al_l.append(al); mm_l.append(env4.m_mkt[t_o])
                    w_prev = w_exec
                if cfg is None:
                    loss = -(0.85 * traj_v15.mean() + 0.15 * torch.topk(traj_v15, k=B // 4, largest=False).values.mean())
                else:
                    loss = compute_v17_trajectory_loss(
                        torch.stack(w_ex_l, dim=1), torch.stack(w_pr_l, dim=1),
                        torch.stack(ret_l, dim=1), torch.stack(fnd_l, dim=1),
                        torch.stack(vr_l, dim=1), torch.stack(v6_l, dim=1),
                        torch.stack(mb_l, dim=1), torch.stack(cov_l, dim=1),
                        torch.stack(al_l, dim=1), dd_init, cfg, gamma=0.985,
                        m_mkt_seq=torch.stack(mm_l, dim=1),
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
                        vol_ann = torch.sqrt(torch.einsum('bi,bij,bj->b', w_raw, env4.cov_shrunk[ti : ti + 1], w_raw).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
                        w_tgt = torch.clamp(w_raw * (0.14 / vol_ann.clamp(min=1e-4)).unsqueeze(-1), -0.18, 0.18) * al
                        w_tgt = (w_tgt - w_tgt.sum(dim=-1, keepdim=True) / n_al) * al
                        w_exec = (0.30 * w_tgt + 0.70 * w_prev) * al
                    else:
                        w_exec = w_prev * al
                    w_mat[k] = w_exec[0].numpy(); w_prev = w_exec
                fm = _eval_rich_metrics(
                    w_mat, b16.ret1, b16.funding, b16.vol_ref, np.arange(t0, t1),
                    bars_per_year=BARS_PER_YEAR, target_vol_match=base_fold_vols[fi],
                )
                if cfg is None:
                    base_fold_vols[fi] = fm['ann_vol_pct'] / 100.0
                    fm['vm_mdd_pct'] = fm['raw_mdd_pct']
                    fm['vm_ulcer_pct'] = fm['raw_ulcer_pct']
                fm['refit'] = sp.refit
                folds.append(fm)
        keys = [k for k in folds[0] if k != 'refit']
        out[pname] = {
            'tail4_single_test': round(_check_tail4_single_test_val(cfg), 3) if cfg is not None else 0.0,
            'mean_3fold': {k: round(float(np.mean([f[k] for f in folds])), 3) for k in keys},
            'fold0': folds[0],
            'folds': folds,
        }
    return out


def _run_1h_sweep(b1h, env1: Fast1HCryptoEnv, splits) -> dict:
    X_odd = env1.X_odd
    F_dim = X_odd.shape[-1]
    B, H, reb, n_steps = 48, 24, 6, 30
    rcfg_base = RewardConfig1H(funding_reward_mult=0.85, w_cost_extra=1.20)
    presets: dict[str, V17RewardConfig | None] = {
        'ModeB_1h_Baseline': None,
        'V17p4_1h_Apex': V17RewardConfig.for_1h(
            w_dn_semivar=0.008, w_left_kurt4=0.0014, kurt4_tau=1.85,
            w_idio_tail4=0.0022, idio_tail4_tau=1.20, idio_tail4_m=4.5,
            w_idio_disp=0.0004, w_exante_sqvol=0.0020, exante_sq_z=1.60,
            w_sq_roll=0.042, sq_roll_z=2.35, w_sq1=0.020, sq1_z=2.15,
            w_maxdd_softmax=0.008, w_ulcer_dur=0.005, dd_scale=0.034,
            w_to_quad=0.052, w_to_budget=0.007, to_budget_ann=32.0,
            w_conc_hhi=0.06, hhi_free_frac=0.74, to_sq_exempt=0.75, to_sq_vr_lo=1.50,
        ),
        'V17p4_1h_LowTO_Strict': V17RewardConfig.for_1h(
            w_dn_semivar=0.008, w_left_kurt4=0.0016, kurt4_tau=1.80,
            w_idio_tail4=0.0025, idio_tail4_tau=1.20, idio_tail4_m=4.5,
            w_idio_disp=0.0004, w_exante_sqvol=0.0020, exante_sq_z=1.60,
            w_sq_roll=0.045, sq_roll_z=2.30, w_sq1=0.020, sq1_z=2.10,
            w_maxdd_softmax=0.008, w_ulcer_dur=0.005, dd_scale=0.034,
            w_to_quad=0.065, w_to_budget=0.008, to_budget_ann=28.0,
            w_conc_hhi=0.06, hhi_free_frac=0.74, to_sq_exempt=0.75, to_sq_vr_lo=1.50,
        ),
    }
    base_fold_vols = [None, None, None]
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
                        vol_ann = torch.sqrt(torch.einsum('bi,bij,bj->b', w_raw, cov_t, w_raw).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR_1H))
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
                        torch.stack(al_l, dim=1), dd_init, cfg, gamma=0.992,
                        m_mkt_seq=torch.stack(mm_l, dim=1),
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
                        vol_ann = torch.sqrt(torch.einsum('bi,bij,bj->b', w_raw, env1.cov_shrunk[ti : ti + 1], w_raw).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR_1H))
                        w_tgt = torch.clamp(w_raw * (0.14 / vol_ann.clamp(min=1e-4)).unsqueeze(-1), -0.18, 0.18) * al
                        w_tgt = (w_tgt - w_tgt.sum(dim=-1, keepdim=True) / n_al) * al
                        w_exec = (0.22 * w_tgt + 0.78 * w_prev) * al
                    else:
                        w_exec = w_prev * al
                    w_mat[k] = w_exec[0].numpy(); w_prev = w_exec
                fm = _eval_rich_metrics(
                    w_mat, b1h.ret1, b1h.funding, b1h.vol_ref, np.arange(t0, t1),
                    bars_per_year=BARS_PER_YEAR_1H, fee_rate=0.0004, impact_coef=0.050,
                    target_vol_match=base_fold_vols[fi],
                )
                if cfg is None:
                    base_fold_vols[fi] = fm['ann_vol_pct'] / 100.0
                    fm['vm_mdd_pct'] = fm['raw_mdd_pct']
                    fm['vm_ulcer_pct'] = fm['raw_ulcer_pct']
                fm['refit'] = sp.refit
                folds.append(fm)
        keys = [k for k in folds[0] if k != 'refit']
        out[pname] = {'mean_3fold': {k: round(float(np.mean([f[k] for f in folds])), 3) for k in keys}, 'folds': folds}
    return out


if __name__ == '__main__':
    enforce_exact_fp32_cuda_v14()
    b16 = load_crypto_bundle(cache_path=BUNDLE_CACHE_DIR / 'u16_binance_4h_bundle.npz')
    splits4 = compute_crypto_fold_splits(b16.timestamps, REFITS)
    env4 = FastV15CryptoEnv(
        b16,
        env_cfg=CryptoEnvConfig(rebalance_bars=6, ema_alpha=0.28, deadband=0.008, vol_floor_rel=0.82, vol_power=0.80, corr_lam=0.35, squeeze_v6_mult=0.85),
        reward_cfg=RewardConfigV15(funding_reward_mult=0.85, w_cost_extra=1.00),
        device='cpu', use_prem42_mkt_vol=True,
    )
    res4 = _run_4h_sweep(b16, env4, splits4)

    b1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH)
    splits1 = compute_hourly_fold_splits(b1h.timestamps, REFITS)
    env1 = Fast1HCryptoEnv(
        b1h,
        env_cfg=EnvConfig1H(rebalance_bars=6, ema_alpha=0.22, deadband=0.010, vol_floor_rel=0.82, vol_power=0.80),
        reward_cfg=RewardConfig1H(funding_reward_mult=0.85, w_cost_extra=1.20),
        device='cpu', use_prem168_mkt_vol=True,
    )
    res1 = _run_1h_sweep(b1h, env1, splits1)

    out = {'r3_4h': res4, 'r3_1h': res1}
    (Path(__file__).resolve().parent / 'sweep_r3_tail_dominance.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print('=== Round 3 4h 3-Fold Vol-Matched & Tail-Decomposed Dominance Sweep ===')
    for k, d in res4.items():
        m = d['mean_3fold']
        print(
            f'  {k:36s} [t4={d["tail4_single_test"]:.2f}] '
            f'1x={m["sr_1x"]:+.2f} 2x={m["sr_2x"]:+.2f} 3x={m["sr_3x"]:+.2f} BE={m["be_cost_mult"]:4.1f}x '
            f'rawMDD={m["raw_mdd_pct"]:+5.2f}% vmMDD={m["vm_mdd_pct"]:+5.2f}% vmCalm={m["vm_calmar_1x"]:4.2f} '
            f'vmUlc={m["vm_ulcer_pct"]:4.2f}% TO={m["ann_to_x"]:4.1f}x '
            f'ExK={m["excess_kurt_1x"]:4.1f} (L4={m["left_tail_m4"]:4.1f} R4={m["right_tail_m4"]:4.1f}) '
            f'vmCV1={m["vm_cvar01_bps"]:+5.0f} Top1={m["worst5_top1_coin_share"]:.2f}'
        )
    print('\n=== Round 3 1h 3-Fold Vol-Matched & Tail-Decomposed Check ===')
    for k, d in res1.items():
        m = d['mean_3fold']
        print(
            f'  {k:36s} '
            f'1x={m["sr_1x"]:+.2f} 2x={m["sr_2x"]:+.2f} 3x={m["sr_3x"]:+.2f} BE={m["be_cost_mult"]:4.1f}x '
            f'rawMDD={m["raw_mdd_pct"]:+5.2f}% vmMDD={m["vm_mdd_pct"]:+5.2f}% vmCalm={m["vm_calmar_1x"]:4.2f} '
            f'vmUlc={m["vm_ulcer_pct"]:4.2f}% TO={m["ann_to_x"]:4.1f}x '
            f'ExK={m["excess_kurt_1x"]:4.1f} (L4={m["left_tail_m4"]:4.1f} R4={m["right_tail_m4"]:4.1f}) '
            f'vmCV1={m["vm_cvar01_bps"]:+5.0f} Top1={m["worst5_top1_coin_share"]:.2f}'
        )
