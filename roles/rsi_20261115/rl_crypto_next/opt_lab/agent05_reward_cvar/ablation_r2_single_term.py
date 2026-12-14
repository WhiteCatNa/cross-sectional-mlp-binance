"""Round 2 Single-Term Causal Ablation: Isolate exact effect of EVERY V17 term on 4h (3-fold val) & 1h (Fold-0 val).

Starts from a clean V15-equivalent baseline inside `compute_v17_trajectory_loss` and enables each V17 innovation
ONE AT A TIME so we know with 100% mathematical & empirical certainty which terms boost Sharpe/Calmar/BE/MDD/Kurt
and which terms (or magnitudes) hurt alpha!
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
    BARS_PER_YEAR_1H,
    DEFAULT_1H_BUNDLE_PATH,
    compute_hourly_fold_splits,
    load_hourly_bundle,
)
from roles.rsi_20261115.rl_crypto_next.hourly_1h.models_1h_gpu import (
    EnvConfig1H,
    Fast1HCryptoEnv,
    RewardConfig1H,
)
from roles.rsi_20261115.rl_crypto_next.models_v14_gpu import enforce_exact_fp32_cuda_v14
from roles.rsi_20261115.rl_crypto_next.models_v15_gpu import FastV15CryptoEnv, RewardConfigV15
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.benchmark_r2_1h_and_pareto import (
    _eval_weight_metrics,
)
from roles.rsi_20261115.rl_crypto_next.opt_lab.agent05_reward_cvar.v17_reward_loss import (
    V17RewardConfig,
    compute_v17_trajectory_loss,
)


def _v15_equiv_cfg(bars_per_year: float, impact_coef: float, sq_win: int, w_cost_extra: float) -> dict:
    """Zero-out all new V17 terms to create an exact V15-equivalent anchor inside `compute_v17_trajectory_loss`."""
    s = 1.0 if bars_per_year < 4000 else 0.5
    return dict(
        bars_per_year=bars_per_year,
        impact_coef=impact_coef,
        funding_reward_mult=0.85,
        w_var_quad=0.006 * s,
        w_dn_semivar=0.014 * s,
        w_left_kurt4=0.0,
        w_idio_disp=0.0,
        w_idio_tail4=0.0,
        sq_window_bars=sq_win,
        w_sq_roll=0.080 * s,
        sq_roll_z=2.2 if s == 1.0 else 2.4,
        w_sq1=0.035 * s,
        sq1_z=2.0 if s == 1.0 else 2.2,
        w_maxdd_softmax=0.0,
        w_ulcer_dur=0.0,
        w_dd_step_vel=0.045 * s,
        dd_scale=0.040,
        cost_stress_mults=(1.0,),
        cost_stress_weights=(1.0,),
        w_cost_extra=w_cost_extra,
        w_to_quad=0.0,
        w_to_budget=0.0,
        w_conc_hhi=0.08 * s,
        hhi_free_frac=0.45,
        w_vol_over=0.08 * s,
        w_vol_under=0.045 * s,
        w_beta=0.35 * s,
        eta_dro=0.15,
        dro_smooth_mix=0.0,  # pure topk like V15
    )


def _run_ablation_4h(b16, env4: FastV15CryptoEnv, splits) -> dict:
    base = _v15_equiv_cfg(BARS_PER_YEAR, 0.025, 6, 1.00)
    cases = {
        '00_V15_Equiv_Anchor': V17RewardConfig(**base),
        '01_Only_MultiCost_1_2_3': V17RewardConfig(**{**base, 'cost_stress_mults': (1.0, 2.0, 3.0), 'cost_stress_weights': (0.50, 0.35, 0.15), 'w_cost_extra': 0.50}),
        '02_Only_MaxDD_Ulcer_Gentle': V17RewardConfig(**{**base, 'dd_scale': 0.035, 'w_maxdd_softmax': 0.010, 'w_ulcer_dur': 0.006}),
        '03_Only_MaxDD_Ulcer_Strong': V17RewardConfig(**{**base, 'dd_scale': 0.030, 'w_maxdd_softmax': 0.050, 'w_ulcer_dur': 0.030}),
        '04_Only_LeftKurt4_Gentle': V17RewardConfig(**{**base, 'w_dn_semivar': 0.020, 'w_left_kurt4': 0.0020, 'kurt4_tau': 1.75}),
        '05_Only_LeftKurt4_Strong': V17RewardConfig(**{**base, 'w_dn_semivar': 0.032, 'w_left_kurt4': 0.0065, 'kurt4_tau': 1.25}),
        '06_Only_IdioDisp_0p018': V17RewardConfig(**{**base, 'w_idio_disp': 0.018}),
        '07_Only_IdioTail4_0p020': V17RewardConfig(**{**base, 'w_idio_tail4': 0.020, 'idio_tail4_tau': 0.70}),
        '08_Only_TOQuad_0p015': V17RewardConfig(**{**base, 'w_to_quad': 0.015}),
        '09_Only_TOBudget_0p018': V17RewardConfig(**{**base, 'w_to_budget': 0.018, 'to_budget_ann': 28.0}),
        '10_Only_SmoothDRO': V17RewardConfig(**{**base, 'eta_dro': 0.20, 'dro_smooth_mix': 0.70, 'dro_entropic_tau': 1.50}),
        '11_Only_ActiveHHI': V17RewardConfig(**{**base, 'hhi_free_frac': 0.72, 'w_conc_hhi': 0.12}),
    }

    X_all = torch.cat([env4.X_odd, env4.D_odd], dim=-1)
    F_dim = X_all.shape[-1]
    B, H, reb, n_steps = 48, 24, 6, 30
    out = {}
    for name, cfg in cases.items():
        fold_m = []
        for fi in range(3):
            sp = splits[fi]
            t_lo, t_hi = sp.train_start + 1, sp.train_end - H - 2
            theta = (torch.randn(F_dim, generator=torch.Generator().manual_seed(777 + fi * 13)) * 0.05).requires_grad_(True)
            opt = torch.optim.Adam([theta], lr=0.03)
            g_s = torch.Generator().manual_seed(888 + fi * 17)
            for _ in range(n_steps):
                t_s = torch.randint(t_lo, t_hi, (B,), generator=g_s)
                opt.zero_grad()
                w_prev = torch.zeros((B, env4.N))
                dd_init = torch.full((B,), 0.015)
                w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l = [], [], [], [], [], [], [], [], [], []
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
                    w_ex_l.append(w_exec); w_pr_l.append(w_exec.detach() if h == 0 else w_prev)
                    ret_l.append(env4.ret1[t_r]); fnd_l.append(env4.funding[t_r]); vr_l.append(env4.vol_ref[t_o])
                    v6_l.append(env4.v6[t_o]); mb_l.append(env4.mkt_beta[t_o]); cov_l.append(cov_t); al_l.append(al); mm_l.append(env4.m_mkt[t_o])
                    w_prev = w_exec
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
                        vol_ann = torch.sqrt(torch.einsum('bi,bij,bj->b', w_raw, env4.cov_shrunk[ti : ti + 1], w_raw).clamp(min=1e-12)) * math.sqrt(float(BARS_PER_YEAR))
                        w_tgt = torch.clamp(w_raw * (0.14 / vol_ann.clamp(min=1e-4)).unsqueeze(-1), -0.18, 0.18) * al
                        w_tgt = (w_tgt - w_tgt.sum(dim=-1, keepdim=True) / n_al) * al
                        w_exec = (0.30 * w_tgt + 0.70 * w_prev) * al
                    else:
                        w_exec = w_prev * al
                    w_mat[k] = w_exec[0].numpy(); w_prev = w_exec
                fold_m.append(_eval_weight_metrics(w_mat, b16.ret1, b16.funding, b16.vol_ref, np.arange(t0, t1), bars_per_year=BARS_PER_YEAR))
        out[name] = {k: round(float(np.mean([f[k] for f in fold_m])), 3) for k in fold_m[0]}
    return out


def _run_ablation_1h(b1h, env1: Fast1HCryptoEnv, sp0) -> dict:
    base = _v15_equiv_cfg(BARS_PER_YEAR_1H, 0.050, 12, 1.20)
    cases = {
        '00_1h_Base_Anchor': V17RewardConfig(**base),
        '01_1h_Only_MultiCost': V17RewardConfig(**{**base, 'cost_stress_mults': (1.0, 2.0, 3.0), 'cost_stress_weights': (0.50, 0.35, 0.15), 'w_cost_extra': 0.80}),
        '02_1h_Only_MaxDD_Ulcer_Gentle': V17RewardConfig(**{**base, 'dd_scale': 0.035, 'w_maxdd_softmax': 0.010, 'w_ulcer_dur': 0.006}),
        '03_1h_Only_LeftKurt4_Gentle': V17RewardConfig(**{**base, 'w_left_kurt4': 0.0015, 'kurt4_tau': 1.75}),
        '04_1h_Only_IdioDisp_0p012': V17RewardConfig(**{**base, 'w_idio_disp': 0.012}),
        '05_1h_Only_IdioTail4_0p025': V17RewardConfig(**{**base, 'w_idio_tail4': 0.025, 'idio_tail4_tau': 0.55}),
        '06_1h_Only_TOQuad_0p040': V17RewardConfig(**{**base, 'w_to_quad': 0.040, 'to_quad_scale': 0.020}),
        '07_1h_Only_TOBudget_0p008': V17RewardConfig(**{**base, 'w_to_budget': 0.008, 'to_budget_ann': 32.0}),
        '08_1h_Only_SmoothDRO': V17RewardConfig(**{**base, 'eta_dro': 0.20, 'dro_smooth_mix': 0.70, 'dro_entropic_tau': 1.50}),
    }
    X_odd = env1.X_odd
    F_dim = X_odd.shape[-1]
    B, H, reb, n_steps = 48, 24, 6, 30
    t_lo, t_hi = sp0.train_start + 1, sp0.train_end - H - 2
    out = {}
    for name, cfg in cases.items():
        theta = (torch.randn(F_dim, generator=torch.Generator().manual_seed(2026)) * 0.05).requires_grad_(True)
        opt = torch.optim.Adam([theta], lr=0.035)
        g_s = torch.Generator().manual_seed(3030)
        for _ in range(n_steps):
            t_s = torch.randint(t_lo, t_hi, (B,), generator=g_s)
            opt.zero_grad()
            w_prev = torch.zeros((B, env1.N))
            dd_init = torch.full((B,), 0.015)
            w_ex_l, w_pr_l, ret_l, fnd_l, vr_l, v6_l, mb_l, cov_l, al_l, mm_l = [], [], [], [], [], [], [], [], [], []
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
                w_ex_l.append(w_exec); w_pr_l.append(w_exec.detach() if h == 0 else w_prev)
                ret_l.append(env1.ret1[t_r]); fnd_l.append(env1.funding[t_r]); vr_l.append(env1.vol_ref[t_o])
                v6_l.append(env1.v6[t_o]); mb_l.append(env1.mkt_beta[t_o]); cov_l.append(cov_t); al_l.append(al); mm_l.append(env1.m_mkt[t_o])
                w_prev = w_exec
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
            t0, t1 = int(sp0.val_start), int(sp0.val_end) - 1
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
            out[name] = _eval_weight_metrics(w_mat, b1h.ret1, b1h.funding, b1h.vol_ref, np.arange(t0, t1), bars_per_year=BARS_PER_YEAR_1H, fee_rate=0.0004, impact_coef=0.050)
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
    b1h = load_hourly_bundle(cache_path=DEFAULT_1H_BUNDLE_PATH)
    splits1 = compute_hourly_fold_splits(b1h.timestamps, REFITS)
    env1 = Fast1HCryptoEnv(
        b1h,
        env_cfg=EnvConfig1H(rebalance_bars=6, ema_alpha=0.22, deadband=0.010, vol_floor_rel=0.82, vol_power=0.80),
        reward_cfg=RewardConfig1H(funding_reward_mult=0.85, w_cost_extra=1.20),
        device='cpu', use_prem168_mkt_vol=True,
    )

    res = {'ablation_4h_3fold': _run_ablation_4h(b16, env4, splits4), 'ablation_1h_fold0': _run_ablation_1h(b1h, env1, splits1[0])}
    (Path(__file__).resolve().parent / 'ablation_r2_single_term.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
    print('=== 4h 3-Fold Purged Val Single-Term Causal Ablation ===')
    for k, v in res['ablation_4h_3fold'].items():
        print(f'  {k:30s}: 1x={v["sr_1x"]:+.2f} 2x={v["sr_2x"]:+.2f} 3x={v["sr_3x"]:+.2f} BE={v["be_cost_mult"]:.1f}x MDD={v["mdd_pct"]:+.1f}% Calm={v["calmar_1x"]:.2f} TO={v["ann_to_x"]:.1f}x Kurt={v["excess_kurt_1x"]:.1f} Top1={v["worst5_top1_coin_share"]:.2f}')
    print('\n=== 1h Fold-0 Purged Val Single-Term Causal Ablation ===')
    for k, v in res['ablation_1h_fold0'].items():
        print(f'  {k:30s}: 1x={v["sr_1x"]:+.2f} 2x={v["sr_2x"]:+.2f} 3x={v["sr_3x"]:+.2f} BE={v["be_cost_mult"]:.1f}x MDD={v["mdd_pct"]:+.1f}% Calm={v["calmar_1x"]:.2f} TO={v["ann_to_x"]:.1f}x Kurt={v["excess_kurt_1x"]:.1f} Top1={v["worst5_top1_coin_share"]:.2f}')
